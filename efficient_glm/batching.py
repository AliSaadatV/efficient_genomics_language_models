"""
Token-Budget Batching for efficient training and inference.

This module implements token-budget batching as described in the ESME paper,
which builds batches by maximum token count rather than fixed sequence count.
This ensures consistent computational load and GPU utilization.

Key Features:
- TokenBudgetBatchSampler: Groups sequences to fit within a token budget
- create_token_budget_dataloader: Convenient factory function
- Integrates with sequence packing (concat without padding)
"""

from typing import Iterator, List, Optional, Tuple, Union, Callable
import random
import math

import torch
from torch.utils.data import Sampler, Dataset, DataLoader


class TokenBudgetBatchSampler(Sampler[List[int]]):
    """
    A batch sampler that groups sequences to fit within a token budget.
    
    Instead of using a fixed batch size (number of sequences), this sampler
    builds batches by controlling the total number of tokens. This ensures:
    - Consistent computational load per batch
    - Better GPU memory utilization
    - More stable training dynamics
    
    The sampler supports:
    - Pre-computed sequence lengths (fastest)
    - Dynamic length computation from dataset
    - Shuffling within epochs
    - Drop last incomplete batch
    
    Args:
        sequence_lengths: List of sequence lengths, or a Dataset with __len__ support.
        max_tokens: Maximum number of tokens per batch.
        length_fn: Optional function to get length from dataset item.
        shuffle: Whether to shuffle sequences each epoch.
        drop_last: Whether to drop the last incomplete batch.
        seed: Random seed for reproducibility.
        
    Example:
        >>> lengths = [100, 200, 150, 300, 50, 250]
        >>> sampler = TokenBudgetBatchSampler(lengths, max_tokens=400)
        >>> batches = list(sampler)
        >>> # batches might be: [[0, 2], [1, 4], [3], [5]]  # grouped by token budget
        
        >>> # With dataset
        >>> sampler = TokenBudgetBatchSampler(
        ...     dataset, 
        ...     max_tokens=50000,
        ...     length_fn=lambda x: len(x['sequence'])
        ... )
    """
    
    def __init__(
        self,
        sequence_lengths: Union[List[int], Dataset],
        max_tokens: int,
        length_fn: Optional[Callable] = None,
        shuffle: bool = True,
        drop_last: bool = False,
        seed: int = 42,
    ):
        self.max_tokens = max_tokens
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.seed = seed
        self.epoch = 0
        
        # Compute sequence lengths
        if isinstance(sequence_lengths, list):
            self.lengths = sequence_lengths
        else:
            # Dataset provided - compute lengths
            dataset = sequence_lengths
            if length_fn is None:
                # Try common patterns
                def default_length_fn(item):
                    if isinstance(item, str):
                        return len(item)
                    if isinstance(item, tuple) and len(item) >= 1:
                        return len(item[0]) if isinstance(item[0], str) else 1
                    if hasattr(item, 'sequence'):
                        return len(item.sequence)
                    if isinstance(item, dict) and 'sequence' in item:
                        return len(item['sequence'])
                    return 1
                length_fn = default_length_fn
            
            self.lengths = [length_fn(dataset[i]) for i in range(len(dataset))]
        
        self.num_sequences = len(self.lengths)
        
        # Pre-compute batches for first epoch
        self._batches = self._create_batches()
    
    def _create_batches(self) -> List[List[int]]:
        """Create batches based on token budget."""
        # Get indices sorted by length for efficient packing
        indices = list(range(self.num_sequences))
        
        if self.shuffle:
            # Set seed based on epoch for reproducibility
            rng = random.Random(self.seed + self.epoch)
            rng.shuffle(indices)
        
        # Group sequences into batches
        batches = []
        current_batch = []
        current_tokens = 0
        
        for idx in indices:
            seq_len = self.lengths[idx]
            
            # Check if adding this sequence exceeds the budget
            if current_tokens + seq_len > self.max_tokens and current_batch:
                batches.append(current_batch)
                current_batch = []
                current_tokens = 0
            
            current_batch.append(idx)
            current_tokens += seq_len
        
        # Handle last batch
        if current_batch:
            if not self.drop_last or len(current_batch) > 0:
                batches.append(current_batch)
        
        # Shuffle batch order if requested
        if self.shuffle:
            rng = random.Random(self.seed + self.epoch + 1000)
            rng.shuffle(batches)
        
        return batches
    
    def __iter__(self) -> Iterator[List[int]]:
        """Iterate over batches."""
        self._batches = self._create_batches()
        return iter(self._batches)
    
    def __len__(self) -> int:
        """Return number of batches."""
        return len(self._batches)
    
    def set_epoch(self, epoch: int):
        """Set the epoch for shuffling reproducibility."""
        self.epoch = epoch
        self._batches = self._create_batches()


class SortedTokenBudgetBatchSampler(Sampler[List[int]]):
    """
    Token-budget batch sampler that sorts sequences by length for better packing.
    
    This variant minimizes padding by grouping similar-length sequences together.
    It's particularly effective when combined with sequence packing (concatenation).
    
    The algorithm:
    1. Sort sequences by length
    2. Create "megabatches" of consecutive sorted sequences
    3. Pack sequences within each megabatch to token budget
    4. Optionally shuffle megabatches (preserving within-batch grouping)
    
    Args:
        sequence_lengths: List of sequence lengths, or a Dataset.
        max_tokens: Maximum number of tokens per batch.
        length_fn: Optional function to get length from dataset item.
        megabatch_factor: Number of batches to group for sorting (default: 10).
        shuffle_megabatches: Whether to shuffle megabatch order.
        drop_last: Whether to drop incomplete batches.
        seed: Random seed for reproducibility.
        
    Example:
        >>> lengths = [50, 500, 100, 450, 200, 400]
        >>> sampler = SortedTokenBudgetBatchSampler(lengths, max_tokens=600)
        >>> # Will group [50, 100, 200], [400, 450], [500] more efficiently
    """
    
    def __init__(
        self,
        sequence_lengths: Union[List[int], Dataset],
        max_tokens: int,
        length_fn: Optional[Callable] = None,
        megabatch_factor: int = 10,
        shuffle_megabatches: bool = True,
        drop_last: bool = False,
        seed: int = 42,
    ):
        self.max_tokens = max_tokens
        self.megabatch_factor = megabatch_factor
        self.shuffle_megabatches = shuffle_megabatches
        self.drop_last = drop_last
        self.seed = seed
        self.epoch = 0
        
        # Compute sequence lengths
        if isinstance(sequence_lengths, list):
            self.lengths = sequence_lengths
        else:
            dataset = sequence_lengths
            if length_fn is None:
                def default_length_fn(item):
                    if isinstance(item, str):
                        return len(item)
                    if isinstance(item, tuple) and len(item) >= 1:
                        return len(item[0]) if isinstance(item[0], str) else 1
                    if hasattr(item, 'sequence'):
                        return len(item.sequence)
                    if isinstance(item, dict) and 'sequence' in item:
                        return len(item['sequence'])
                    return 1
                length_fn = default_length_fn
            
            self.lengths = [length_fn(dataset[i]) for i in range(len(dataset))]
        
        self.num_sequences = len(self.lengths)
        self._batches = self._create_batches()
    
    def _create_batches(self) -> List[List[int]]:
        """Create batches with length-based sorting."""
        # Sort indices by length
        sorted_indices = sorted(
            range(self.num_sequences),
            key=lambda i: self.lengths[i]
        )
        
        # Estimate batches per megabatch
        avg_length = sum(self.lengths) / max(1, self.num_sequences)
        estimated_batch_size = max(1, int(self.max_tokens / avg_length))
        megabatch_size = estimated_batch_size * self.megabatch_factor
        
        # Create megabatches (groups of consecutive sorted sequences)
        megabatches = []
        for i in range(0, self.num_sequences, megabatch_size):
            megabatch = sorted_indices[i:i + megabatch_size]
            megabatches.append(megabatch)
        
        # Shuffle megabatch order if requested
        if self.shuffle_megabatches:
            rng = random.Random(self.seed + self.epoch)
            rng.shuffle(megabatches)
        
        # Pack sequences within each megabatch
        batches = []
        for megabatch in megabatches:
            current_batch = []
            current_tokens = 0
            
            for idx in megabatch:
                seq_len = self.lengths[idx]
                
                if current_tokens + seq_len > self.max_tokens and current_batch:
                    batches.append(current_batch)
                    current_batch = []
                    current_tokens = 0
                
                current_batch.append(idx)
                current_tokens += seq_len
            
            if current_batch:
                if not self.drop_last:
                    batches.append(current_batch)
        
        return batches
    
    def __iter__(self) -> Iterator[List[int]]:
        self._batches = self._create_batches()
        return iter(self._batches)
    
    def __len__(self) -> int:
        return len(self._batches)
    
    def set_epoch(self, epoch: int):
        self.epoch = epoch


def create_token_budget_dataloader(
    dataset: Dataset,
    max_tokens: int,
    length_fn: Optional[Callable] = None,
    shuffle: bool = True,
    sorted_batching: bool = False,
    megabatch_factor: int = 10,
    drop_last: bool = False,
    num_workers: int = 0,
    collate_fn: Optional[Callable] = None,
    pin_memory: bool = False,
    seed: int = 42,
) -> DataLoader:
    """
    Create a DataLoader with token-budget batching.
    
    This is the recommended way to create a DataLoader for training with
    token-budget batching. It automatically sets up the batch sampler
    and configures the DataLoader appropriately.
    
    Args:
        dataset: PyTorch Dataset to load from.
        max_tokens: Maximum number of tokens per batch.
        length_fn: Function to compute sequence length from dataset item.
            If None, tries common patterns (str length, tuple[0], 'sequence' key).
        shuffle: Whether to shuffle data each epoch.
        sorted_batching: Use length-sorted batching for better packing.
        megabatch_factor: For sorted batching, size of sorting windows.
        drop_last: Drop last incomplete batch.
        num_workers: Number of data loading workers.
        collate_fn: Custom collation function.
        pin_memory: Pin memory for faster GPU transfer.
        seed: Random seed for shuffling.
        
    Returns:
        DataLoader configured with token-budget batch sampler.
        
    Example:
        >>> from efficient_glm.batching import create_token_budget_dataloader
        >>> 
        >>> # Simple usage
        >>> loader = create_token_budget_dataloader(
        ...     dataset,
        ...     max_tokens=50000,
        ...     shuffle=True
        ... )
        >>> 
        >>> # With custom length function
        >>> loader = create_token_budget_dataloader(
        ...     dataset,
        ...     max_tokens=50000,
        ...     length_fn=lambda x: len(x['sequence']),
        ...     sorted_batching=True  # Better packing efficiency
        ... )
        >>> 
        >>> # Training loop
        >>> for epoch in range(num_epochs):
        ...     loader.batch_sampler.set_epoch(epoch)  # For reproducible shuffling
        ...     for batch in loader:
        ...         # Process batch
        ...         pass
    """
    # Create appropriate batch sampler
    if sorted_batching:
        batch_sampler = SortedTokenBudgetBatchSampler(
            dataset,
            max_tokens=max_tokens,
            length_fn=length_fn,
            megabatch_factor=megabatch_factor,
            shuffle_megabatches=shuffle,
            drop_last=drop_last,
            seed=seed,
        )
    else:
        batch_sampler = TokenBudgetBatchSampler(
            dataset,
            max_tokens=max_tokens,
            length_fn=length_fn,
            shuffle=shuffle,
            drop_last=drop_last,
            seed=seed,
        )
    
    return DataLoader(
        dataset,
        batch_sampler=batch_sampler,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=pin_memory,
    )


def estimate_max_tokens(
    target_batch_size: int,
    avg_sequence_length: int,
    safety_factor: float = 0.9,
) -> int:
    """
    Estimate max_tokens parameter from desired batch size and sequence lengths.
    
    Useful when migrating from fixed batch size to token-budget batching.
    
    Args:
        target_batch_size: Desired average number of sequences per batch.
        avg_sequence_length: Average length of sequences in tokens.
        safety_factor: Reduce budget slightly for variability (0.0-1.0).
        
    Returns:
        Recommended max_tokens value.
        
    Example:
        >>> # If you were using batch_size=32 with ~500 token sequences:
        >>> max_tokens = estimate_max_tokens(32, 500)
        >>> print(max_tokens)  # ~14400
    """
    return int(target_batch_size * avg_sequence_length * safety_factor)


def compute_sequence_lengths(
    sequences: List[str],
    tokenizer_fn: Optional[Callable] = None,
) -> List[int]:
    """
    Compute token lengths for a list of sequences.
    
    Args:
        sequences: List of DNA/RNA sequences.
        tokenizer_fn: Optional tokenization function. If None, uses string length.
        
    Returns:
        List of token counts for each sequence.
        
    Example:
        >>> from efficient_glm import tokenize
        >>> lengths = compute_sequence_lengths(
        ...     ['ATCG', 'GCTAGCTA'],
        ...     tokenizer_fn=lambda s: len(tokenize([s])[0][0])
        ... )
    """
    if tokenizer_fn is None:
        return [len(seq) for seq in sequences]
    
    return [tokenizer_fn(seq) for seq in sequences]


class PackedSequenceCollator:
    """
    Collator that packs sequences without padding for efficient processing.
    
    Works with token-budget batching to create packed batches suitable
    for Partition-Attention (varlen attention).
    
    Args:
        tokenize_fn: Function that tokenizes sequences and returns
            (tokens, cu_seqlens, max_seqlen) for unpadded processing.
        label_pad_value: Padding value for labels (default: -100 for ignore).
        
    Example:
        >>> from efficient_glm import tokenize_unpad
        >>> 
        >>> collator = PackedSequenceCollator(tokenize_fn=tokenize_unpad)
        >>> loader = create_token_budget_dataloader(
        ...     dataset,
        ...     max_tokens=50000,
        ...     collate_fn=collator
        ... )
    """
    
    def __init__(
        self,
        tokenize_fn: Callable,
        label_pad_value: int = -100,
    ):
        self.tokenize_fn = tokenize_fn
        self.label_pad_value = label_pad_value
    
    def __call__(
        self,
        batch: List[Tuple[str, Union[int, float, List[int]]]],
    ) -> dict:
        """
        Collate a batch of (sequence, label) pairs.
        
        Returns:
            Dictionary with:
                - input_ids: Packed token IDs (total_tokens,)
                - cu_seqlens: Cumulative sequence lengths
                - max_seqlen: Maximum sequence length in batch
                - labels: Tensor of labels
        """
        sequences = [item[0] for item in batch]
        labels = [item[1] for item in batch]
        
        # Tokenize and pack sequences
        tokens, cu_seqlens, max_seqlen = self.tokenize_fn(sequences)
        
        # Convert labels to tensor
        if isinstance(labels[0], (int, float)):
            labels_tensor = torch.tensor(labels)
        elif isinstance(labels[0], list):
            labels_tensor = torch.tensor(labels)
        else:
            labels_tensor = torch.stack(labels)
        
        return {
            'input_ids': tokens,
            'cu_seqlens': cu_seqlens,
            'max_seqlen': max_seqlen,
            'labels': labels_tensor,
        }
