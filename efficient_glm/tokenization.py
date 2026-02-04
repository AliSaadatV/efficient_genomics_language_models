"""
DNA tokenization utilities for Efficient GENA-LM.

Supports:
- Standard tokenization with padding
- Unpadded tokenization for Partition-Attention (more efficient)
- Compatible with GENA-LM BPE tokenizer
"""

from typing import List, Optional, Tuple, Union

import torch
from torch import Tensor
from transformers import AutoTokenizer


# Global tokenizer cache
_tokenizer_cache = {}


def get_tokenizer(
    model_name: str = 'AIRI-Institute/gena-lm-bert-base-t2t-multi'
) -> AutoTokenizer:
    """
    Get or create a cached tokenizer.
    
    Args:
        model_name: HuggingFace model name or path.
        
    Returns:
        AutoTokenizer instance.
    """
    if model_name not in _tokenizer_cache:
        _tokenizer_cache[model_name] = AutoTokenizer.from_pretrained(
            model_name, 
            trust_remote_code=True
        )
    return _tokenizer_cache[model_name]


class DNATokenizer:
    """
    Wrapper around HuggingFace tokenizer for DNA sequences.
    
    Provides convenient methods for tokenizing DNA sequences with
    support for both padded and unpadded (Partition-Attention) batching.
    
    Args:
        model_name: HuggingFace model name or path.
        max_length: Maximum sequence length (default: 512).
        
    Example:
        >>> tokenizer = DNATokenizer()
        >>> tokens, mask = tokenizer(['ATCGATCG', 'GCTAGCTA'])
        >>> tokens_unpad, cu_lens, max_len = tokenizer.tokenize_unpad(['ATCGATCG', 'GCTAGCTA'])
    """
    
    def __init__(
        self,
        model_name: str = 'AIRI-Institute/gena-lm-bert-base-t2t-multi',
        max_length: int = 512,
    ):
        self.tokenizer = get_tokenizer(model_name)
        self.max_length = max_length
        
        # Cache special token IDs
        self.pad_token_id = self.tokenizer.pad_token_id
        self.cls_token_id = self.tokenizer.cls_token_id
        self.sep_token_id = self.tokenizer.sep_token_id
        self.mask_token_id = self.tokenizer.mask_token_id
        self.vocab_size = self.tokenizer.vocab_size
    
    def __call__(
        self,
        sequences: Union[str, List[str]],
        max_length: Optional[int] = None,
        padding: bool = True,
        truncation: bool = True,
        return_tensors: str = 'pt',
    ) -> Tuple[Tensor, Tensor]:
        """
        Tokenize DNA sequences with padding.
        
        Args:
            sequences: Single sequence or list of sequences.
            max_length: Override default max_length.
            padding: Whether to pad sequences.
            truncation: Whether to truncate sequences.
            return_tensors: Return type ('pt' for PyTorch).
            
        Returns:
            Tuple of (input_ids, attention_mask).
        """
        if isinstance(sequences, str):
            sequences = [sequences]
        
        max_length = max_length or self.max_length
        
        encoded = self.tokenizer(
            sequences,
            max_length=max_length,
            padding='max_length' if padding else False,
            truncation=truncation,
            return_tensors=return_tensors,
        )
        
        return encoded['input_ids'], encoded['attention_mask']
    
    def tokenize_unpad(
        self,
        sequences: Union[str, List[str]],
        max_length: Optional[int] = None,
        add_special_tokens: bool = True,
    ) -> Tuple[Tensor, Tensor, int]:
        """
        Tokenize sequences without padding for Partition-Attention.
        
        Concatenates all sequences into a single tensor and returns
        cumulative sequence lengths for efficient attention computation.
        
        Args:
            sequences: Single sequence or list of sequences.
            max_length: Maximum length per sequence (truncation).
            add_special_tokens: Add [CLS] and [SEP] tokens.
            
        Returns:
            Tuple of:
            - tokens: Concatenated tokens of shape (total_tokens,)
            - cu_seqlens: Cumulative lengths of shape (num_sequences + 1,)
            - max_seqlen: Maximum sequence length
        """
        if isinstance(sequences, str):
            sequences = [sequences]
        
        max_length = max_length or self.max_length
        
        # Tokenize each sequence
        all_tokens = []
        seq_lengths = []
        
        for seq in sequences:
            encoded = self.tokenizer.encode(
                seq,
                add_special_tokens=add_special_tokens,
                truncation=True,
                max_length=max_length,
            )
            all_tokens.extend(encoded)
            seq_lengths.append(len(encoded))
        
        # Create tensors
        tokens = torch.tensor(all_tokens, dtype=torch.long)
        
        # Compute cumulative lengths
        cu_seqlens = torch.zeros(len(seq_lengths) + 1, dtype=torch.int32)
        cu_seqlens[1:] = torch.tensor(seq_lengths).cumsum(0)
        
        max_seqlen = max(seq_lengths)
        
        return tokens, cu_seqlens, max_seqlen
    
    def decode(
        self,
        token_ids: Union[List[int], Tensor],
        skip_special_tokens: bool = True,
    ) -> str:
        """
        Decode token IDs back to DNA sequence.
        
        Args:
            token_ids: Token IDs to decode.
            skip_special_tokens: Skip special tokens in output.
            
        Returns:
            Decoded DNA sequence string.
        """
        if isinstance(token_ids, Tensor):
            token_ids = token_ids.tolist()
        
        return self.tokenizer.decode(
            token_ids,
            skip_special_tokens=skip_special_tokens,
        )
    
    def batch_decode(
        self,
        token_ids: Union[List[List[int]], Tensor],
        skip_special_tokens: bool = True,
    ) -> List[str]:
        """
        Decode batch of token IDs.
        
        Args:
            token_ids: Batch of token IDs.
            skip_special_tokens: Skip special tokens in output.
            
        Returns:
            List of decoded DNA sequences.
        """
        if isinstance(token_ids, Tensor):
            token_ids = token_ids.tolist()
        
        return self.tokenizer.batch_decode(
            token_ids,
            skip_special_tokens=skip_special_tokens,
        )


# Convenience functions using default tokenizer

def tokenize(
    sequences: Union[str, List[str]],
    model_name: str = 'AIRI-Institute/gena-lm-bert-base-t2t-multi',
    max_length: int = 512,
    padding: bool = True,
    truncation: bool = True,
) -> Tuple[Tensor, Tensor]:
    """
    Tokenize DNA sequences with padding.
    
    Convenience function using default GENA-LM tokenizer.
    
    Args:
        sequences: Single sequence or list of sequences.
        model_name: HuggingFace model name.
        max_length: Maximum sequence length.
        padding: Whether to pad sequences.
        truncation: Whether to truncate sequences.
        
    Returns:
        Tuple of (input_ids, attention_mask).
        
    Example:
        >>> tokens, mask = tokenize(['ATCGATCGATCG', 'GCTAGCTA'])
        >>> tokens.shape
        torch.Size([2, 512])
    """
    tokenizer = get_tokenizer(model_name)
    
    if isinstance(sequences, str):
        sequences = [sequences]
    
    encoded = tokenizer(
        sequences,
        max_length=max_length,
        padding='max_length' if padding else False,
        truncation=truncation,
        return_tensors='pt',
    )
    
    return encoded['input_ids'], encoded['attention_mask']


def tokenize_unpad(
    sequences: Union[str, List[str]],
    model_name: str = 'AIRI-Institute/gena-lm-bert-base-t2t-multi',
    max_length: int = 512,
    add_special_tokens: bool = True,
) -> Tuple[Tensor, Tensor, int]:
    """
    Tokenize sequences without padding for Partition-Attention.
    
    This is the efficient tokenization method that concatenates all
    sequences into a single tensor without padding. Use with models
    that support variable-length attention via cumulative sequence lengths.
    
    Args:
        sequences: Single sequence or list of sequences.
        model_name: HuggingFace model name.
        max_length: Maximum length per sequence (truncation).
        add_special_tokens: Add [CLS] and [SEP] tokens.
        
    Returns:
        Tuple of:
        - tokens: Concatenated tokens of shape (total_tokens,)
        - cu_seqlens: Cumulative lengths of shape (num_sequences + 1,)
        - max_seqlen: Maximum sequence length in batch
        
    Example:
        >>> tokens, cu_lens, max_len = tokenize_unpad(['ATCGATCG', 'GCTAGCTA'])
        >>> tokens.shape
        torch.Size([18])  # Combined length without padding
        >>> cu_lens
        tensor([0, 9, 18], dtype=torch.int32)
    """
    tokenizer = get_tokenizer(model_name)
    
    if isinstance(sequences, str):
        sequences = [sequences]
    
    # Tokenize each sequence
    all_tokens = []
    seq_lengths = []
    
    for seq in sequences:
        encoded = tokenizer.encode(
            seq,
            add_special_tokens=add_special_tokens,
            truncation=True,
            max_length=max_length,
        )
        all_tokens.extend(encoded)
        seq_lengths.append(len(encoded))
    
    # Create tensors
    tokens = torch.tensor(all_tokens, dtype=torch.long)
    
    # Compute cumulative lengths
    cu_seqlens = torch.zeros(len(seq_lengths) + 1, dtype=torch.int32)
    cu_seqlens[1:] = torch.tensor(seq_lengths).cumsum(0)
    
    max_seqlen = max(seq_lengths)
    
    return tokens, cu_seqlens, max_seqlen


def tokens_to_sequences(
    tokens: Tensor,
    cu_seqlens: Tensor,
    model_name: str = 'AIRI-Institute/gena-lm-bert-base-t2t-multi',
    skip_special_tokens: bool = True,
) -> List[str]:
    """
    Decode unpadded tokens back to sequences.
    
    Args:
        tokens: Concatenated tokens from tokenize_unpad.
        cu_seqlens: Cumulative sequence lengths.
        model_name: HuggingFace model name.
        skip_special_tokens: Skip special tokens in output.
        
    Returns:
        List of decoded DNA sequences.
    """
    tokenizer = get_tokenizer(model_name)
    
    sequences = []
    for i in range(len(cu_seqlens) - 1):
        start = cu_seqlens[i].item()
        end = cu_seqlens[i + 1].item()
        seq_tokens = tokens[start:end].tolist()
        decoded = tokenizer.decode(seq_tokens, skip_special_tokens=skip_special_tokens)
        sequences.append(decoded)
    
    return sequences


def get_vocab_size(
    model_name: str = 'AIRI-Institute/gena-lm-bert-base-t2t-multi'
) -> int:
    """
    Get vocabulary size for the tokenizer.
    
    Args:
        model_name: HuggingFace model name.
        
    Returns:
        Vocabulary size.
    """
    tokenizer = get_tokenizer(model_name)
    return tokenizer.vocab_size


def get_special_tokens(
    model_name: str = 'AIRI-Institute/gena-lm-bert-base-t2t-multi'
) -> dict:
    """
    Get special token IDs.
    
    Args:
        model_name: HuggingFace model name.
        
    Returns:
        Dictionary with special token IDs.
    """
    tokenizer = get_tokenizer(model_name)
    return {
        'pad_token_id': tokenizer.pad_token_id,
        'cls_token_id': tokenizer.cls_token_id,
        'sep_token_id': tokenizer.sep_token_id,
        'mask_token_id': tokenizer.mask_token_id,
        'unk_token_id': tokenizer.unk_token_id,
    }


# =============================================================================
# Nucleotide Transformer (NT) Tokenization Functions
# =============================================================================

# Default NT model for tokenization (v1 500M human reference)
DEFAULT_NT_MODEL = 'InstaDeepAI/nucleotide-transformer-500m-human-ref'


def get_nt_tokenizer(
    model_name: str = DEFAULT_NT_MODEL
) -> AutoTokenizer:
    """
    Get or create a cached tokenizer for Nucleotide Transformer models.
    
    NT uses 6-mer tokenization with vocab size ~4107 tokens.
    
    Args:
        model_name: HuggingFace NT model name or path.
        
    Returns:
        AutoTokenizer instance.
    """
    if model_name not in _tokenizer_cache:
        _tokenizer_cache[model_name] = AutoTokenizer.from_pretrained(
            model_name, 
            trust_remote_code=True
        )
    return _tokenizer_cache[model_name]


class NTTokenizer:
    """
    Wrapper around HuggingFace tokenizer for Nucleotide Transformer.
    
    NT uses 6-mer tokenization where sequences are tokenized as:
    - Groups of 6 nucleotides (A, T, C, G) become single tokens
    - N nucleotides and incomplete groups are tokenized individually
    - CLS token is prepended automatically
    
    Max sequence constraints:
    - NT-v1 500M: 1000 tokens = ~6,000 nucleotides max
    - NT-v1 2.5B: 1000 tokens = ~6,000 nucleotides max
    
    Args:
        model_name: HuggingFace NT model name or path.
        max_length: Maximum sequence length in tokens (default: 1000).
        
    Example:
        >>> tokenizer = NTTokenizer()
        >>> tokens, mask = tokenizer(['ATCGATCG', 'GCTAGCTA'])
        >>> tokens_unpad, cu_lens, max_len = tokenizer.tokenize_unpad(['ATCGATCG'])
    """
    
    def __init__(
        self,
        model_name: str = DEFAULT_NT_MODEL,
        max_length: int = 1000,
    ):
        self.tokenizer = get_nt_tokenizer(model_name)
        self.max_length = max_length
        
        # Cache special token IDs
        self.pad_token_id = self.tokenizer.pad_token_id
        self.cls_token_id = self.tokenizer.cls_token_id
        self.sep_token_id = getattr(self.tokenizer, 'sep_token_id', None)
        self.mask_token_id = self.tokenizer.mask_token_id
        self.vocab_size = self.tokenizer.vocab_size
    
    def __call__(
        self,
        sequences: Union[str, List[str]],
        max_length: Optional[int] = None,
        padding: bool = True,
        truncation: bool = True,
        return_tensors: str = 'pt',
    ) -> Tuple[Tensor, Tensor]:
        """
        Tokenize DNA sequences with padding.
        
        Args:
            sequences: Single sequence or list of sequences.
            max_length: Override default max_length.
            padding: Whether to pad sequences.
            truncation: Whether to truncate sequences.
            return_tensors: Return type ('pt' for PyTorch).
            
        Returns:
            Tuple of (input_ids, attention_mask).
        """
        if isinstance(sequences, str):
            sequences = [sequences]
        
        max_length = max_length or self.max_length
        
        encoded = self.tokenizer(
            sequences,
            max_length=max_length,
            padding='max_length' if padding else False,
            truncation=truncation,
            return_tensors=return_tensors,
        )
        
        return encoded['input_ids'], encoded['attention_mask']
    
    def tokenize_unpad(
        self,
        sequences: Union[str, List[str]],
        max_length: Optional[int] = None,
        add_special_tokens: bool = True,
    ) -> Tuple[Tensor, Tensor, int]:
        """
        Tokenize sequences without padding for Partition-Attention.
        
        Args:
            sequences: Single sequence or list of sequences.
            max_length: Maximum length per sequence (truncation).
            add_special_tokens: Add [CLS] token.
            
        Returns:
            Tuple of:
            - tokens: Concatenated tokens of shape (total_tokens,)
            - cu_seqlens: Cumulative lengths of shape (num_sequences + 1,)
            - max_seqlen: Maximum sequence length
        """
        if isinstance(sequences, str):
            sequences = [sequences]
        
        max_length = max_length or self.max_length
        
        all_tokens = []
        seq_lengths = []
        
        for seq in sequences:
            encoded = self.tokenizer.encode(
                seq,
                add_special_tokens=add_special_tokens,
                truncation=True,
                max_length=max_length,
            )
            all_tokens.extend(encoded)
            seq_lengths.append(len(encoded))
        
        tokens = torch.tensor(all_tokens, dtype=torch.long)
        cu_seqlens = torch.zeros(len(seq_lengths) + 1, dtype=torch.int32)
        cu_seqlens[1:] = torch.tensor(seq_lengths).cumsum(0)
        max_seqlen = max(seq_lengths)
        
        return tokens, cu_seqlens, max_seqlen
    
    def decode(
        self,
        token_ids: Union[List[int], Tensor],
        skip_special_tokens: bool = True,
    ) -> str:
        """Decode token IDs back to DNA sequence."""
        if isinstance(token_ids, Tensor):
            token_ids = token_ids.tolist()
        
        return self.tokenizer.decode(
            token_ids,
            skip_special_tokens=skip_special_tokens,
        )
    
    def batch_decode(
        self,
        token_ids: Union[List[List[int]], Tensor],
        skip_special_tokens: bool = True,
    ) -> List[str]:
        """Decode batch of token IDs."""
        if isinstance(token_ids, Tensor):
            token_ids = token_ids.tolist()
        
        return self.tokenizer.batch_decode(
            token_ids,
            skip_special_tokens=skip_special_tokens,
        )


# Convenience functions for NT tokenization

def tokenize_nt(
    sequences: Union[str, List[str]],
    model_name: str = DEFAULT_NT_MODEL,
    max_length: int = 1000,
    padding: bool = True,
    truncation: bool = True,
) -> Tuple[Tensor, Tensor]:
    """
    Tokenize DNA sequences with NT 6-mer tokenizer with padding.
    
    Convenience function using NT tokenizer.
    
    Args:
        sequences: Single sequence or list of sequences.
        model_name: HuggingFace NT model name.
        max_length: Maximum sequence length in tokens.
        padding: Whether to pad sequences.
        truncation: Whether to truncate sequences.
        
    Returns:
        Tuple of (input_ids, attention_mask).
        
    Example:
        >>> tokens, mask = tokenize_nt(['ATCGATCGATCG', 'GCTAGCTA'])
        >>> tokens.shape
        torch.Size([2, 1000])
    """
    tokenizer = get_nt_tokenizer(model_name)
    
    if isinstance(sequences, str):
        sequences = [sequences]
    
    encoded = tokenizer(
        sequences,
        max_length=max_length,
        padding='max_length' if padding else False,
        truncation=truncation,
        return_tensors='pt',
    )
    
    return encoded['input_ids'], encoded['attention_mask']


def tokenize_nt_unpad(
    sequences: Union[str, List[str]],
    model_name: str = DEFAULT_NT_MODEL,
    max_length: int = 1000,
    add_special_tokens: bool = True,
) -> Tuple[Tensor, Tensor, int]:
    """
    Tokenize sequences with NT 6-mer tokenizer without padding.
    
    This is the efficient tokenization method that concatenates all
    sequences into a single tensor without padding. Use with models
    that support variable-length attention via cumulative sequence lengths.
    
    Args:
        sequences: Single sequence or list of sequences.
        model_name: HuggingFace NT model name.
        max_length: Maximum length per sequence (truncation).
        add_special_tokens: Add [CLS] token.
        
    Returns:
        Tuple of:
        - tokens: Concatenated tokens of shape (total_tokens,)
        - cu_seqlens: Cumulative lengths of shape (num_sequences + 1,)
        - max_seqlen: Maximum sequence length in batch
        
    Example:
        >>> tokens, cu_lens, max_len = tokenize_nt_unpad(['ATCGATCG', 'GCTAGCTA'])
        >>> tokens.shape
        torch.Size([6])  # Combined length without padding (depends on sequence)
        >>> cu_lens
        tensor([0, 3, 6], dtype=torch.int32)
    """
    tokenizer = get_nt_tokenizer(model_name)
    
    if isinstance(sequences, str):
        sequences = [sequences]
    
    all_tokens = []
    seq_lengths = []
    
    for seq in sequences:
        encoded = tokenizer.encode(
            seq,
            add_special_tokens=add_special_tokens,
            truncation=True,
            max_length=max_length,
        )
        all_tokens.extend(encoded)
        seq_lengths.append(len(encoded))
    
    tokens = torch.tensor(all_tokens, dtype=torch.long)
    cu_seqlens = torch.zeros(len(seq_lengths) + 1, dtype=torch.int32)
    cu_seqlens[1:] = torch.tensor(seq_lengths).cumsum(0)
    max_seqlen = max(seq_lengths)
    
    return tokens, cu_seqlens, max_seqlen


def tokens_to_sequences_nt(
    tokens: Tensor,
    cu_seqlens: Tensor,
    model_name: str = DEFAULT_NT_MODEL,
    skip_special_tokens: bool = True,
) -> List[str]:
    """
    Decode unpadded NT tokens back to sequences.
    
    Args:
        tokens: Concatenated tokens from tokenize_nt_unpad.
        cu_seqlens: Cumulative sequence lengths.
        model_name: HuggingFace NT model name.
        skip_special_tokens: Skip special tokens in output.
        
    Returns:
        List of decoded DNA sequences.
    """
    tokenizer = get_nt_tokenizer(model_name)
    
    sequences = []
    for i in range(len(cu_seqlens) - 1):
        start = cu_seqlens[i].item()
        end = cu_seqlens[i + 1].item()
        seq_tokens = tokens[start:end].tolist()
        decoded = tokenizer.decode(seq_tokens, skip_special_tokens=skip_special_tokens)
        sequences.append(decoded)
    
    return sequences


def get_nt_vocab_size(
    model_name: str = DEFAULT_NT_MODEL
) -> int:
    """
    Get vocabulary size for the NT tokenizer.
    
    Args:
        model_name: HuggingFace NT model name.
        
    Returns:
        Vocabulary size.
    """
    tokenizer = get_nt_tokenizer(model_name)
    return tokenizer.vocab_size


def get_nt_special_tokens(
    model_name: str = DEFAULT_NT_MODEL
) -> dict:
    """
    Get special token IDs for NT tokenizer.
    
    Args:
        model_name: HuggingFace NT model name.
        
    Returns:
        Dictionary with special token IDs.
    """
    tokenizer = get_nt_tokenizer(model_name)
    return {
        'pad_token_id': tokenizer.pad_token_id,
        'cls_token_id': tokenizer.cls_token_id,
        'sep_token_id': getattr(tokenizer, 'sep_token_id', None),
        'mask_token_id': tokenizer.mask_token_id,
        'unk_token_id': getattr(tokenizer, 'unk_token_id', None),
    }


def is_nt_model(model_name: str) -> bool:
    """
    Check if a model name corresponds to a Nucleotide Transformer model.
    
    Args:
        model_name: Model name or path.
        
    Returns:
        True if the model is an NT model.
    """
    nt_identifiers = [
        'nucleotide-transformer',
        'InstaDeepAI/nucleotide',
    ]
    return any(identifier in model_name for identifier in nt_identifiers)
