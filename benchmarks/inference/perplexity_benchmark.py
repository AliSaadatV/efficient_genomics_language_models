"""
Pseudo-perplexity benchmark for validating efficient implementation correctness.

This module computes pseudo-perplexity for both the original HuggingFace
implementation and the efficient implementation to validate that they
produce equivalent results. This is similar to the validation approach
used in the ESM-Efficient paper.

Pseudo-perplexity is computed by:
1. Masking each position in a sequence one at a time
2. Getting the model's predicted probability for the masked token
3. Computing: PPL = exp(-1/N * sum(log(p_i)))

Lower pseudo-perplexity indicates the model is more confident about the
original tokens, and matching values between implementations validates
that the efficient implementation preserves model behavior.
"""

import gc
import json
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, asdict

import torch
import numpy as np
from tqdm import tqdm

# Import from main package
# Note: Install package with `pip install -e .` from repo root
from efficient_glm import (
    EfficientGENALM, 
    tokenize, 
    tokenize_unpad,
    EfficientNT,
    VanillaNT,
    VanillaGENALM,
    tokenize_nt,
    tokenize_nt_unpad,
    is_nt_model,
)
from efficient_glm.registry import get_hf_model_name


@dataclass
class PerplexityResult:
    """Results from a perplexity benchmark."""
    model_name: str
    implementation: str  # 'original' or 'efficient'
    num_sequences: int
    avg_seq_length: float
    
    # Perplexity metrics
    mean_perplexity: float
    std_perplexity: float
    min_perplexity: float
    max_perplexity: float
    median_perplexity: float
    
    # Per-sequence perplexities
    perplexities: List[float]
    
    # Timing
    total_time_seconds: float
    device: str = "cuda"
    dtype: str = "bfloat16"


@dataclass
class PerplexityComparisonResult:
    """Comparison results between original and efficient implementations."""
    model_name: str
    num_sequences: int
    
    # Original implementation results
    original_mean_ppl: float
    original_std_ppl: float
    
    # Efficient implementation results
    efficient_mean_ppl: float
    efficient_std_ppl: float
    
    # Comparison metrics
    mse: float  # Mean squared error between perplexities
    mae: float  # Mean absolute error
    correlation: float  # Pearson correlation
    max_diff: float  # Maximum absolute difference
    
    # Relative error metrics (more appropriate for large perplexity values)
    relative_mae: float = 0.0  # MAE / mean_original
    relative_mse: float = 0.0  # MSE / mean_original^2
    
    # Indicates if implementations match
    # Uses correlation > 0.999 AND relative_mae < 1% as criteria
    implementations_match: bool = False


def generate_random_sequences(
    num_sequences: int,
    seq_length: int,
    seed: int = 42
) -> List[str]:
    """Generate random DNA sequences for benchmarking."""
    random.seed(seed)
    bases = "ATCG"
    return [
        ''.join(random.choices(bases, k=seq_length))
        for _ in range(num_sequences)
    ]


def load_real_sequences(
    num_sequences: int,
    seq_length: int,
    dataset_name: str = "InstaDeepAI/nucleotide_transformer_downstream_tasks_revised",
    task_name: str = "H3K27ac",
    seed: int = 42,
) -> List[str]:
    """
    Load real genomic sequences from HuggingFace dataset.
    
    This provides more realistic perplexity evaluation compared to random sequences,
    as real genomic sequences have inherent structure that models should capture.
    
    Args:
        num_sequences: Number of sequences to load.
        seq_length: Target sequence length (sequences will be truncated/padded).
        dataset_name: HuggingFace dataset name.
        task_name: Task/subset name in the dataset.
        seed: Random seed for shuffling.
        
    Returns:
        List of DNA sequences.
    """
    try:
        from datasets import load_dataset
        
        print(f"Loading real sequences from {dataset_name}/{task_name}...")
        dataset = load_dataset(dataset_name, task_name, split='train')
        
        # Shuffle and select
        random.seed(seed)
        indices = list(range(len(dataset)))
        random.shuffle(indices)
        indices = indices[:num_sequences]
        
        sequences = []
        for idx in indices:
            seq = dataset[idx]['sequence']
            # Truncate or sample from longer sequences
            if len(seq) > seq_length:
                # Take a random subsequence
                start = random.randint(0, len(seq) - seq_length)
                seq = seq[start:start + seq_length]
            elif len(seq) < seq_length:
                # Pad with random nucleotides (less ideal but maintains length)
                bases = "ATCG"
                seq = seq + ''.join(random.choices(bases, k=seq_length - len(seq)))
            sequences.append(seq)
        
        print(f"Loaded {len(sequences)} real genomic sequences")
        return sequences
        
    except Exception as e:
        print(f"Warning: Could not load real sequences: {e}")
        print("Falling back to random sequences...")
        return generate_random_sequences(num_sequences, seq_length, seed)


def clear_memory():
    """Clear GPU memory cache."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def compute_pseudo_perplexity_original(
    model: Any,
    tokenizer: Any,
    sequences: List[str],
    device: str = 'cuda',
    model_name: str = None,
    batch_size: int = 1,
) -> Tuple[List[float], float]:
    """
    Compute pseudo-perplexity for sequences using the original HuggingFace model.
    
    For BERT-style masked language models:
    - Mask each position one at a time
    - Get probability of the original token
    - PPL = exp(-1/N * sum(log(p_i)))
    
    Args:
        model: Original HuggingFace model (AutoModelForMaskedLM or VanillaNT).
        tokenizer: HuggingFace tokenizer.
        sequences: List of DNA sequences.
        device: Device to use.
        model_name: Model name for determining model type.
        batch_size: Batch size for processing.
        
    Returns:
        Tuple of (list of perplexities, total time).
    """
    use_nt = model_name is not None and is_nt_model(model_name)
    
    # Get mask token ID
    if use_nt:
        mask_token_id = tokenizer.tokenizer.mask_token_id if hasattr(tokenizer, 'tokenizer') else tokenizer.mask_token_id
    else:
        mask_token_id = tokenizer.mask_token_id
    
    perplexities = []
    start_time = time.time()
    
    for seq in tqdm(sequences, desc="Computing perplexity (original)"):
        # Tokenize the sequence
        if use_nt and hasattr(tokenizer, 'tokenizer'):
            encoded = tokenizer.tokenizer(
                seq,
                padding=False,
                truncation=True,
                max_length=2048,
                return_tensors='pt'
            )
        else:
            encoded = tokenizer(
                seq,
                padding=False,
                truncation=True,
                max_length=512,
                return_tensors='pt'
            )
        
        input_ids = encoded['input_ids'].to(device)
        attention_mask = encoded['attention_mask'].to(device)
        
        seq_len = input_ids.shape[1]
        log_probs_sum = 0.0
        num_tokens = 0
        
        # For efficiency, process in batches of masked positions
        with torch.no_grad():
            for i in range(seq_len):
                # Skip special tokens (CLS, SEP, PAD)
                token_id = input_ids[0, i].item()
                if token_id in [tokenizer.cls_token_id if hasattr(tokenizer, 'cls_token_id') else 0,
                               tokenizer.sep_token_id if hasattr(tokenizer, 'sep_token_id') else 0,
                               tokenizer.pad_token_id if hasattr(tokenizer, 'pad_token_id') else 0]:
                    continue
                
                # Create masked input
                masked_input = input_ids.clone()
                masked_input[0, i] = mask_token_id
                
                # Get model predictions
                if use_nt:
                    # For NT models with VanillaNT
                    outputs = model(masked_input, attention_mask=attention_mask)
                    logits = outputs.logits if hasattr(outputs, 'logits') else outputs
                else:
                    outputs = model(input_ids=masked_input, attention_mask=attention_mask)
                    logits = outputs.logits if hasattr(outputs, 'logits') else outputs.last_hidden_state
                
                # Get probability of the original token
                probs = torch.softmax(logits[0, i], dim=-1)
                token_prob = probs[token_id].item()
                
                # Avoid log(0)
                if token_prob > 0:
                    log_probs_sum += np.log(token_prob)
                    num_tokens += 1
        
        # Compute perplexity for this sequence
        if num_tokens > 0:
            avg_log_prob = log_probs_sum / num_tokens
            ppl = np.exp(-avg_log_prob)
            perplexities.append(ppl)
        else:
            perplexities.append(float('inf'))
    
    total_time = time.time() - start_time
    return perplexities, total_time


def compute_pseudo_perplexity_efficient(
    model: Any,
    tokenizer: Any,
    sequences: List[str],
    device: str = 'cuda',
    model_name: str = None,
    batch_size: int = 1,
) -> Tuple[List[float], float]:
    """
    Compute pseudo-perplexity for sequences using the efficient implementation.
    
    Args:
        model: Efficient model (EfficientGENALM or EfficientNT).
        tokenizer: Tokenizer.
        sequences: List of DNA sequences.
        device: Device to use.
        model_name: Model name for determining model type.
        batch_size: Batch size for processing.
        
    Returns:
        Tuple of (list of perplexities, total time).
    """
    use_nt = model_name is not None and is_nt_model(model_name)
    
    # Get mask token ID
    if use_nt:
        mask_token_id = tokenizer.tokenizer.mask_token_id if hasattr(tokenizer, 'tokenizer') else tokenizer.mask_token_id
    else:
        mask_token_id = tokenizer.mask_token_id
    
    perplexities = []
    start_time = time.time()
    
    for seq in tqdm(sequences, desc="Computing perplexity (efficient)"):
        # Tokenize the sequence using the tokenizer directly
        # IMPORTANT: Use padding=False to match original implementation exactly
        # This ensures fair comparison (same attention masks, same sequence lengths)
        if use_nt:
            # Use tokenizer directly for NT models (same as original implementation)
            if hasattr(tokenizer, 'tokenizer'):
                encoded = tokenizer.tokenizer(
                    seq,
                    padding=False,
                    truncation=True,
                    max_length=2048,
                    return_tensors='pt'
                )
            else:
                encoded = tokenizer(
                    seq,
                    padding=False,
                    truncation=True,
                    max_length=2048,
                    return_tensors='pt'
                )
            input_ids = encoded['input_ids'].to(device)
            attention_mask = encoded['attention_mask'].to(device)
        else:
            # Use tokenizer directly for GENA-LM models with padding=False (same as original)
            encoded = tokenizer(
                seq,
                padding=False,
                truncation=True,
                max_length=512,
                return_tensors='pt'
            )
            input_ids = encoded['input_ids'].to(device)
            attention_mask = encoded['attention_mask'].to(device)
        
        seq_len = input_ids.shape[1]
        log_probs_sum = 0.0
        num_tokens = 0
        
        # Get CLS/SEP/PAD token IDs for skipping
        cls_id = tokenizer.cls_token_id if hasattr(tokenizer, 'cls_token_id') else (tokenizer.tokenizer.cls_token_id if hasattr(tokenizer, 'tokenizer') else 0)
        sep_id = tokenizer.sep_token_id if hasattr(tokenizer, 'sep_token_id') else (tokenizer.tokenizer.sep_token_id if hasattr(tokenizer, 'tokenizer') else 0)
        pad_id = tokenizer.pad_token_id if hasattr(tokenizer, 'pad_token_id') else (tokenizer.tokenizer.pad_token_id if hasattr(tokenizer, 'tokenizer') else 0)
        
        with torch.no_grad():
            for i in range(seq_len):
                # Skip special tokens
                token_id = input_ids[0, i].item()
                if token_id in [cls_id, sep_id, pad_id]:
                    continue
                
                # Create masked input
                masked_input = input_ids.clone()
                masked_input[0, i] = mask_token_id
                
                # Get model predictions
                # Handle both dict outputs and object outputs consistently with original
                if use_nt:
                    outputs = model(masked_input, attention_mask=attention_mask)
                    if isinstance(outputs, dict):
                        logits = outputs['logits']
                    elif hasattr(outputs, 'logits'):
                        logits = outputs.logits
                    else:
                        logits = outputs
                else:
                    outputs = model(masked_input, attention_mask=attention_mask)
                    if isinstance(outputs, dict):
                        logits = outputs['logits']
                    elif hasattr(outputs, 'logits'):
                        logits = outputs.logits
                    elif hasattr(outputs, 'last_hidden_state'):
                        logits = outputs.last_hidden_state
                    else:
                        logits = outputs
                
                # Get probability of the original token
                probs = torch.softmax(logits[0, i], dim=-1)
                token_prob = probs[token_id].item()
                
                # Avoid log(0)
                if token_prob > 0:
                    log_probs_sum += np.log(token_prob)
                    num_tokens += 1
        
        # Compute perplexity for this sequence
        if num_tokens > 0:
            avg_log_prob = log_probs_sum / num_tokens
            ppl = np.exp(-avg_log_prob)
            perplexities.append(ppl)
        else:
            perplexities.append(float('inf'))
    
    total_time = time.time() - start_time
    return perplexities, total_time


def run_perplexity_benchmark(
    model_name: str = 'AIRI-Institute/gena-lm-bert-base-t2t-multi',
    num_sequences: int = 50,
    seq_length: int = 256,
    device: str = 'cuda',
    dtype: torch.dtype = torch.bfloat16,
    seed: int = 42,
    output_dir: Optional[str] = None,
    use_real_sequences: bool = False,
) -> Dict[str, Any]:
    """
    Run pseudo-perplexity benchmark comparing original and efficient implementations.
    
    Args:
        model_name: HuggingFace model name.
        num_sequences: Number of sequences to benchmark.
        seq_length: Length of each sequence.
        device: Device to use.
        dtype: Data type for model.
        seed: Random seed.
        output_dir: Directory to save results.
        use_real_sequences: If True, use real genomic sequences from HuggingFace
            instead of random sequences. This provides more realistic perplexity
            values but requires downloading the dataset.
        
    Returns:
        Dictionary with benchmark results.
    """
    from transformers import AutoModelForMaskedLM, AutoTokenizer
    
    print(f"\n{'='*60}")
    print(f"Pseudo-Perplexity Benchmark")
    print(f"{'='*60}")
    print(f"Model: {model_name}")
    print(f"Sequence source: {'real genomic' if use_real_sequences else 'random'}")
    print(f"Sequences: {num_sequences} x {seq_length} bp")
    print(f"Device: {device}")
    print(f"Dtype: {dtype}")
    print()
    
    # Resolve model alias to HuggingFace name
    hf_model_name = get_hf_model_name(model_name)
    if hf_model_name != model_name:
        print(f"Resolved to: {hf_model_name}")
    
    use_nt = is_nt_model(hf_model_name)
    
    # Generate test sequences
    if use_real_sequences:
        print("Loading real genomic sequences...")
        sequences = load_real_sequences(num_sequences, seq_length, seed=seed)
    else:
        print("Generating random DNA sequences...")
        sequences = generate_random_sequences(num_sequences, seq_length, seed=seed)
    avg_seq_length = np.mean([len(s) for s in sequences])
    
    results = {
        'model_name': model_name,
        'num_sequences': num_sequences,
        'seq_length': seq_length,
        'device': device,
        'dtype': str(dtype),
        'seed': seed,
        'sequence_source': 'real_genomic' if use_real_sequences else 'random',
    }
    
    # =========================================================================
    # Benchmark Original Implementation
    # =========================================================================
    print("\n[1/2] Loading original model...")
    clear_memory()
    
    try:
        if use_nt:
            from efficient_glm.tokenization import get_nt_tokenizer
            tokenizer_orig = get_nt_tokenizer(hf_model_name)
            # Use VanillaNT for original NT models
            model_orig = VanillaNT.from_pretrained(hf_model_name, device=device, dtype=dtype)
        else:
            tokenizer_orig = AutoTokenizer.from_pretrained(hf_model_name, trust_remote_code=True)
            # Use VanillaGENALM which properly handles Pre-LN architecture
            # (AutoModelForMaskedLM doesn't properly load GENA-LM's Pre-LN weights)
            model_orig = VanillaGENALM.from_pretrained(hf_model_name, device=device, dtype=dtype)
        
        model_orig.eval()
        
        print("Computing pseudo-perplexity (original)...")
        orig_perplexities, orig_time = compute_pseudo_perplexity_original(
            model_orig, tokenizer_orig, sequences, device, hf_model_name
        )
        
        results['original'] = {
            'mean_perplexity': float(np.mean(orig_perplexities)),
            'std_perplexity': float(np.std(orig_perplexities)),
            'min_perplexity': float(np.min(orig_perplexities)),
            'max_perplexity': float(np.max(orig_perplexities)),
            'median_perplexity': float(np.median(orig_perplexities)),
            'perplexities': [float(p) for p in orig_perplexities],
            'total_time_seconds': orig_time,
        }
        
        print(f"  Mean PPL: {results['original']['mean_perplexity']:.4f} ± {results['original']['std_perplexity']:.4f}")
        
        # Clean up
        del model_orig
        del tokenizer_orig
        clear_memory()
        
    except Exception as e:
        print(f"  Error with original model: {e}")
        results['original'] = {'error': str(e)}
    
    # =========================================================================
    # Benchmark Efficient Implementation
    # =========================================================================
    print("\n[2/2] Loading efficient model...")
    clear_memory()
    
    try:
        if use_nt:
            from efficient_glm.tokenization import get_nt_tokenizer
            tokenizer_eff = get_nt_tokenizer(hf_model_name)
            model_eff = EfficientNT.from_pretrained(hf_model_name, device=device, dtype=dtype)
        else:
            tokenizer_eff = AutoTokenizer.from_pretrained(hf_model_name, trust_remote_code=True)
            model_eff = EfficientGENALM.from_pretrained(hf_model_name, device=device, dtype=dtype)
        
        model_eff.eval()
        
        print("Computing pseudo-perplexity (efficient)...")
        eff_perplexities, eff_time = compute_pseudo_perplexity_efficient(
            model_eff, tokenizer_eff, sequences, device, hf_model_name
        )
        
        results['efficient'] = {
            'mean_perplexity': float(np.mean(eff_perplexities)),
            'std_perplexity': float(np.std(eff_perplexities)),
            'min_perplexity': float(np.min(eff_perplexities)),
            'max_perplexity': float(np.max(eff_perplexities)),
            'median_perplexity': float(np.median(eff_perplexities)),
            'perplexities': [float(p) for p in eff_perplexities],
            'total_time_seconds': eff_time,
        }
        
        print(f"  Mean PPL: {results['efficient']['mean_perplexity']:.4f} ± {results['efficient']['std_perplexity']:.4f}")
        
        # Clean up
        del model_eff
        del tokenizer_eff
        clear_memory()
        
    except Exception as e:
        print(f"  Error with efficient model: {e}")
        results['efficient'] = {'error': str(e)}
    
    # =========================================================================
    # Compare Results
    # =========================================================================
    if 'perplexities' in results.get('original', {}) and 'perplexities' in results.get('efficient', {}):
        orig_ppl = np.array(results['original']['perplexities'])
        eff_ppl = np.array(results['efficient']['perplexities'])
        
        # Remove infinities for comparison
        valid_mask = np.isfinite(orig_ppl) & np.isfinite(eff_ppl)
        orig_valid = orig_ppl[valid_mask]
        eff_valid = eff_ppl[valid_mask]
        
        if len(orig_valid) > 0:
            mse = float(np.mean((orig_valid - eff_valid) ** 2))
            mae = float(np.mean(np.abs(orig_valid - eff_valid)))
            max_diff = float(np.max(np.abs(orig_valid - eff_valid)))
            
            # Compute relative error metrics (more appropriate for large values like perplexity)
            mean_orig = float(np.mean(orig_valid))
            relative_mae = mae / mean_orig if mean_orig > 0 else float('inf')
            relative_mse = mse / (mean_orig ** 2) if mean_orig > 0 else float('inf')
            
            # Pearson correlation
            if len(orig_valid) > 1:
                correlation = float(np.corrcoef(orig_valid, eff_valid)[0, 1])
            else:
                correlation = 1.0
            
            # Check if implementations match using relative error and correlation
            # Criteria: correlation > 0.999 AND relative MAE < 1%
            # This is more appropriate than absolute MSE for perplexity values
            # which can be in the thousands or tens of thousands
            correlation_threshold = 0.999
            relative_error_threshold = 0.01  # 1% relative error
            
            implementations_match = (
                correlation > correlation_threshold and 
                relative_mae < relative_error_threshold
            )
            
            results['comparison'] = {
                'mse': mse,
                'mae': mae,
                'max_diff': max_diff,
                'correlation': correlation,
                'relative_mae': relative_mae,
                'relative_mse': relative_mse,
                'implementations_match': implementations_match,
                'num_valid_sequences': int(valid_mask.sum()),
            }
            
            print(f"\n{'='*60}")
            print("Comparison Results")
            print(f"{'='*60}")
            print(f"  MSE:           {mse:.6f}")
            print(f"  MAE:           {mae:.6f}")
            print(f"  Max Diff:      {max_diff:.6f}")
            print(f"  Relative MAE:  {relative_mae:.6f} ({relative_mae*100:.4f}%)")
            print(f"  Correlation:   {correlation:.6f}")
            print(f"  Match:         {'YES' if implementations_match else 'NO'}")
            print(f"  (Criteria: correlation > {correlation_threshold} AND relative_mae < {relative_error_threshold*100}%)")
    
    # Save results
    if output_dir:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        results_file = output_path / 'perplexity.json'
        with open(results_file, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to: {results_file}")
    
    return results


def main():
    """Run perplexity benchmark from command line."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Pseudo-perplexity validation benchmark")
    parser.add_argument('--model', type=str, default='AIRI-Institute/gena-lm-bert-base-t2t-multi',
                       help='Model name')
    parser.add_argument('--num-sequences', type=int, default=50,
                       help='Number of sequences to benchmark')
    parser.add_argument('--seq-length', type=int, default=256,
                       help='Length of each sequence')
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device to use')
    parser.add_argument('--output', type=str, default='results/inference',
                       help='Output directory')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    parser.add_argument('--real-sequences', action='store_true',
                       help='Use real genomic sequences instead of random sequences. '
                            'This provides more realistic perplexity values but requires '
                            'downloading the HuggingFace dataset.')
    
    args = parser.parse_args()
    
    results = run_perplexity_benchmark(
        model_name=args.model,
        num_sequences=args.num_sequences,
        seq_length=args.seq_length,
        device=args.device,
        seed=args.seed,
        output_dir=args.output,
        use_real_sequences=args.real_sequences,
    )
    
    return results


if __name__ == '__main__':
    main()
