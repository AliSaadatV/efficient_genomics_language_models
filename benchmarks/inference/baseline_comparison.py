"""
Baseline comparison benchmarks for Efficient DNA Language Models.

This module compares original HuggingFace models against efficient
implementations to measure:
- Speedup factor (throughput improvement)
- Memory reduction factor
- Latency reduction

Comparison Modes (following ESM-Efficient paper methodology):

For Speed/Memory Benchmarks (Fig 1A/1B style):
    - Original: Vanilla HuggingFace with BF16, standard attention, padded batching
    - Efficient: Optimized with BF16, FlashAttention, packing
    - Fair comparison: speedup comes from algorithmic optimizations, not precision

For Correctness Benchmarks (Fig 2A/2B style):
    - Original: Vanilla HuggingFace with FP32 (higher precision reference)
    - Efficient: Optimized with BF16
    - Verifies that lower precision maintains accuracy

These metrics are key for demonstrating the efficiency gains similar to
ESM-Efficient paper benchmarks.
"""

import gc
import json
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Union
from dataclasses import dataclass, asdict, field

import torch
import numpy as np
import pandas as pd
from tqdm import tqdm

# Import from main package
# Note: Install package with `pip install -e .` from repo root
from efficient_glm import (
    EfficientGENALM, 
    tokenize, 
    tokenize_unpad,
    EfficientNT,
    VanillaNT,
    tokenize_nt,
    tokenize_nt_unpad,
    is_nt_model,
    ImplementationMode,
    get_mode_display_name,
)


# Model name mappings for convenience
MODEL_ALIASES = {
    # GENA-LM models
    'genalm-110m': 'AIRI-Institute/gena-lm-bert-base-t2t-multi',
    'genalm-336m': 'AIRI-Institute/gena-lm-bert-large-t2t',
    # Nucleotide Transformer v1 models
    'nt-500m': 'InstaDeepAI/nucleotide-transformer-500m-human-ref',
    'nt-2.5b': 'InstaDeepAI/nucleotide-transformer-2.5b-multi-species',
}

# Display names for plots (referred to by parameter size)
MODEL_DISPLAY_NAMES = {
    'genalm-110m': 'GENA-LM 110M',
    'genalm-336m': 'GENA-LM 336M',
    'nt-500m': 'NT 500M',
    'nt-2.5b': 'NT 2.5B',
}


def get_model_display_name(model_key: str) -> str:
    """Get display name for a model key."""
    return MODEL_DISPLAY_NAMES.get(model_key, model_key.capitalize())


@dataclass
class BaselineComparisonResult:
    """Results from a baseline comparison benchmark."""
    model_name: str
    model_alias: str
    num_sequences: int
    seq_length: int
    batch_size: int
    num_runs: int
    
    # Original model metrics
    original_throughput_seq_per_sec: float
    original_latency_ms_per_seq: float
    original_peak_memory_gb: float
    original_model_memory_gb: float
    
    # Efficient model metrics
    efficient_throughput_seq_per_sec: float
    efficient_latency_ms_per_seq: float
    efficient_peak_memory_gb: float
    efficient_model_memory_gb: float
    
    # Improvement metrics
    speedup_factor: float
    memory_reduction_factor: float
    latency_reduction_percent: float
    
    # Configuration
    use_partition_attention: bool = True
    quantization: Optional[str] = None
    device: str = "cuda"
    dtype: str = "bfloat16"
    
    # Implementation mode tracking (ESM-Efficient alignment)
    original_mode: str = "original_bf16"   # Original implementation mode
    efficient_mode: str = "efficient_bf16"  # Efficient implementation mode
    original_precision: str = "bf16"        # Original model precision
    efficient_precision: str = "bf16"       # Efficient model precision
    benchmark_type: str = "throughput"    # 'throughput' or 'correctness'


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


def clear_memory():
    """Clear GPU memory cache."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def get_memory_stats() -> Tuple[float, float]:
    """Get current and peak GPU memory in GB."""
    if torch.cuda.is_available():
        current = torch.cuda.memory_allocated() / (1024 ** 3)
        peak = torch.cuda.max_memory_allocated() / (1024 ** 3)
        return current, peak
    return 0.0, 0.0


def load_original_model(
    model_name: str,
    device: str = 'cuda',
    dtype: torch.dtype = None,
    precision: str = 'bf16',
) -> Tuple[Any, Any]:
    """
    Load the original HuggingFace model (GENA-LM) or VanillaNT (for NT models).
    
    Precision options (following ESM-Efficient paper methodology):
    - 'bf16': Default for speed/memory benchmarks (Fig 1 style) - fair comparison
    - 'fp32': For correctness benchmarks (Fig 2 style) - higher precision reference
    
    Args:
        model_name: HuggingFace model name.
        device: Device to use.
        dtype: Data type (deprecated, use precision instead).
        precision: Precision string ('fp32', 'bf16', 'fp16'). Default: 'bf16'.
        
    Returns:
        Tuple of (model, tokenizer).
    """
    from transformers import AutoModel, AutoTokenizer
    
    # Parse precision to dtype
    precision_map = {
        'fp32': torch.float32,
        'float32': torch.float32,
        'bf16': torch.bfloat16,
        'bfloat16': torch.bfloat16,
        'fp16': torch.float16,
        'float16': torch.float16,
    }
    
    # Handle dtype vs precision (dtype takes precedence for backward compatibility)
    if dtype is not None:
        actual_dtype = dtype
    else:
        precision_lower = precision.lower()
        if precision_lower not in precision_map:
            raise ValueError(f"Unknown precision: {precision}. Valid: {list(precision_map.keys())}")
        actual_dtype = precision_map[precision_lower]
    
    clear_memory()
    
    # Use appropriate tokenizer based on model type
    use_nt = is_nt_model(model_name)
    if use_nt:
        from efficient_glm.tokenization import get_nt_tokenizer
        tokenizer = get_nt_tokenizer(model_name)
    else:
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    
    # For NT models, use VanillaNT which properly handles SwiGLU weight loading
    # HuggingFace's AutoModel.from_pretrained cannot load NT models correctly due to
    # a SwiGLU weight dimension mismatch in their custom model code.
    if use_nt:
        model = VanillaNT.from_pretrained(
            model_name,
            device=device,
            dtype=actual_dtype,
        )
        model.eval()
        return model, tokenizer
    
    # For GENA-LM models, use standard HuggingFace loading
    # Try loading with safetensors first (avoids torch.load security restrictions in PyTorch 2.5+)
    # Fall back to regular loading if safetensors not available
    try:
        model = AutoModel.from_pretrained(
            model_name,
            trust_remote_code=True,
            torch_dtype=actual_dtype,
            use_safetensors=True,  # Force safetensors to avoid torch.load issues
        )
    except Exception as e:
        # If safetensors fails, try regular loading (may fail on PyTorch <2.6)
        import warnings
        warnings.warn(
            f"Failed to load {model_name} with safetensors: {e}. "
            f"Trying regular loading (may fail on PyTorch <2.6)."
        )
        model = AutoModel.from_pretrained(
            model_name,
            trust_remote_code=True,
            torch_dtype=actual_dtype,
        )
    
    model = model.to(device)
    model.eval()
    
    return model, tokenizer


def benchmark_original_model(
    model: Any,
    tokenizer: Any,
    sequences: List[str],
    num_runs: int = 3,
    device: str = 'cuda',
    model_name: str = None,
) -> Dict[str, float]:
    """
    Benchmark the original HuggingFace model.
    
    Args:
        model: Original HuggingFace model.
        tokenizer: HuggingFace tokenizer.
        sequences: List of DNA sequences.
        num_runs: Number of benchmark runs.
        device: Device being used.
        model_name: Model name to determine max_length for tokenization.
        
    Returns:
        Dictionary with benchmark results.
    """
    # Determine appropriate max_length based on model type
    use_nt = model_name is not None and is_nt_model(model_name)
    if use_nt:
        # NT models: max 1000 tokens for 2.5B, 2048 for v2 models
        # Estimate: ~6 nucleotides per token, so max_length should be much higher
        # Use a reasonable default that works for all NT models
        max_length = 2048  # Works for all NT models
    else:
        # GENA-LM models: use 512 as default
        max_length = 512
    
    # Tokenize sequences with appropriate settings
    # For NT models, use the tokenizer directly; for GENA-LM, use standard approach
    if use_nt and hasattr(tokenizer, 'tokenizer'):
        # NT tokenizer wrapper - use the underlying tokenizer
        encoded = tokenizer.tokenizer(
            sequences,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors='pt'
        )
    else:
        # Standard HuggingFace tokenizer
        encoded = tokenizer(
            sequences,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors='pt'
        )
    
    input_ids = encoded['input_ids'].to(device)
    attention_mask = encoded['attention_mask'].to(device)
    
    # Validate token IDs are within vocabulary range to avoid CUDA asserts
    vocab_size = getattr(tokenizer, 'vocab_size', None) or getattr(tokenizer.tokenizer, 'vocab_size', None) if hasattr(tokenizer, 'tokenizer') else None
    if vocab_size is not None:
        if input_ids.max() >= vocab_size or input_ids.min() < 0:
            # Clamp invalid token IDs
            input_ids = torch.clamp(input_ids, min=0, max=vocab_size - 1)
    
    # Determine which forward method to use for fair comparison
    # VanillaNT has forward_representation() which matches what EfficientNT benchmark uses
    # This ensures we compare the same computation (embeddings + encoder only)
    use_forward_representation = hasattr(model, 'forward_representation') and use_nt
    
    # Warmup with error handling
    try:
        with torch.no_grad():
            for _ in range(3):
                if use_forward_representation:
                    _ = model.forward_representation(input_ids, attention_mask=attention_mask)
                else:
                    _ = model(input_ids=input_ids, attention_mask=attention_mask)
        
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except RuntimeError as e:
        if "CUDA" in str(e) or "device-side assert" in str(e):
            raise RuntimeError(
                f"CUDA error during warmup - likely token ID out of bounds. "
                f"Vocab size: {vocab_size}, Token ID range: [{input_ids.min().item()}, {input_ids.max().item()}]. "
                f"Try checking tokenizer configuration. Original error: {e}"
            ) from e
        raise
    
    # Reset memory tracking
    clear_memory()
    model_memory, _ = get_memory_stats()
    
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    
    # Benchmark speed with error handling
    latencies = []
    try:
        with torch.no_grad():
            for _ in range(num_runs):
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                
                start = time.perf_counter()
                if use_forward_representation:
                    _ = model.forward_representation(input_ids, attention_mask=attention_mask)
                else:
                    _ = model(input_ids=input_ids, attention_mask=attention_mask)
                
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                
                end = time.perf_counter()
                latencies.append(end - start)
    except RuntimeError as e:
        if "CUDA" in str(e) or "device-side assert" in str(e):
            raise RuntimeError(
                f"CUDA error during benchmarking - likely token ID out of bounds. "
                f"Vocab size: {vocab_size}, Token ID range: [{input_ids.min().item()}, {input_ids.max().item()}]. "
                f"Original error: {e}"
            ) from e
        raise
    
    # Get memory stats
    _, peak_memory = get_memory_stats()
    
    # Compute statistics
    num_sequences = len(sequences)
    total_time = sum(latencies)
    mean_latency = np.mean(latencies)
    throughput = (num_sequences * num_runs) / total_time
    latency_per_seq = (mean_latency / num_sequences) * 1000  # ms
    
    return {
        'throughput_seq_per_sec': throughput,
        'latency_ms_per_seq': latency_per_seq,
        'peak_memory_gb': peak_memory,
        'model_memory_gb': model_memory,
    }


def benchmark_efficient_model(
    model,
    sequences: List[str],
    use_partition_attention: bool = True,
    num_runs: int = 3,
    model_name: str = None,
) -> Dict[str, float]:
    """
    Benchmark the efficient model (EfficientGENALM or EfficientNT).
    
    Args:
        model: EfficientGENALM or EfficientNT model.
        sequences: List of DNA sequences.
        use_partition_attention: Whether to use Partition-Attention (unpadded).
        num_runs: Number of benchmark runs.
        model_name: Model name to determine tokenizer to use.
        
    Returns:
        Dictionary with benchmark results.
    """
    device = next(model.parameters()).device
    
    # Determine if this is an NT model
    use_nt = model_name is not None and is_nt_model(model_name)
    
    # Tokenize sequences with appropriate tokenizer
    if use_partition_attention:
        if use_nt:
            tokens, cu_seqlens, max_seqlen = tokenize_nt_unpad(sequences, model_name=model_name)
        else:
            tokens, cu_seqlens, max_seqlen = tokenize_unpad(sequences)
        tokens = tokens.to(device)
        cu_seqlens = cu_seqlens.to(device)
    else:
        if use_nt:
            tokens, attention_mask = tokenize_nt(sequences, model_name=model_name)
        else:
            tokens, attention_mask = tokenize(sequences)
        tokens = tokens.to(device)
        attention_mask = attention_mask.to(device)
    
    # Warmup
    with torch.no_grad():
        for _ in range(3):
            if use_partition_attention:
                _ = model.forward_representation(tokens, pad_args=(cu_seqlens, max_seqlen))
            else:
                _ = model.forward_representation(tokens, attention_mask=attention_mask)
    
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    
    # Reset memory tracking
    clear_memory()
    model_memory, _ = get_memory_stats()
    
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    
    # Benchmark speed
    latencies = []
    with torch.no_grad():
        for _ in range(num_runs):
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            
            start = time.perf_counter()
            
            if use_partition_attention:
                _ = model.forward_representation(tokens, pad_args=(cu_seqlens, max_seqlen))
            else:
                _ = model.forward_representation(tokens, attention_mask=attention_mask)
            
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            
            end = time.perf_counter()
            latencies.append(end - start)
    
    # Get memory stats
    _, peak_memory = get_memory_stats()
    
    # Compute statistics
    num_sequences = len(sequences)
    total_time = sum(latencies)
    mean_latency = np.mean(latencies)
    throughput = (num_sequences * num_runs) / total_time
    latency_per_seq = (mean_latency / num_sequences) * 1000  # ms
    
    return {
        'throughput_seq_per_sec': throughput,
        'latency_ms_per_seq': latency_per_seq,
        'peak_memory_gb': peak_memory,
        'model_memory_gb': model_memory,
    }


def run_single_comparison(
    model_name: str,
    num_sequences: int = 32,
    seq_length: int = 1024,
    num_runs: int = 3,
    use_partition_attention: bool = True,
    quantization: Optional[str] = None,
    device: str = 'cuda',
    dtype: torch.dtype = torch.float32,
    seed: int = 42,
) -> BaselineComparisonResult:
    """
    Run a single comparison between original and efficient model.
    
    The original model uses FP32 (32-bit) precision as baseline, while the
    efficient model uses BF16 (16-bit) with optimizations and optional quantization.
    
    Args:
        model_name: HuggingFace model name or alias ('base', 'large').
        num_sequences: Number of sequences to benchmark.
        seq_length: Length of each sequence.
        num_runs: Number of benchmark runs.
        use_partition_attention: Use Partition-Attention for efficient model.
        quantization: Quantization mode for efficient model (None=BF16, '8bit', '4bit').
        device: Device to use.
        dtype: Data type for original/baseline model (default: FP32).
        seed: Random seed.
        
    Returns:
        BaselineComparisonResult with comparison metrics.
    """
    # Resolve model alias
    model_alias = model_name
    if model_name in MODEL_ALIASES:
        model_name = MODEL_ALIASES[model_name]
    else:
        model_alias = 'custom'
    
    print(f"\n{'='*60}")
    print(f"Comparing: {model_name}")
    print(f"{'='*60}")
    
    # Generate test sequences
    sequences = generate_random_sequences(num_sequences, seq_length, seed)
    
    # Benchmark original model
    print("\n1. Benchmarking original HuggingFace model...")
    original_model_available = True
    try:
        original_model, original_tokenizer = load_original_model(model_name, device, dtype)
        original_results = benchmark_original_model(
            original_model, original_tokenizer, sequences, num_runs, device, model_name=model_name
        )
        
        # Clean up original model
        del original_model, original_tokenizer
        clear_memory()
        
    except Exception as e:
        error_msg = str(e)
        if 'architecture mismatch' in error_msg or 'cannot be loaded' in error_msg.lower():
            print(f"   SKIPPED: Original model cannot be loaded due to transformers compatibility issue.")
            print(f"            NT models have a known config/weight mismatch with recent transformers versions.")
            print(f"            Only EfficientNT benchmarks will be shown.")
        else:
            print(f"   Warning: Failed to benchmark original model: {e}")
        original_model_available = False
        original_results = {
            'throughput_seq_per_sec': 0.0,
            'latency_ms_per_seq': float('inf'),
            'peak_memory_gb': float('inf'),
            'model_memory_gb': float('inf'),
        }
    
    # Benchmark efficient model
    use_nt = is_nt_model(model_name)
    model_class_name = "EfficientNT" if use_nt else "EfficientGENALM"
    print(f"\n2. Benchmarking {model_class_name}...")
    try:
        if use_nt:
            efficient_model = EfficientNT.from_pretrained(
                model_name,
                quantization=quantization,
                device=device,
                dtype=dtype,
            )
        else:
            efficient_model = EfficientGENALM.from_pretrained(
                model_name,
                quantization=quantization,
                device=device,
                dtype=dtype,
            )
        efficient_model.eval()
        
        efficient_results = benchmark_efficient_model(
            efficient_model, sequences, use_partition_attention, num_runs,
            model_name=model_name
        )
        
        # Clean up efficient model
        del efficient_model
        clear_memory()
        
    except Exception as e:
        print(f"   Warning: Failed to benchmark efficient model: {e}")
        efficient_results = {
            'throughput_seq_per_sec': 0.0,
            'latency_ms_per_seq': float('inf'),
            'peak_memory_gb': float('inf'),
            'model_memory_gb': float('inf'),
        }
    
    # Calculate improvement metrics
    speedup_factor = (
        efficient_results['throughput_seq_per_sec'] / original_results['throughput_seq_per_sec']
        if original_results['throughput_seq_per_sec'] > 0 else 0.0
    )
    
    memory_reduction = (
        original_results['peak_memory_gb'] / efficient_results['peak_memory_gb']
        if efficient_results['peak_memory_gb'] > 0 else 0.0
    )
    
    latency_reduction = (
        (original_results['latency_ms_per_seq'] - efficient_results['latency_ms_per_seq'])
        / original_results['latency_ms_per_seq'] * 100
        if original_results['latency_ms_per_seq'] > 0 else 0.0
    )
    
    # Print summary
    print(f"\n{'='*60}")
    print("COMPARISON RESULTS")
    print(f"{'='*60}")
    if original_model_available:
        print(f"Original Model:")
        print(f"  Throughput: {original_results['throughput_seq_per_sec']:.1f} seq/s")
        print(f"  Latency: {original_results['latency_ms_per_seq']:.2f} ms/seq")
        print(f"  Peak Memory: {original_results['peak_memory_gb']:.3f} GB")
    else:
        print(f"Original Model: NOT AVAILABLE (transformers compatibility issue)")
    print(f"\nEfficient Model ({model_class_name}):")
    print(f"  Throughput: {efficient_results['throughput_seq_per_sec']:.1f} seq/s")
    print(f"  Latency: {efficient_results['latency_ms_per_seq']:.2f} ms/seq")
    print(f"  Peak Memory: {efficient_results['peak_memory_gb']:.3f} GB")
    if original_model_available and speedup_factor > 0:
        print(f"\nImprovement:")
        print(f"  Speedup: {speedup_factor:.2f}x")
        print(f"  Memory Reduction: {memory_reduction:.2f}x")
        print(f"  Latency Reduction: {latency_reduction:.1f}%")
    elif not original_model_available:
        print(f"\nNote: No comparison available (original model could not be loaded)")
    
    return BaselineComparisonResult(
        model_name=model_name,
        model_alias=model_alias,
        num_sequences=num_sequences,
        seq_length=seq_length,
        batch_size=num_sequences,
        num_runs=num_runs,
        original_throughput_seq_per_sec=original_results['throughput_seq_per_sec'],
        original_latency_ms_per_seq=original_results['latency_ms_per_seq'],
        original_peak_memory_gb=original_results['peak_memory_gb'],
        original_model_memory_gb=original_results['model_memory_gb'],
        efficient_throughput_seq_per_sec=efficient_results['throughput_seq_per_sec'],
        efficient_latency_ms_per_seq=efficient_results['latency_ms_per_seq'],
        efficient_peak_memory_gb=efficient_results['peak_memory_gb'],
        efficient_model_memory_gb=efficient_results['model_memory_gb'],
        speedup_factor=speedup_factor,
        memory_reduction_factor=memory_reduction,
        latency_reduction_percent=latency_reduction,
        use_partition_attention=use_partition_attention,
        quantization=quantization,
        device=device,
        dtype=str(dtype),
    )


def run_sequence_length_scaling(
    model_name: str,
    seq_lengths: List[int] = [256, 512, 1024, 2048, 2500, 2800, 3200, 3500, 4096],
    num_sequences: int = 16,
    num_runs: int = 3,
    device: str = 'cuda',
    dtype: torch.dtype = torch.float32,
    seed: int = 42,
) -> List[BaselineComparisonResult]:
    """
    Compare scaling behavior across sequence lengths.
    
    This demonstrates the O(n^2) vs O(n) memory complexity.
    Original model uses FP32, efficient model uses BF16 with optimizations.
    
    Args:
        model_name: HuggingFace model name or alias.
        seq_lengths: Sequence lengths to test.
        num_sequences: Number of sequences per test.
        num_runs: Number of benchmark runs.
        device: Device to use.
        dtype: Data type for original/baseline model (default: FP32).
        seed: Random seed.
        
    Returns:
        List of BaselineComparisonResult for each sequence length.
    """
    results = []
    
    for seq_len in tqdm(seq_lengths, desc="Benchmarking sequence lengths"):
        result = run_single_comparison(
            model_name=model_name,
            num_sequences=num_sequences,
            seq_length=seq_len,
            num_runs=num_runs,
            device=device,
            dtype=dtype,
            seed=seed,
        )
        results.append(result)
    
    return results


def run_batch_size_scaling(
    model_name: str,
    batch_sizes: List[int] = [1, 2, 4, 8, 16, 32],
    seq_length: int = 1024,
    num_runs: int = 3,
    device: str = 'cuda',
    dtype: torch.dtype = torch.float32,
    seed: int = 42,
) -> List[BaselineComparisonResult]:
    """
    Compare scaling behavior across batch sizes.
    
    Original model uses FP32, efficient model uses BF16 with optimizations.
    
    Args:
        model_name: HuggingFace model name or alias.
        batch_sizes: Batch sizes to test.
        seq_length: Sequence length.
        num_runs: Number of benchmark runs.
        device: Device to use.
        dtype: Data type for original/baseline model (default: FP32).
        seed: Random seed.
        
    Returns:
        List of BaselineComparisonResult for each batch size.
    """
    results = []
    
    for batch_size in tqdm(batch_sizes, desc="Benchmarking batch sizes"):
        result = run_single_comparison(
            model_name=model_name,
            num_sequences=batch_size,
            seq_length=seq_length,
            num_runs=num_runs,
            device=device,
            dtype=dtype,
            seed=seed,
        )
        results.append(result)
    
    return results


def run_baseline_comparison(
    model_names: List[str] = ['genalm-110m'],
    output_dir: Optional[str] = None,
    num_sequences: int = 32,
    seq_length: int = 1024,
    num_runs: int = 3,
    run_scaling: bool = True,
    device: str = 'cuda',
    seed: int = 42,
    benchmark_type: str = 'throughput',
    original_precision: str = None,
) -> Dict[str, Any]:
    """
    Run comprehensive baseline comparison benchmarks.
    
    Benchmark types (following ESM-Efficient paper methodology):
    - 'throughput': Original BF16 vs Efficient BF16 (Fig 1 style)
        - Fair comparison where speedup comes from FlashAttention/packing
    - 'correctness': Original FP32 vs Efficient BF16 (Fig 2 style)
        - Verifies that lower precision maintains accuracy
    
    Args:
        model_names: List of model names or aliases to benchmark.
        output_dir: Directory to save results.
        num_sequences: Number of sequences for main benchmark.
        seq_length: Sequence length for main benchmark.
        num_runs: Number of benchmark runs.
        run_scaling: Whether to run sequence length scaling tests.
        device: Device to use.
        seed: Random seed.
        benchmark_type: 'throughput' or 'correctness' (default: 'throughput').
        original_precision: Override precision for original model (default: based on benchmark_type).
        
    Returns:
        Dictionary with all benchmark results.
    """
    if output_dir:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
    
    # Check device
    if device == 'cuda' and not torch.cuda.is_available():
        print("CUDA not available, falling back to CPU")
        device = 'cpu'
    
    # Determine precision based on benchmark type (ESM-Efficient paper alignment)
    if original_precision is not None:
        orig_precision = original_precision
    elif benchmark_type == 'correctness':
        # For correctness benchmarks: Original FP32 vs Efficient BF16
        orig_precision = 'fp32'
    else:
        # For speed/memory benchmarks: Original BF16 vs Efficient BF16 (fair comparison)
        orig_precision = 'bf16'
    
    precision_map = {
        'fp32': torch.float32,
        'bf16': torch.bfloat16,
        'fp16': torch.float16,
    }
    dtype = precision_map.get(orig_precision, torch.bfloat16)
    
    print(f"\n{'='*60}")
    print(f"Benchmark Type: {benchmark_type}")
    print(f"Original Model Precision: {orig_precision.upper()}")
    print(f"Efficient Model Precision: BF16")
    print(f"{'='*60}\n")
    
    results = {
        'device': device,
        'seed': seed,
        'benchmark_type': benchmark_type,
        'original_precision': orig_precision,
        'efficient_precision': 'bf16',
        'original_mode': f'original_{orig_precision}',
        'efficient_mode': 'efficient_bf16',
        'comparisons': {},
    }
    
    # Get system info
    if torch.cuda.is_available():
        results['system_info'] = {
            'cuda_version': torch.version.cuda,
            'gpu_name': torch.cuda.get_device_name(0),
            'gpu_memory_gb': torch.cuda.get_device_properties(0).total_memory / (1024**3),
            'pytorch_version': torch.__version__,
        }
    
    print("\n" + "=" * 70)
    print("BASELINE COMPARISON BENCHMARK")
    print("Original HuggingFace Model (FP32) vs Efficient Implementation (BF16)")
    print("=" * 70)
    
    for model_name in model_names:
        model_key = model_name if model_name not in MODEL_ALIASES else model_name
        results['comparisons'][model_key] = {}
        
        # Main comparison
        print(f"\n{'='*60}")
        print(f"Model: {model_name}")
        print(f"{'='*60}")
        
        main_result = run_single_comparison(
            model_name=model_name,
            num_sequences=num_sequences,
            seq_length=seq_length,
            num_runs=num_runs,
            device=device,
            dtype=dtype,
            seed=seed,
        )
        results['comparisons'][model_key]['main'] = asdict(main_result)
        
        # Sequence length scaling
        if run_scaling:
            print(f"\n--- Sequence Length Scaling ---")
            seq_len_results = run_sequence_length_scaling(
                model_name=model_name,
                seq_lengths=[128, 256, 512, 1024, 2048, 4096],
                num_sequences=16,
                num_runs=num_runs,
                device=device,
                dtype=dtype,
                seed=seed,
            )
            results['comparisons'][model_key]['sequence_length_scaling'] = [
                asdict(r) for r in seq_len_results
            ]
            
            # Batch size scaling
            print(f"\n--- Batch Size Scaling ---")
            batch_results = run_batch_size_scaling(
                model_name=model_name,
                batch_sizes=[1, 2, 4, 8, 16, 32],
                seq_length=1024,
                num_runs=num_runs,
                device=device,
                dtype=dtype,
                seed=seed,
            )
            results['comparisons'][model_key]['batch_size_scaling'] = [
                asdict(r) for r in batch_results
            ]
    
    # Generate summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    
    summary_data = []
    for model_key, model_results in results['comparisons'].items():
        if 'main' in model_results:
            main = model_results['main']
            summary_data.append({
                'Model': main['model_alias'],
                'Original (seq/s)': f"{main['original_throughput_seq_per_sec']:.1f}",
                'Efficient (seq/s)': f"{main['efficient_throughput_seq_per_sec']:.1f}",
                'Speedup': f"{main['speedup_factor']:.2f}x",
                'Orig Mem (GB)': f"{main['original_peak_memory_gb']:.2f}",
                'Eff Mem (GB)': f"{main['efficient_peak_memory_gb']:.2f}",
                'Mem Reduction': f"{main['memory_reduction_factor']:.2f}x",
            })
    
    if summary_data:
        df_summary = pd.DataFrame(summary_data)
        print(df_summary.to_string(index=False))
        results['summary'] = summary_data
    
    # Save results
    if output_dir:
        # JSON
        json_path = output_path / 'baseline_comparison.json'
        with open(json_path, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        print(f"\nResults saved to {json_path}")
        
        # CSV for main comparisons
        if summary_data:
            csv_path = output_path / 'baseline_comparison_summary.csv'
            df_summary.to_csv(csv_path, index=False)
            print(f"Summary CSV saved to {csv_path}")
    
    print("\n" + "=" * 70)
    print("Baseline comparison completed!")
    print("=" * 70)
    
    return results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Compare original HuggingFace model vs EfficientGENALM"
    )
    parser.add_argument(
        "--models", nargs='+', default=['genalm-110m'],
        help="Model names or aliases to benchmark (genalm-110m, genalm-336m, nt-500m, nt-2.5b, or full HuggingFace names)"
    )
    parser.add_argument(
        "--output-dir", default="results/inference",
        help="Output directory for results"
    )
    parser.add_argument(
        "--num-sequences", type=int, default=32,
        help="Number of sequences for main benchmark"
    )
    parser.add_argument(
        "--seq-length", type=int, default=200,
        help="Sequence length for main benchmark"
    )
    parser.add_argument(
        "--num-runs", type=int, default=10,
        help="Number of benchmark runs"
    )
    parser.add_argument(
        "--no-scaling", action="store_true",
        help="Skip sequence length and batch size scaling tests"
    )
    parser.add_argument(
        "--device", default="cuda", choices=["cuda", "cpu"],
        help="Device to use"
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed"
    )
    parser.add_argument(
        "--benchmark-type", default="throughput",
        choices=["throughput", "correctness", "speed_memory"],  # speed_memory kept for backward compat
        help="Benchmark type: 'throughput' (BF16 vs BF16) or 'correctness' (FP32 vs BF16)"
    )
    parser.add_argument(
        "--original-precision", default=None,
        choices=["fp32", "bf16", "fp16"],
        help="Override precision for original model (default: based on benchmark-type)"
    )
    
    args = parser.parse_args()
    
    run_baseline_comparison(
        model_names=args.models,
        output_dir=args.output_dir,
        num_sequences=args.num_sequences,
        seq_length=args.seq_length,
        num_runs=args.num_runs,
        run_scaling=not args.no_scaling,
        device=args.device,
        seed=args.seed,
        benchmark_type=args.benchmark_type,
        original_precision=args.original_precision,
    )
