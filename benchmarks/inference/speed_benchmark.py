"""
Speed benchmarks for Efficient GENA-LM.

This module measures inference speed across different configurations:
- FlashAttention vs standard attention
- Partition-Attention (unpadded) vs padded batching
- Different sequence lengths and batch sizes
- Quantized vs full precision models

Both baseline/original and efficient implementations use BF16 (16-bit) precision
to ensure fair comparison. This isolates algorithmic improvements (FlashAttention,
sequence packing) from precision effects, following ESM-Efficient methodology.

Metrics:
- Throughput (sequences/second)
- Latency per sequence (ms)
- Speedup factor
"""

import time
import json
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, asdict

import torch
import numpy as np
import pandas as pd
from tqdm import tqdm

# Import from main package
# Note: Install package with `pip install -e .` from repo root
from efficient_glm import tokenize, tokenize_unpad, is_nt_model
from .baseline_comparison import load_original_model
from ..utils.common import (
    get_model_class_and_tokenizers,
    generate_random_sequences,
    clear_memory,
    is_oom_error as _is_oom_error,
)


@dataclass
class SpeedBenchmarkResult:
    """Results from a speed benchmark run."""
    config_name: str
    num_sequences: int
    seq_length: int
    batch_size: int
    num_runs: int
    total_time_seconds: float
    throughput_seq_per_sec: float
    latency_ms_per_seq: float
    std_latency_ms: float
    quantization: Optional[str] = None
    use_padding: bool = True
    device: str = "cuda"
    dtype: str = "bfloat16"
    oom_error: bool = False


def warmup_model(
    model,
    sequences: List[str],
    use_padding: bool = True,
    num_warmup: int = 3,
    tokenize_fn=None,
    tokenize_unpad_fn=None,
) -> None:
    """Warmup model before benchmarking."""
    device = next(model.parameters()).device
    
    # Use default tokenizers if not specified
    if tokenize_fn is None:
        tokenize_fn = tokenize
    if tokenize_unpad_fn is None:
        tokenize_unpad_fn = tokenize_unpad
    
    with torch.no_grad():
        for _ in range(num_warmup):
            if use_padding:
                tokens, attention_mask = tokenize_fn(sequences[:min(4, len(sequences))])
                tokens = tokens.to(device)
                attention_mask = attention_mask.to(device)
                _ = model.forward_representation(tokens, attention_mask=attention_mask)
            else:
                tokens, cu_seqlens, max_seqlen = tokenize_unpad_fn(sequences[:min(4, len(sequences))])
                tokens = tokens.to(device)
                cu_seqlens = cu_seqlens.to(device)
                _ = model.forward_representation(tokens, pad_args=(cu_seqlens, max_seqlen))
    
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _get_original_max_length(tokenizer, seq_length: int, model_name: str) -> int:
    """Get max token length for original model tokenization.
    
    Returns max_length in TOKENS (not base pairs). The tokenizer will
    truncate sequences that exceed this token limit.
    
    Args:
        tokenizer: The tokenizer (may have .tokenizer attribute for NT models).
        seq_length: DNA sequence length in base pairs (unused, kept for API compat).
        model_name: Model name (unused, kept for API compat).
        
    Returns:
        Max token length (512 for all models to match position embedding limits).
    """
    # Use 512 tokens as the standard max length for all models
    # This matches the position embedding limit of GENA-LM BERT models
    # and is well within NT model limits (1000-2048 tokens)
    return 512


def _tokenize_original(tokenizer, sequences: List[str], max_length: int):
    """Tokenize sequences for original HF/VanillaNT models."""
    if hasattr(tokenizer, 'tokenizer'):
        encoded = tokenizer.tokenizer(
            sequences,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors='pt'
        )
    else:
        encoded = tokenizer(
            sequences,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors='pt'
        )
    return encoded['input_ids'], encoded['attention_mask']


def benchmark_original_speed(
    model,
    tokenizer,
    sequences: List[str],
    num_runs: int,
    device: str,
    model_name: str,
    max_length: int,
) -> SpeedBenchmarkResult:
    """Benchmark original model speed for a given sequence batch."""
    input_ids, attention_mask = _tokenize_original(tokenizer, sequences, max_length=max_length)
    input_ids = input_ids.to(device)
    attention_mask = attention_mask.to(device)

    use_nt = is_nt_model(model_name)
    use_forward_representation = hasattr(model, 'forward_representation') and use_nt

    # Warmup
    with torch.no_grad():
        for _ in range(3):
            if use_forward_representation:
                _ = model.forward_representation(input_ids, attention_mask=attention_mask)
            else:
                _ = model(input_ids=input_ids, attention_mask=attention_mask)
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    # Benchmark
    latencies = []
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
        latencies.append(time.perf_counter() - start)
        # Clear memory between runs to prevent OOM on large models
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    num_sequences = len(sequences)
    total_time = sum(latencies)
    mean_latency = np.mean(latencies)
    std_latency = np.std(latencies)
    throughput = (num_sequences * num_runs) / total_time
    latency_per_seq = (mean_latency / num_sequences) * 1000
    std_latency_per_seq = (std_latency / num_sequences) * 1000

    return SpeedBenchmarkResult(
        config_name="original_hf",
        num_sequences=num_sequences,
        seq_length=len(sequences[0]) if sequences else 0,
        batch_size=num_sequences,
        num_runs=num_runs,
        total_time_seconds=total_time,
        throughput_seq_per_sec=throughput,
        latency_ms_per_seq=latency_per_seq,
        std_latency_ms=std_latency_per_seq,
        quantization=None,
        use_padding=True,
        device=device,
        dtype=str(next(model.parameters()).dtype),
    )


def benchmark_single_config(
    model,
    sequences: List[str],
    use_padding: bool = True,
    num_runs: int = 3,
    config_name: str = "default",
    quantization: Optional[str] = None,
    tokenize_fn=None,
    tokenize_unpad_fn=None,
) -> SpeedBenchmarkResult:
    """
    Benchmark a single configuration.
    
    Args:
        model: The model to benchmark (EfficientGENALM or EfficientNT).
        sequences: List of DNA sequences.
        use_padding: Whether to use padded tokenization.
        num_runs: Number of benchmark runs.
        config_name: Name for this configuration.
        quantization: Quantization mode used.
        tokenize_fn: Tokenize function for padded input.
        tokenize_unpad_fn: Tokenize function for unpadded input.
        
    Returns:
        SpeedBenchmarkResult with timing statistics.
    """
    device = next(model.parameters()).device
    num_sequences = len(sequences)
    seq_length = len(sequences[0]) if sequences else 0
    
    # Use default tokenizers if not specified
    if tokenize_fn is None:
        tokenize_fn = tokenize
    if tokenize_unpad_fn is None:
        tokenize_unpad_fn = tokenize_unpad
    
    # Prepare data
    if use_padding:
        tokens, attention_mask = tokenize_fn(sequences)
        tokens = tokens.to(device)
        attention_mask = attention_mask.to(device)
    else:
        tokens, cu_seqlens, max_seqlen = tokenize_unpad_fn(sequences)
        tokens = tokens.to(device)
        cu_seqlens = cu_seqlens.to(device)
    
    # Warmup
    warmup_model(model, sequences, use_padding, tokenize_fn=tokenize_fn, tokenize_unpad_fn=tokenize_unpad_fn)
    
    # Benchmark
    latencies = []
    
    with torch.no_grad():
        for _ in range(num_runs):
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            
            start = time.perf_counter()
            
            if use_padding:
                _ = model.forward_representation(tokens, attention_mask=attention_mask)
            else:
                _ = model.forward_representation(tokens, pad_args=(cu_seqlens, max_seqlen))
            
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            
            end = time.perf_counter()
            latencies.append(end - start)
            
            # Clear memory between runs to prevent OOM on large models
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    
    # Compute statistics
    total_time = sum(latencies)
    mean_latency = np.mean(latencies)
    std_latency = np.std(latencies)
    throughput = (num_sequences * num_runs) / total_time
    latency_per_seq = (mean_latency / num_sequences) * 1000  # ms
    std_latency_per_seq = (std_latency / num_sequences) * 1000  # ms
    
    return SpeedBenchmarkResult(
        config_name=config_name,
        num_sequences=num_sequences,
        seq_length=seq_length,
        batch_size=num_sequences,
        num_runs=num_runs,
        total_time_seconds=total_time,
        throughput_seq_per_sec=throughput,
        latency_ms_per_seq=latency_per_seq,
        std_latency_ms=std_latency_per_seq,
        quantization=quantization,
        use_padding=use_padding,
        device=str(device),
        dtype=str(next(model.parameters()).dtype),
    )


def benchmark_padded_vs_unpadded(
    model,
    num_sequences: int = 100,
    seq_length: int = 1024,
    num_runs: int = 3,
    seed: int = 42,
    tokenize_fn=None,
    tokenize_unpad_fn=None,
) -> Tuple[SpeedBenchmarkResult, SpeedBenchmarkResult]:
    """
    Compare padded vs unpadded (Partition-Attention) inference.
    
    Args:
        model: The model (EfficientGENALM or EfficientNT).
        num_sequences: Number of sequences to benchmark.
        seq_length: Length of each sequence.
        num_runs: Number of benchmark runs.
        seed: Random seed for reproducibility.
        tokenize_fn: Tokenize function for padded input.
        tokenize_unpad_fn: Tokenize function for unpadded input.
        
    Returns:
        Tuple of (padded_result, unpadded_result).
    """
    sequences = generate_random_sequences(num_sequences, seq_length, seed)
    
    # Benchmark padded
    padded_result = benchmark_single_config(
        model, sequences,
        use_padding=True,
        num_runs=num_runs,
        config_name="padded",
        tokenize_fn=tokenize_fn,
        tokenize_unpad_fn=tokenize_unpad_fn,
    )
    
    # Benchmark unpadded (Partition-Attention)
    unpadded_result = benchmark_single_config(
        model, sequences,
        use_padding=False,
        num_runs=num_runs,
        config_name="partition_attention",
        tokenize_fn=tokenize_fn,
        tokenize_unpad_fn=tokenize_unpad_fn,
    )
    
    return padded_result, unpadded_result


def benchmark_sequence_lengths(
    model,
    seq_lengths: List[int] = [256, 512, 1024, 2048, 2500, 2800, 3200, 3500, 4096],
    num_sequences: int = 50,
    num_runs: int = 3,
    use_padding: bool = False,
    seed: int = 42,
    tokenize_fn=None,
    tokenize_unpad_fn=None,
) -> List[SpeedBenchmarkResult]:
    """
    Benchmark different sequence lengths.
    
    Args:
        model: The model (EfficientGENALM or EfficientNT).
        seq_lengths: List of sequence lengths to test.
        num_sequences: Number of sequences per test.
        num_runs: Number of benchmark runs.
        use_padding: Whether to use padded tokenization.
        seed: Random seed.
        tokenize_fn: Tokenize function for padded input.
        tokenize_unpad_fn: Tokenize function for unpadded input.
        
    Returns:
        List of SpeedBenchmarkResult for each sequence length.
    """
    results = []
    
    for seq_len in tqdm(seq_lengths, desc="Benchmarking sequence lengths"):
        try:
            sequences = generate_random_sequences(num_sequences, seq_len, seed)
            
            result = benchmark_single_config(
                model, sequences,
                use_padding=use_padding,
                num_runs=num_runs,
                config_name=f"seq_len_{seq_len}",
                tokenize_fn=tokenize_fn,
                tokenize_unpad_fn=tokenize_unpad_fn,
            )
            results.append(result)
        except Exception as exc:
            if _is_oom_error(exc):
                print(f"   OOM at seq_len={seq_len}. Skipping.")
                clear_memory()
                results.append(SpeedBenchmarkResult(
                    config_name=f"seq_len_{seq_len}",
                    num_sequences=num_sequences,
                    seq_length=seq_len,
                    batch_size=num_sequences,
                    num_runs=num_runs,
                    total_time_seconds=0.0,
                    throughput_seq_per_sec=0.0,
                    latency_ms_per_seq=0.0,
                    std_latency_ms=0.0,
                    use_padding=use_padding,
                    oom_error=True,
                ))
                continue
            raise
    
    return results


def benchmark_batch_sizes(
    model,
    batch_sizes: List[int] = [1, 2, 4, 8, 16, 32],
    seq_length: int = 1024,
    num_runs: int = 3,
    use_padding: bool = False,
    seed: int = 42,
    tokenize_fn=None,
    tokenize_unpad_fn=None,
) -> List[SpeedBenchmarkResult]:
    """
    Benchmark different batch sizes.
    
    Args:
        model: The model (EfficientGENALM or EfficientNT).
        batch_sizes: List of batch sizes to test.
        seq_length: Length of sequences.
        num_runs: Number of benchmark runs.
        use_padding: Whether to use padded tokenization.
        seed: Random seed.
        tokenize_fn: Tokenize function for padded input.
        tokenize_unpad_fn: Tokenize function for unpadded input.
        
    Returns:
        List of SpeedBenchmarkResult for each batch size.
    """
    results = []
    
    for batch_size in tqdm(batch_sizes, desc="Benchmarking batch sizes"):
        try:
            sequences = generate_random_sequences(batch_size, seq_length, seed)
            
            result = benchmark_single_config(
                model, sequences,
                use_padding=use_padding,
                num_runs=num_runs,
                config_name=f"batch_{batch_size}",
                tokenize_fn=tokenize_fn,
                tokenize_unpad_fn=tokenize_unpad_fn,
            )
            results.append(result)
        except Exception as exc:
            if _is_oom_error(exc):
                print(f"   OOM at batch_size={batch_size}. Skipping.")
                clear_memory()
                results.append(SpeedBenchmarkResult(
                    config_name=f"batch_{batch_size}",
                    num_sequences=batch_size,
                    seq_length=seq_length,
                    batch_size=batch_size,
                    num_runs=num_runs,
                    total_time_seconds=0.0,
                    throughput_seq_per_sec=0.0,
                    latency_ms_per_seq=0.0,
                    std_latency_ms=0.0,
                    use_padding=use_padding,
                    oom_error=True,
                ))
                continue
            raise
    
    return results


def benchmark_original_sequence_lengths(
    model_name: str,
    seq_lengths: List[int] = [256, 512, 1024, 2048, 2500, 2800, 3200, 3500, 4096],
    num_sequences: int = 50,
    num_runs: int = 3,
    device: str = 'cuda',
    seed: int = 42,
) -> List[SpeedBenchmarkResult]:
    """Benchmark original model (BF16) across sequence lengths.
    
    Uses BF16 precision to ensure fair comparison with efficient implementation.
    This isolates algorithmic improvements (FlashAttention, packing) from precision effects.
    """
    results = []
    # Use BF16 for fair comparison with efficient implementation (ESM-Efficient methodology)
    model, tokenizer = load_original_model(model_name, device=device, dtype=torch.bfloat16)
    model.eval()

    for seq_len in tqdm(seq_lengths, desc="Benchmarking original seq lengths"):
        try:
            sequences = generate_random_sequences(num_sequences, seq_len, seed)
            max_length = _get_original_max_length(tokenizer, seq_len, model_name)
            result = benchmark_original_speed(
                model, tokenizer, sequences,
                num_runs=num_runs,
                device=device,
                model_name=model_name,
                max_length=max_length,
            )
            result.config_name = f"seq_len_{seq_len}"
            results.append(result)
        except Exception as exc:
            if _is_oom_error(exc):
                print(f"   OOM at original seq_len={seq_len}. Skipping.")
                clear_memory()
                results.append(SpeedBenchmarkResult(
                    config_name=f"seq_len_{seq_len}",
                    num_sequences=num_sequences,
                    seq_length=seq_len,
                    batch_size=num_sequences,
                    num_runs=num_runs,
                    total_time_seconds=0.0,
                    throughput_seq_per_sec=0.0,
                    latency_ms_per_seq=0.0,
                    std_latency_ms=0.0,
                    use_padding=True,
                    oom_error=True,
                ))
                continue
            raise

    del model
    clear_memory()
    return results


def benchmark_original_batch_sizes(
    model_name: str,
    batch_sizes: List[int] = [1, 2, 4, 8, 16, 32],
    seq_length: int = 1024,
    num_runs: int = 3,
    device: str = 'cuda',
    seed: int = 42,
) -> List[SpeedBenchmarkResult]:
    """Benchmark original model (BF16) across batch sizes.
    
    Uses BF16 precision to ensure fair comparison with efficient implementation.
    This isolates algorithmic improvements (FlashAttention, packing) from precision effects.
    """
    results = []
    # Use BF16 for fair comparison with efficient implementation (ESM-Efficient methodology)
    model, tokenizer = load_original_model(model_name, device=device, dtype=torch.bfloat16)
    model.eval()

    for batch_size in tqdm(batch_sizes, desc="Benchmarking original batch sizes"):
        try:
            sequences = generate_random_sequences(batch_size, seq_length, seed)
            max_length = _get_original_max_length(tokenizer, seq_length, model_name)
            result = benchmark_original_speed(
                model, tokenizer, sequences,
                num_runs=num_runs,
                device=device,
                model_name=model_name,
                max_length=max_length,
            )
            result.config_name = f"batch_{batch_size}"
            results.append(result)
        except Exception as exc:
            if _is_oom_error(exc):
                print(f"   OOM at original batch_size={batch_size}. Skipping.")
                clear_memory()
                results.append(SpeedBenchmarkResult(
                    config_name=f"batch_{batch_size}",
                    num_sequences=batch_size,
                    seq_length=seq_length,
                    batch_size=batch_size,
                    num_runs=num_runs,
                    total_time_seconds=0.0,
                    throughput_seq_per_sec=0.0,
                    latency_ms_per_seq=0.0,
                    std_latency_ms=0.0,
                    use_padding=True,
                    oom_error=True,
                ))
                continue
            raise

    del model
    clear_memory()
    return results


def benchmark_quantization_speed(
    model_name: str = 'AIRI-Institute/gena-lm-bert-base-t2t-multi',
    quantization_modes: List[Optional[str]] = [None, '4bit', '8bit'],
    num_sequences: int = 50,
    seq_length: int = 1024,
    num_runs: int = 3,
    device: str = 'cuda',
    seed: int = 42,
) -> List[SpeedBenchmarkResult]:
    """
    Benchmark speed across different quantization modes.
    
    Supports both GENA-LM (EfficientGENALM) and NT (EfficientNT) models.
    
    Args:
        model_name: HuggingFace model name.
        quantization_modes: List of quantization modes to test.
        num_sequences: Number of sequences.
        seq_length: Length of sequences.
        num_runs: Number of benchmark runs.
        device: Device to use.
        seed: Random seed.
        
    Returns:
        List of SpeedBenchmarkResult for each quantization mode.
    """
    if not torch.cuda.is_available():
        print("CUDA not available, skipping quantization speed benchmark")
        return []
    
    # Get appropriate model class and tokenizers
    model_class, tokenize_fn, tokenize_unpad_fn, model_type_name = get_model_class_and_tokenizers(model_name)
    
    results = []
    sequences = generate_random_sequences(num_sequences, seq_length, seed)
    
    for quant_mode in tqdm(quantization_modes, desc="Benchmarking quantization modes"):
        try:
            # Load model with specified quantization
            model = model_class.from_pretrained(
                model_name,
                quantization=quant_mode,
                device=device,
                dtype=torch.bfloat16,
            )
            model.eval()
            
            result = benchmark_single_config(
                model, sequences,
                use_padding=False,
                num_runs=num_runs,
                config_name=f"quant_{quant_mode or 'none'}",
                quantization=quant_mode,
                tokenize_fn=tokenize_fn,
                tokenize_unpad_fn=tokenize_unpad_fn,
            )
            results.append(result)
            
            # Clean up
            del model
            torch.cuda.empty_cache()
            
        except Exception as exc:
            if _is_oom_error(exc):
                print(f"Failed to benchmark quantization mode {quant_mode}: OOM")
                clear_memory()
                results.append(SpeedBenchmarkResult(
                    config_name=f"quant_{quant_mode or 'none'}",
                    num_sequences=num_sequences,
                    seq_length=seq_length,
                    batch_size=num_sequences,
                    num_runs=num_runs,
                    total_time_seconds=0.0,
                    throughput_seq_per_sec=0.0,
                    latency_ms_per_seq=0.0,
                    std_latency_ms=0.0,
                    quantization=quant_mode,
                    use_padding=False,
                    oom_error=True,
                ))
                continue
            print(f"Failed to benchmark quantization mode {quant_mode}: {exc}")
    
    return results


def benchmark_original_model_speed(
    model_name: str,
    sequences: List[str],
    num_runs: int = 3,
    device: str = 'cuda',
    dtype: torch.dtype = torch.bfloat16,
) -> SpeedBenchmarkResult:
    """
    Benchmark the original HuggingFace model speed.
    
    Args:
        model_name: HuggingFace model name.
        sequences: List of DNA sequences.
        num_runs: Number of benchmark runs.
        device: Device to use.
        dtype: Data type for model.
        
    Returns:
        SpeedBenchmarkResult with timing statistics.
    """
    from transformers import AutoModel, AutoTokenizer
    
    # Load model
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    # CRITICAL FIX: For NT models (ESM-style), HuggingFace uses SDPA by default which
    # enables FlashAttention automatically. To fairly compare against our FlashAttention
    # implementation, we need to disable SDPA and use "eager" (standard O(n²)) attention.
    model = None
    try:
        model = AutoModel.from_pretrained(
            model_name,
            trust_remote_code=True,
            torch_dtype=dtype,
            use_safetensors=True,
            attn_implementation="eager",  # Disable SDPA/FlashAttention for fair baseline
        ).to(device)
    except (TypeError, ValueError):
        pass  # Model doesn't support attn_implementation parameter
    
    if model is None:
        try:
            model = AutoModel.from_pretrained(
                model_name,
                trust_remote_code=True,
                torch_dtype=dtype,
                use_safetensors=True,
            ).to(device)
        except Exception:
            model = AutoModel.from_pretrained(
                model_name,
                trust_remote_code=True,
                torch_dtype=dtype,
            ).to(device)
    model.eval()
    
    # Tokenize
    encoded = tokenizer(
        sequences,
        padding=True,
        truncation=True,
        max_length=512,
        return_tensors='pt'
    )
    input_ids = encoded['input_ids'].to(device)
    attention_mask = encoded['attention_mask'].to(device)
    
    # Warmup
    with torch.no_grad():
        for _ in range(3):
            _ = model(input_ids=input_ids, attention_mask=attention_mask)
    
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    
    # Benchmark
    latencies = []
    with torch.no_grad():
        for _ in range(num_runs):
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            
            start = time.perf_counter()
            _ = model(input_ids=input_ids, attention_mask=attention_mask)
            
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            
            end = time.perf_counter()
            latencies.append(end - start)
    
    # Compute statistics
    num_sequences = len(sequences)
    seq_length = len(sequences[0]) if sequences else 0
    total_time = sum(latencies)
    mean_latency = np.mean(latencies)
    std_latency = np.std(latencies)
    throughput = (num_sequences * num_runs) / total_time
    latency_per_seq = (mean_latency / num_sequences) * 1000  # ms
    std_latency_per_seq = (std_latency / num_sequences) * 1000  # ms
    
    # Clean up
    del model, tokenizer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    return SpeedBenchmarkResult(
        config_name="original_hf",
        num_sequences=num_sequences,
        seq_length=seq_length,
        batch_size=num_sequences,
        num_runs=num_runs,
        total_time_seconds=total_time,
        throughput_seq_per_sec=throughput,
        latency_ms_per_seq=latency_per_seq,
        std_latency_ms=std_latency_per_seq,
        quantization=None,
        use_padding=True,
        device=device,
        dtype=str(dtype),
    )


def benchmark_efficient_vs_original(
    model_name: str,
    num_sequences: int = 32,
    seq_length: int = 1024,
    num_runs: int = 3,
    device: str = 'cuda',
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Compare Efficient model vs original HuggingFace model speed.
    
    Supports both GENA-LM (EfficientGENALM) and NT (EfficientNT) models.
    
    Args:
        model_name: HuggingFace model name.
        num_sequences: Number of sequences.
        seq_length: Sequence length.
        num_runs: Number of benchmark runs.
        device: Device to use.
        seed: Random seed.
        
    Returns:
        Dictionary with comparison results.
    """
    dtype = torch.bfloat16 if device == 'cuda' else torch.float32
    sequences = generate_random_sequences(num_sequences, seq_length, seed)
    
    # Get appropriate model class and tokenizers
    model_class, tokenize_fn, tokenize_unpad_fn, model_type_name = get_model_class_and_tokenizers(model_name)
    
    print("\n   Benchmarking original HuggingFace model...")
    try:
        original_result = benchmark_original_model_speed(
            model_name, sequences, num_runs, device, dtype
        )
        original_throughput = original_result.throughput_seq_per_sec
    except Exception as e:
        print(f"   Warning: Failed to benchmark original model: {e}")
        original_result = None
        original_throughput = 0.0
    
    print(f"   Benchmarking {model_type_name}...")
    model = model_class.from_pretrained(
        model_name,
        device=device,
        dtype=dtype,
    )
    model.eval()
    
    efficient_result = benchmark_single_config(
        model, sequences,
        use_padding=False,  # Use Partition-Attention
        num_runs=num_runs,
        config_name="efficient_partition_attn",
        tokenize_fn=tokenize_fn,
        tokenize_unpad_fn=tokenize_unpad_fn,
    )
    
    # Clean up
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    # Calculate speedup
    speedup = (
        efficient_result.throughput_seq_per_sec / original_throughput
        if original_throughput > 0 else 0.0
    )
    
    return {
        'original': asdict(original_result) if original_result else None,
        'efficient': asdict(efficient_result),
        'speedup': speedup,
        'latency_reduction_percent': (
            (original_result.latency_ms_per_seq - efficient_result.latency_ms_per_seq)
            / original_result.latency_ms_per_seq * 100
            if original_result and original_result.latency_ms_per_seq > 0 else 0.0
        ),
    }


def run_speed_benchmark(
    model_name: str = 'AIRI-Institute/gena-lm-bert-base-t2t-multi',
    output_dir: Optional[str] = None,
    device: str = 'cuda',
    seed: int = 42,
    num_runs: int = 3,
    include_baseline: bool = True,
    include_quantization: bool = True,
) -> Dict[str, Any]:
    """
    Run all speed benchmarks.
    
    Args:
        model_name: HuggingFace model name.
        output_dir: Directory to save results.
        device: Device to use.
        seed: Random seed.
        num_runs: Number of benchmark runs.
        include_baseline: Include comparison with original HuggingFace model.
        include_quantization: Include quantization speed benchmark.
        
    Returns:
        Dictionary with all benchmark results.
    """
    if output_dir:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
    
    results = {
        'model_name': model_name,
        'device': device,
        'seed': seed,
        'benchmarks': {}
    }
    
    # Check device availability
    if device == 'cuda' and not torch.cuda.is_available():
        print("CUDA not available, falling back to CPU")
        device = 'cpu'
    
    print(f"Running speed benchmarks on {device}")
    print("=" * 60)
    
    # Get appropriate model class and tokenizers
    model_class, tokenize_fn, tokenize_unpad_fn, model_type_name = get_model_class_and_tokenizers(model_name)
    
    # 0. Baseline comparison (Efficient vs Original)
    if include_baseline:
        print(f"\n0. Comparing {model_type_name} vs Original HuggingFace model...")
        try:
            baseline_comparison = benchmark_efficient_vs_original(
                model_name=model_name,
                num_sequences=32,
                seq_length=1024,
                num_runs=num_runs,
                device=device,
                seed=seed,
            )
        except Exception as exc:
            if _is_oom_error(exc):
                print("   OOM during baseline comparison. Skipping.")
                clear_memory()
                baseline_comparison = {
                    'original': None,
                    'efficient': None,
                    'speedup': 0.0,
                    'latency_reduction_percent': 0.0,
                    'oom_error': True,
                    'error': str(exc),
                }
            else:
                raise
        results['benchmarks']['baseline_comparison'] = baseline_comparison
        if baseline_comparison.get('original'):
            print(f"   Original throughput: {baseline_comparison['original']['throughput_seq_per_sec']:.1f} seq/s")
        if baseline_comparison.get('efficient'):
            print(f"   Efficient throughput: {baseline_comparison['efficient']['throughput_seq_per_sec']:.1f} seq/s")
            print(f"   Speedup: {baseline_comparison['speedup']:.2f}x")
    
    # Load base model for remaining benchmarks
    print(f"\nLoading {model_type_name} model...")
    model = model_class.from_pretrained(
        model_name,
        device=device,
        dtype=torch.bfloat16,
    )
    model.eval()
    
    # 1. Padded vs Unpadded comparison
    print("\n1. Benchmarking padded vs unpadded (Partition-Attention)...")
    try:
        padded, unpadded = benchmark_padded_vs_unpadded(
            model, num_sequences=100, seq_length=1024, num_runs=num_runs, seed=seed,
            tokenize_fn=tokenize_fn, tokenize_unpad_fn=tokenize_unpad_fn
        )
    except Exception as exc:
        if _is_oom_error(exc):
            print("   OOM during padded vs unpadded benchmark. Skipping.")
            clear_memory()
            padded = SpeedBenchmarkResult(
                config_name="padded",
                num_sequences=100,
                seq_length=1024,
                batch_size=100,
                num_runs=num_runs,
                total_time_seconds=0.0,
                throughput_seq_per_sec=0.0,
                latency_ms_per_seq=0.0,
                std_latency_ms=0.0,
                use_padding=True,
                oom_error=True,
            )
            unpadded = SpeedBenchmarkResult(
                config_name="partition_attention",
                num_sequences=100,
                seq_length=1024,
                batch_size=100,
                num_runs=num_runs,
                total_time_seconds=0.0,
                throughput_seq_per_sec=0.0,
                latency_ms_per_seq=0.0,
                std_latency_ms=0.0,
                use_padding=False,
                oom_error=True,
            )
        else:
            raise
    results['benchmarks']['padded_vs_unpadded'] = {
        'padded': asdict(padded),
        'unpadded': asdict(unpadded),
        'speedup': (
            unpadded.throughput_seq_per_sec / padded.throughput_seq_per_sec
            if padded.throughput_seq_per_sec > 0 else 0.0
        ),
    }
    print(f"   Padded throughput: {padded.throughput_seq_per_sec:.1f} seq/s")
    print(f"   Unpadded throughput: {unpadded.throughput_seq_per_sec:.1f} seq/s")
    print(f"   Speedup: {results['benchmarks']['padded_vs_unpadded']['speedup']:.2f}x")
    
    # 2. Sequence length benchmark
    print("\n2. Benchmarking different sequence lengths...")
    seq_len_results = benchmark_sequence_lengths(
        model, seq_lengths=[256, 512, 1024, 2048, 2500, 2800, 3200, 3500, 4096],
        num_sequences=50, num_runs=num_runs, seed=seed,
        tokenize_fn=tokenize_fn, tokenize_unpad_fn=tokenize_unpad_fn
    )
    orig_seq_len_results = benchmark_original_sequence_lengths(
        model_name=model_name,
        seq_lengths=[256, 512, 1024, 2048, 2500, 2800, 3200, 3500, 4096],
        num_sequences=50,
        num_runs=num_runs,
        device=device,
        seed=seed,
    )
    results['benchmarks']['sequence_lengths'] = {
        'efficient': [asdict(r) for r in seq_len_results],
        'original': [asdict(r) for r in orig_seq_len_results],
    }
    for r in seq_len_results:
        print(f"   Efficient seq length {r.seq_length}: {r.throughput_seq_per_sec:.1f} seq/s")
    for r in orig_seq_len_results:
        print(f"   Original seq length {r.seq_length}: {r.throughput_seq_per_sec:.1f} seq/s")
    
    # 3. Batch size benchmark
    print("\n3. Benchmarking different batch sizes...")
    batch_results = benchmark_batch_sizes(
        model, batch_sizes=[1, 2, 4, 8, 16, 32],
        seq_length=1024, num_runs=num_runs, seed=seed,
        tokenize_fn=tokenize_fn, tokenize_unpad_fn=tokenize_unpad_fn
    )
    orig_batch_results = benchmark_original_batch_sizes(
        model_name=model_name,
        batch_sizes=[1, 2, 4, 8, 16, 32],
        seq_length=1024,
        num_runs=num_runs,
        device=device,
        seed=seed,
    )
    results['benchmarks']['batch_sizes'] = {
        'efficient': [asdict(r) for r in batch_results],
        'original': [asdict(r) for r in orig_batch_results],
    }
    for r in batch_results:
        print(f"   Efficient batch size {r.batch_size}: {r.throughput_seq_per_sec:.1f} seq/s")
    for r in orig_batch_results:
        print(f"   Original batch size {r.batch_size}: {r.throughput_seq_per_sec:.1f} seq/s")
    
    # Clean up base model
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    # 4. Quantization speed benchmark (CUDA only)
    if include_quantization and device == 'cuda':
        print("\n4. Benchmarking quantization modes...")
        quant_results = benchmark_quantization_speed(
            model_name=model_name,
            quantization_modes=[None, '4bit', '8bit'],
            num_sequences=50, seq_length=1024,
            num_runs=num_runs, device=device, seed=seed
        )
        results['benchmarks']['quantization'] = [asdict(r) for r in quant_results]
        for r in quant_results:
            print(f"   {r.quantization or 'none'}: {r.throughput_seq_per_sec:.1f} seq/s")
    
    # Save results
    if output_dir:
        # Save JSON
        json_path = output_path / 'speed.json'
        with open(json_path, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to {json_path}")
        
        # Save CSV for easy analysis
        all_results = []
        for key, benchmark in results['benchmarks'].items():
            if isinstance(benchmark, list):
                all_results.extend(benchmark)
            elif isinstance(benchmark, dict) and 'padded' in benchmark:
                all_results.append(benchmark['padded'])
                all_results.append(benchmark['unpadded'])
            elif isinstance(benchmark, dict) and 'efficient' in benchmark and 'original' in benchmark:
                # Scaling results (efficient + original lists)
                if isinstance(benchmark['efficient'], list):
                    all_results.extend(benchmark['efficient'])
                if isinstance(benchmark['original'], list):
                    all_results.extend(benchmark['original'])
            elif isinstance(benchmark, dict) and 'efficient' in benchmark:
                # Baseline comparison results
                if benchmark.get('original'):
                    all_results.append(benchmark['original'])
                if benchmark.get('efficient'):
                    all_results.append(benchmark['efficient'])
        
        if all_results:
            df = pd.DataFrame(all_results)
            csv_path = output_path / 'speed_benchmark_results.csv'
            df.to_csv(csv_path, index=False)
            print(f"CSV saved to {csv_path}")
    
    print("\n" + "=" * 60)
    print("Speed benchmark completed!")
    
    return results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Run speed benchmarks for GENA-LM")
    parser.add_argument("--model", default="AIRI-Institute/gena-lm-bert-base-t2t-multi",
                        help="Model name or path")
    parser.add_argument("--output-dir", default="results/inference",
                        help="Output directory for results")
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"],
                        help="Device to use")
    parser.add_argument("--num-runs", type=int, default=10,
                        help="Number of benchmark runs")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    parser.add_argument("--no-baseline", action="store_true",
                        help="Skip baseline comparison with original HuggingFace model")
    
    args = parser.parse_args()
    
    run_speed_benchmark(
        model_name=args.model,
        output_dir=args.output_dir,
        device=args.device,
        num_runs=args.num_runs,
        seed=args.seed,
        include_baseline=not args.no_baseline,
    )
