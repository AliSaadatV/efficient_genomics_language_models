"""
Memory benchmarks for Efficient GENA-LM.

This module measures memory usage across different configurations:
- Memory vs sequence length
- Memory vs batch size
- Partition-Attention vs padded batching
- Quantization impact on memory

The baseline/original models use FP32 (32-bit) precision, while efficient
implementations use BF16 (16-bit) with additional optimizations.

Metrics:
- Peak GPU memory (GB)
- Memory per sequence (MB)
- Memory reduction factor
"""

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
from efficient_glm.quantization import estimate_memory_usage
from .baseline_comparison import load_original_model
from ..utils.common import (
    get_model_class_and_tokenizers,
    generate_random_sequences,
    clear_memory,
    get_memory_gb as get_model_memory_gb,
    get_peak_memory_gb,
    is_oom_error as _is_oom_error,
    is_nt_model,
)


@dataclass
class MemoryBenchmarkResult:
    """Results from a memory benchmark run."""
    config_name: str
    num_sequences: int
    seq_length: int
    batch_size: int
    peak_memory_gb: float
    model_memory_gb: float
    activation_memory_gb: float
    memory_per_seq_mb: float
    quantization: Optional[str] = None
    use_padding: bool = True
    device: str = "cuda"
    dtype: str = "bfloat16"
    oom_error: bool = False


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


def benchmark_original_peak_memory(
    model,
    tokenizer,
    sequences: List[str],
    model_name: str,
    config_name: str,
    device: str,
    max_length: int,
) -> MemoryBenchmarkResult:
    """Benchmark peak memory for original model with padded tokenization."""
    if not torch.cuda.is_available():
        return MemoryBenchmarkResult(
            config_name=config_name,
            num_sequences=len(sequences),
            seq_length=len(sequences[0]) if sequences else 0,
            batch_size=len(sequences),
            peak_memory_gb=0.0,
            model_memory_gb=0.0,
            activation_memory_gb=0.0,
            memory_per_seq_mb=0.0,
            quantization=None,
            use_padding=True,
            device=device,
            dtype="bfloat16",
        )

    input_ids, attention_mask = _tokenize_original(tokenizer, sequences, max_length=max_length)
    input_ids = input_ids.to(device)
    attention_mask = attention_mask.to(device)

    use_nt = is_nt_model(model_name)
    use_forward_representation = hasattr(model, 'forward_representation') and use_nt

    clear_memory()
    torch.cuda.synchronize()
    model_memory = get_model_memory_gb()
    torch.cuda.reset_peak_memory_stats()

    with torch.no_grad():
        if use_forward_representation:
            _ = model.forward_representation(input_ids, attention_mask=attention_mask)
        else:
            _ = model(input_ids=input_ids, attention_mask=attention_mask)

    torch.cuda.synchronize()
    peak_memory = get_peak_memory_gb()
    activation_memory = max(0.0, peak_memory - model_memory)
    num_sequences = len(sequences)
    memory_per_seq = (peak_memory * 1024) / num_sequences if num_sequences > 0 else 0

    return MemoryBenchmarkResult(
        config_name=config_name,
        num_sequences=num_sequences,
        seq_length=len(sequences[0]) if sequences else 0,
        batch_size=num_sequences,
        peak_memory_gb=peak_memory,
        model_memory_gb=model_memory,
        activation_memory_gb=activation_memory,
        memory_per_seq_mb=memory_per_seq,
        quantization=None,
        use_padding=True,
        device=device,
        dtype=str(next(model.parameters()).dtype),
    )


def measure_peak_memory(
    model,
    sequences: List[str],
    use_padding: bool = True,
    tokenize_fn=None,
    tokenize_unpad_fn=None,
) -> Tuple[float, float, float]:
    """
    Measure peak memory during inference.
    
    Args:
        model: The model (EfficientGENALM or EfficientNT).
        sequences: List of DNA sequences.
        use_padding: Whether to use padded tokenization.
        tokenize_fn: Tokenize function for padded input.
        tokenize_unpad_fn: Tokenize function for unpadded input.
        
    Returns:
        Tuple of (peak_memory_gb, model_memory_gb, activation_memory_gb).
    """
    if not torch.cuda.is_available():
        return 0.0, 0.0, 0.0
    
    # Use default tokenizers if not specified
    if tokenize_fn is None:
        tokenize_fn = tokenize
    if tokenize_unpad_fn is None:
        tokenize_unpad_fn = tokenize_unpad
    
    device = next(model.parameters()).device
    
    # Clear memory and record baseline (model memory)
    clear_memory()
    
    # Prepare tokens
    if use_padding:
        tokens, attention_mask = tokenize_fn(sequences)
        tokens = tokens.to(device)
        attention_mask = attention_mask.to(device)
    else:
        tokens, cu_seqlens, max_seqlen = tokenize_unpad_fn(sequences)
        tokens = tokens.to(device)
        cu_seqlens = cu_seqlens.to(device)
    
    # Record memory after tokenization (includes model)
    torch.cuda.synchronize()
    model_memory = get_model_memory_gb()
    
    # Reset peak memory tracking
    torch.cuda.reset_peak_memory_stats()
    
    # Run inference
    with torch.no_grad():
        if use_padding:
            _ = model.forward_representation(tokens, attention_mask=attention_mask)
        else:
            _ = model.forward_representation(tokens, pad_args=(cu_seqlens, max_seqlen))
    
    torch.cuda.synchronize()
    peak_memory = get_peak_memory_gb()
    activation_memory = peak_memory - model_memory
    
    return peak_memory, model_memory, max(0, activation_memory)


def benchmark_memory_single_config(
    model,
    sequences: List[str],
    use_padding: bool = True,
    config_name: str = "default",
    quantization: Optional[str] = None,
    tokenize_fn=None,
    tokenize_unpad_fn=None,
) -> MemoryBenchmarkResult:
    """
    Benchmark memory for a single configuration.
    
    Args:
        model: The model (EfficientGENALM or EfficientNT).
        sequences: List of DNA sequences.
        use_padding: Whether to use padded tokenization.
        config_name: Name for this configuration.
        quantization: Quantization mode used.
        tokenize_fn: Tokenize function for padded input.
        tokenize_unpad_fn: Tokenize function for unpadded input.
        
    Returns:
        MemoryBenchmarkResult with memory statistics.
    """
    num_sequences = len(sequences)
    seq_length = len(sequences[0]) if sequences else 0
    
    peak_mem, model_mem, activation_mem = measure_peak_memory(
        model, sequences, use_padding,
        tokenize_fn=tokenize_fn, tokenize_unpad_fn=tokenize_unpad_fn
    )
    
    memory_per_seq = (peak_mem * 1024) / num_sequences if num_sequences > 0 else 0
    
    return MemoryBenchmarkResult(
        config_name=config_name,
        num_sequences=num_sequences,
        seq_length=seq_length,
        batch_size=num_sequences,
        peak_memory_gb=peak_mem,
        model_memory_gb=model_mem,
        activation_memory_gb=activation_mem,
        memory_per_seq_mb=memory_per_seq,
        quantization=quantization,
        use_padding=use_padding,
        device=str(next(model.parameters()).device),
        dtype=str(next(model.parameters()).dtype),
    )


def benchmark_memory_vs_sequence_length(
    model,
    seq_lengths: List[int] = [256, 512, 1024, 2048, 2500, 2800, 3200, 3500, 4096],
    num_sequences: int = 50,
    use_padding: bool = False,
    seed: int = 42,
    tokenize_fn=None,
    tokenize_unpad_fn=None,
) -> List[MemoryBenchmarkResult]:
    """
    Benchmark memory usage vs sequence length.
    
    Args:
        model: The model (EfficientGENALM or EfficientNT).
        seq_lengths: List of sequence lengths to test.
        num_sequences: Number of sequences per test.
        use_padding: Whether to use padded tokenization.
        seed: Random seed.
        tokenize_fn: Tokenize function for padded input.
        tokenize_unpad_fn: Tokenize function for unpadded input.
        
    Returns:
        List of MemoryBenchmarkResult for each sequence length.
    """
    results = []
    
    for seq_len in tqdm(seq_lengths, desc="Benchmarking memory vs seq length"):
        try:
            sequences = generate_random_sequences(num_sequences, seq_len, seed)
            
            result = benchmark_memory_single_config(
                model, sequences,
                use_padding=use_padding,
                config_name=f"seq_len_{seq_len}",
                tokenize_fn=tokenize_fn,
                tokenize_unpad_fn=tokenize_unpad_fn,
            )
            results.append(result)
            
            # Clear memory between tests
            clear_memory()
        except Exception as exc:
            if _is_oom_error(exc):
                print(f"   OOM at seq_len={seq_len}. Skipping.")
                clear_memory()
                results.append(MemoryBenchmarkResult(
                    config_name=f"seq_len_{seq_len}",
                    num_sequences=num_sequences,
                    seq_length=seq_len,
                    batch_size=num_sequences,
                    peak_memory_gb=0.0,
                    model_memory_gb=0.0,
                    activation_memory_gb=0.0,
                    memory_per_seq_mb=0.0,
                    use_padding=use_padding,
                    oom_error=True,
                ))
                continue
            raise
    
    return results


def benchmark_memory_vs_batch_size(
    model,
    batch_sizes: List[int] = [1, 2, 4, 8, 16, 32],
    seq_length: int = 1024,
    use_padding: bool = False,
    seed: int = 42,
    tokenize_fn=None,
    tokenize_unpad_fn=None,
) -> List[MemoryBenchmarkResult]:
    """
    Benchmark memory usage vs batch size.
    
    Args:
        model: The model (EfficientGENALM or EfficientNT).
        batch_sizes: List of batch sizes to test.
        seq_length: Length of sequences.
        use_padding: Whether to use padded tokenization.
        seed: Random seed.
        tokenize_fn: Tokenize function for padded input.
        tokenize_unpad_fn: Tokenize function for unpadded input.
        
    Returns:
        List of MemoryBenchmarkResult for each batch size.
    """
    results = []
    
    for batch_size in tqdm(batch_sizes, desc="Benchmarking memory vs batch size"):
        try:
            sequences = generate_random_sequences(batch_size, seq_length, seed)
            
            result = benchmark_memory_single_config(
                model, sequences,
                use_padding=use_padding,
                config_name=f"batch_{batch_size}",
                tokenize_fn=tokenize_fn,
                tokenize_unpad_fn=tokenize_unpad_fn,
            )
            results.append(result)
            
            # Clear memory between tests
            clear_memory()
        except Exception as exc:
            if _is_oom_error(exc):
                print(f"   OOM at batch_size={batch_size}. Skipping.")
                clear_memory()
                results.append(MemoryBenchmarkResult(
                    config_name=f"batch_{batch_size}",
                    num_sequences=batch_size,
                    seq_length=seq_length,
                    batch_size=batch_size,
                    peak_memory_gb=0.0,
                    model_memory_gb=0.0,
                    activation_memory_gb=0.0,
                    memory_per_seq_mb=0.0,
                    use_padding=use_padding,
                    oom_error=True,
                ))
                continue
            raise
    
    return results


def benchmark_original_memory_vs_sequence_length(
    model_name: str,
    seq_lengths: List[int] = [256, 512, 1024, 2048, 2500, 2800, 3200, 3500, 4096],
    num_sequences: int = 50,
    device: str = 'cuda',
    seed: int = 42,
) -> List[MemoryBenchmarkResult]:
    """Benchmark original model (FP32) memory vs sequence length."""
    results = []
    # Original baseline uses FP32 (32-bit) precision
    model, tokenizer = load_original_model(model_name, device=device, dtype=torch.float32)
    model.eval()

    for seq_len in tqdm(seq_lengths, desc="Benchmarking original memory vs seq length"):
        try:
            sequences = generate_random_sequences(num_sequences, seq_len, seed)
            max_length = _get_original_max_length(tokenizer, seq_len, model_name)
            result = benchmark_original_peak_memory(
                model=model,
                tokenizer=tokenizer,
                sequences=sequences,
                model_name=model_name,
                config_name=f"seq_len_{seq_len}",
                device=device,
                max_length=max_length,
            )
            results.append(result)
            clear_memory()
        except Exception as exc:
            if _is_oom_error(exc):
                print(f"   OOM at original seq_len={seq_len}. Skipping.")
                clear_memory()
                results.append(MemoryBenchmarkResult(
                    config_name=f"seq_len_{seq_len}",
                    num_sequences=num_sequences,
                    seq_length=seq_len,
                    batch_size=num_sequences,
                    peak_memory_gb=0.0,
                    model_memory_gb=0.0,
                    activation_memory_gb=0.0,
                    memory_per_seq_mb=0.0,
                    use_padding=True,
                    oom_error=True,
                ))
                continue
            raise

    del model
    clear_memory()
    return results


def benchmark_original_memory_vs_batch_size(
    model_name: str,
    batch_sizes: List[int] = [1, 2, 4, 8, 16, 32],
    seq_length: int = 1024,
    device: str = 'cuda',
    seed: int = 42,
) -> List[MemoryBenchmarkResult]:
    """Benchmark original model (FP32) memory vs batch size."""
    results = []
    # Original baseline uses FP32 (32-bit) precision
    model, tokenizer = load_original_model(model_name, device=device, dtype=torch.float32)
    model.eval()

    for batch_size in tqdm(batch_sizes, desc="Benchmarking original memory vs batch size"):
        try:
            sequences = generate_random_sequences(batch_size, seq_length, seed)
            max_length = _get_original_max_length(tokenizer, seq_length, model_name)
            result = benchmark_original_peak_memory(
                model=model,
                tokenizer=tokenizer,
                sequences=sequences,
                model_name=model_name,
                config_name=f"batch_{batch_size}",
                device=device,
                max_length=max_length,
            )
            results.append(result)
            clear_memory()
        except Exception as exc:
            if _is_oom_error(exc):
                print(f"   OOM at original batch_size={batch_size}. Skipping.")
                clear_memory()
                results.append(MemoryBenchmarkResult(
                    config_name=f"batch_{batch_size}",
                    num_sequences=batch_size,
                    seq_length=seq_length,
                    batch_size=batch_size,
                    peak_memory_gb=0.0,
                    model_memory_gb=0.0,
                    activation_memory_gb=0.0,
                    memory_per_seq_mb=0.0,
                    use_padding=True,
                    oom_error=True,
                ))
                continue
            raise

    del model
    clear_memory()
    return results


def benchmark_padded_vs_unpadded_memory(
    model,
    num_sequences: int = 16,
    seq_length: int = 1024,
    seed: int = 42,
    tokenize_fn=None,
    tokenize_unpad_fn=None,
) -> Tuple[MemoryBenchmarkResult, MemoryBenchmarkResult]:
    """
    Compare memory usage: padded vs unpadded.
    
    Args:
        model: The model (EfficientGENALM or EfficientNT).
        num_sequences: Number of sequences.
        seq_length: Length of sequences.
        seed: Random seed.
        tokenize_fn: Tokenize function for padded input.
        tokenize_unpad_fn: Tokenize function for unpadded input.
        
    Returns:
        Tuple of (padded_result, unpadded_result).
    """
    sequences = generate_random_sequences(num_sequences, seq_length, seed)
    
    # Padded
    clear_memory()
    padded_result = benchmark_memory_single_config(
        model, sequences,
        use_padding=True,
        config_name="padded",
        tokenize_fn=tokenize_fn,
        tokenize_unpad_fn=tokenize_unpad_fn,
    )
    
    # Unpadded (Partition-Attention)
    clear_memory()
    unpadded_result = benchmark_memory_single_config(
        model, sequences,
        use_padding=False,
        config_name="partition_attention",
        tokenize_fn=tokenize_fn,
        tokenize_unpad_fn=tokenize_unpad_fn,
    )
    
    return padded_result, unpadded_result


def benchmark_quantization_memory(
    model_name: str = 'AIRI-Institute/gena-lm-bert-base-t2t-multi',
    quantization_modes: List[Optional[str]] = [None, '4bit', '8bit'],
    num_sequences: int = 16,
    seq_length: int = 1024,
    device: str = 'cuda',
    seed: int = 42,
) -> List[MemoryBenchmarkResult]:
    """
    Benchmark memory across different quantization modes.
    
    Supports both GENA-LM (EfficientGENALM) and NT (EfficientNT) models.
    
    Args:
        model_name: HuggingFace model name.
        quantization_modes: List of quantization modes to test.
        num_sequences: Number of sequences.
        seq_length: Length of sequences.
        device: Device to use.
        seed: Random seed.
        
    Returns:
        List of MemoryBenchmarkResult for each quantization mode.
    """
    if not torch.cuda.is_available():
        print("CUDA not available, skipping quantization memory benchmark")
        return []
    
    # Get appropriate model class and tokenizers
    model_class, tokenize_fn, tokenize_unpad_fn, model_type_name = get_model_class_and_tokenizers(model_name)
    
    results = []
    sequences = generate_random_sequences(num_sequences, seq_length, seed)
    
    for quant_mode in tqdm(quantization_modes, desc="Benchmarking quantization memory"):
        try:
            # Clear memory before loading
            clear_memory()
            
            # Load model with specified quantization
            model = model_class.from_pretrained(
                model_name,
                quantization=quant_mode,
                device=device,
                dtype=torch.bfloat16,
            )
            model.eval()
            
            result = benchmark_memory_single_config(
                model, sequences,
                use_padding=False,
                config_name=f"quant_{quant_mode or 'none'}",
                quantization=quant_mode,
                tokenize_fn=tokenize_fn,
                tokenize_unpad_fn=tokenize_unpad_fn,
            )
            results.append(result)
            
            # Clean up
            del model
            clear_memory()
            
        except Exception as exc:
            if _is_oom_error(exc):
                print(f"Failed to benchmark quantization mode {quant_mode}: OOM")
                clear_memory()
                results.append(MemoryBenchmarkResult(
                    config_name=f"quant_{quant_mode or 'none'}",
                    num_sequences=num_sequences,
                    seq_length=seq_length,
                    batch_size=num_sequences,
                    peak_memory_gb=0.0,
                    model_memory_gb=0.0,
                    activation_memory_gb=0.0,
                    memory_per_seq_mb=0.0,
                    quantization=quant_mode,
                    use_padding=False,
                    oom_error=True,
                ))
                continue
            print(f"Failed to benchmark quantization mode {quant_mode}: {exc}")
    
    return results


def benchmark_original_model_memory(
    model_name: str,
    sequences: List[str],
    device: str = 'cuda',
    dtype: torch.dtype = torch.bfloat16,
) -> MemoryBenchmarkResult:
    """Benchmark the original HuggingFace model memory usage."""
    from transformers import AutoModel, AutoTokenizer
    
    clear_memory()
    
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    
    # CRITICAL FIX: For NT models (ESM-style), HuggingFace uses SDPA by default which
    # enables FlashAttention automatically. To fairly compare against our FlashAttention
    # implementation, we need to disable SDPA and use "eager" (standard O(n²)) attention.
    model = None
    try:
        model = AutoModel.from_pretrained(
            model_name, trust_remote_code=True, torch_dtype=dtype, use_safetensors=True,
            attn_implementation="eager",  # Disable SDPA/FlashAttention for fair baseline
        ).to(device)
    except (TypeError, ValueError):
        pass  # Model doesn't support attn_implementation parameter
    
    if model is None:
        try:
            model = AutoModel.from_pretrained(
                model_name, trust_remote_code=True, torch_dtype=dtype, use_safetensors=True,
            ).to(device)
        except Exception:
            model = AutoModel.from_pretrained(
                model_name, trust_remote_code=True, torch_dtype=dtype,
            ).to(device)
    model.eval()
    
    torch.cuda.synchronize()
    model_memory = get_model_memory_gb()
    torch.cuda.reset_peak_memory_stats()
    
    encoded = tokenizer(sequences, padding=True, truncation=True, max_length=512, return_tensors='pt')
    input_ids = encoded['input_ids'].to(device)
    attention_mask = encoded['attention_mask'].to(device)
    
    with torch.no_grad():
        _ = model(input_ids=input_ids, attention_mask=attention_mask)
    
    torch.cuda.synchronize()
    peak_memory = get_peak_memory_gb()
    activation_memory = max(0, peak_memory - model_memory)
    
    num_sequences = len(sequences)
    seq_length = len(sequences[0]) if sequences else 0
    memory_per_seq = (peak_memory * 1024) / num_sequences if num_sequences > 0 else 0
    
    del model, tokenizer
    clear_memory()
    
    return MemoryBenchmarkResult(
        config_name="original_hf", num_sequences=num_sequences, seq_length=seq_length,
        batch_size=num_sequences, peak_memory_gb=peak_memory, model_memory_gb=model_memory,
        activation_memory_gb=activation_memory, memory_per_seq_mb=memory_per_seq,
        use_padding=True, device=device, dtype=str(dtype),
    )


def benchmark_efficient_vs_original_memory(
    model_name: str, num_sequences: int = 16, seq_length: int = 1024,
    device: str = 'cuda', seed: int = 42,
) -> Dict[str, Any]:
    """Compare Efficient model vs original HuggingFace model memory usage.
    
    Supports both GENA-LM (EfficientGENALM) and NT (EfficientNT) models.
    """
    dtype = torch.bfloat16 if device == 'cuda' else torch.float32
    sequences = generate_random_sequences(num_sequences, seq_length, seed)
    
    # Get appropriate model class and tokenizers
    model_class, tokenize_fn, tokenize_unpad_fn, model_type_name = get_model_class_and_tokenizers(model_name)
    
    print("\n   Benchmarking original HuggingFace model memory...")
    try:
        original_result = benchmark_original_model_memory(model_name, sequences, device, dtype)
        original_peak = original_result.peak_memory_gb
    except Exception as e:
        print(f"   Warning: Failed to benchmark original model: {e}")
        original_result = None
        original_peak = float('inf')
    
    print(f"   Benchmarking {model_type_name} memory...")
    clear_memory()
    model = model_class.from_pretrained(model_name, device=device, dtype=dtype)
    model.eval()
    
    efficient_result = benchmark_memory_single_config(
        model, sequences, use_padding=False, config_name="efficient_partition_attn",
        tokenize_fn=tokenize_fn, tokenize_unpad_fn=tokenize_unpad_fn
    )
    
    del model
    clear_memory()
    
    memory_reduction = original_peak / efficient_result.peak_memory_gb if efficient_result.peak_memory_gb > 0 else 0.0
    
    return {
        'original': asdict(original_result) if original_result else None,
        'efficient': asdict(efficient_result),
        'memory_reduction_factor': memory_reduction,
        'memory_saved_gb': original_peak - efficient_result.peak_memory_gb if original_result else 0.0,
    }


def run_memory_benchmark(
    model_name: str = 'AIRI-Institute/gena-lm-bert-base-t2t-multi',
    output_dir: Optional[str] = None,
    device: str = 'cuda',
    seed: int = 42,
    include_baseline: bool = True,
    include_quantization: bool = True,
) -> Dict[str, Any]:
    """
    Run all memory benchmarks.
    
    Args:
        model_name: HuggingFace model name.
        output_dir: Directory to save results.
        device: Device to use.
        seed: Random seed.
        include_baseline: Include comparison with original HuggingFace model.
        include_quantization: Include quantization memory benchmark.
        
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
        print("CUDA not available, memory benchmarks require GPU")
        return results
    
    print(f"Running memory benchmarks on {device}")
    print("=" * 60)
    
    # Get appropriate model class and tokenizers
    model_class, tokenize_fn, tokenize_unpad_fn, model_type_name = get_model_class_and_tokenizers(model_name)
    
    # 0. Baseline comparison (Efficient vs Original)
    if include_baseline:
        print(f"\n0. Comparing {model_type_name} vs Original HuggingFace memory...")
        try:
            baseline_comparison = benchmark_efficient_vs_original_memory(
                model_name=model_name,
                num_sequences=16,
                seq_length=1024,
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
                    'memory_reduction_factor': 0.0,
                    'oom_error': True,
                    'error': str(exc),
                }
            else:
                raise
        results['benchmarks']['baseline_comparison'] = baseline_comparison
        if baseline_comparison.get('original'):
            print(f"   Original peak memory: {baseline_comparison['original']['peak_memory_gb']:.3f} GB")
        if baseline_comparison.get('efficient'):
            print(f"   Efficient peak memory: {baseline_comparison['efficient']['peak_memory_gb']:.3f} GB")
            print(f"   Memory reduction: {baseline_comparison['memory_reduction_factor']:.2f}x")
    
    # Load base model for remaining benchmarks
    print(f"\nLoading {model_type_name} model...")
    clear_memory()
    model = model_class.from_pretrained(
        model_name,
        device=device,
        dtype=torch.bfloat16,
    )
    model.eval()
    
    # Get theoretical memory estimates
    theoretical = estimate_memory_usage(model, quantization=None)
    results['theoretical_estimates'] = theoretical
    print(f"Theoretical model memory: {theoretical['weight_memory_gb']:.2f} GB")
    
    # 1. Padded vs Unpadded comparison
    print("\n1. Benchmarking padded vs unpadded memory...")
    try:
        padded, unpadded = benchmark_padded_vs_unpadded_memory(
            model, num_sequences=16, seq_length=1024, seed=seed,
            tokenize_fn=tokenize_fn, tokenize_unpad_fn=tokenize_unpad_fn
        )
    except Exception as exc:
        if _is_oom_error(exc):
            print("   OOM during padded vs unpadded benchmark. Skipping.")
            clear_memory()
            padded = MemoryBenchmarkResult(
                config_name="padded",
                num_sequences=16,
                seq_length=1024,
                batch_size=16,
                peak_memory_gb=0.0,
                model_memory_gb=0.0,
                activation_memory_gb=0.0,
                memory_per_seq_mb=0.0,
                use_padding=True,
                oom_error=True,
            )
            unpadded = MemoryBenchmarkResult(
                config_name="partition_attention",
                num_sequences=16,
                seq_length=1024,
                batch_size=16,
                peak_memory_gb=0.0,
                model_memory_gb=0.0,
                activation_memory_gb=0.0,
                memory_per_seq_mb=0.0,
                use_padding=False,
                oom_error=True,
            )
        else:
            raise
    results['benchmarks']['padded_vs_unpadded'] = {
        'padded': asdict(padded),
        'unpadded': asdict(unpadded),
        'memory_reduction': padded.peak_memory_gb / unpadded.peak_memory_gb if unpadded.peak_memory_gb > 0 else 0,
    }
    print(f"   Padded peak memory: {padded.peak_memory_gb:.3f} GB")
    print(f"   Unpadded peak memory: {unpadded.peak_memory_gb:.3f} GB")
    print(f"   Memory reduction: {results['benchmarks']['padded_vs_unpadded']['memory_reduction']:.2f}x")
    
    # 2. Memory vs sequence length
    print("\n2. Benchmarking memory vs sequence length...")
    seq_len_results = benchmark_memory_vs_sequence_length(
        model, seq_lengths=[256, 512, 1024, 2048, 2500, 2800, 3200, 3500, 4096],
        num_sequences=50, seed=seed,
        tokenize_fn=tokenize_fn, tokenize_unpad_fn=tokenize_unpad_fn
    )
    orig_seq_len_results = benchmark_original_memory_vs_sequence_length(
        model_name=model_name,
        seq_lengths=[256, 512, 1024, 2048, 2500, 2800, 3200, 3500, 4096],
        num_sequences=50,
        device=device,
        seed=seed,
    )
    results['benchmarks']['sequence_lengths'] = {
        'efficient': [asdict(r) for r in seq_len_results],
        'original': [asdict(r) for r in orig_seq_len_results],
    }
    for r in seq_len_results:
        print(f"   Efficient seq length {r.seq_length}: {r.peak_memory_gb:.3f} GB")
    for r in orig_seq_len_results:
        print(f"   Original seq length {r.seq_length}: {r.peak_memory_gb:.3f} GB")
    
    # 3. Memory vs batch size
    print("\n3. Benchmarking memory vs batch size...")
    batch_results = benchmark_memory_vs_batch_size(
        model, batch_sizes=[1, 2, 4, 8, 16, 32],
        seq_length=1024, seed=seed,
        tokenize_fn=tokenize_fn, tokenize_unpad_fn=tokenize_unpad_fn
    )
    orig_batch_results = benchmark_original_memory_vs_batch_size(
        model_name=model_name,
        batch_sizes=[1, 2, 4, 8, 16, 32],
        seq_length=1024,
        device=device,
        seed=seed,
    )
    results['benchmarks']['batch_sizes'] = {
        'efficient': [asdict(r) for r in batch_results],
        'original': [asdict(r) for r in orig_batch_results],
    }
    for r in batch_results:
        print(f"   Efficient batch size {r.batch_size}: {r.peak_memory_gb:.3f} GB")
    for r in orig_batch_results:
        print(f"   Original batch size {r.batch_size}: {r.peak_memory_gb:.3f} GB")
    
    # Clean up base model
    del model
    clear_memory()
    
    # 4. Quantization memory benchmark
    if include_quantization:
        print("\n4. Benchmarking quantization memory...")
        quant_results = benchmark_quantization_memory(
            model_name=model_name,
            quantization_modes=[None, '4bit', '8bit'],
            num_sequences=16, seq_length=1024,
            device=device, seed=seed
        )
        results['benchmarks']['quantization'] = [asdict(r) for r in quant_results]
        for r in quant_results:
            print(f"   {r.quantization or 'none'}: {r.peak_memory_gb:.3f} GB (model: {r.model_memory_gb:.3f} GB)")
        
        # Calculate memory reduction factors
        if len(quant_results) >= 2:
            base_mem = quant_results[0].peak_memory_gb
            results['benchmarks']['quantization_reduction'] = {
                '4bit': base_mem / quant_results[1].peak_memory_gb if len(quant_results) > 1 and quant_results[1].peak_memory_gb > 0 else 0,
                '8bit': base_mem / quant_results[2].peak_memory_gb if len(quant_results) > 2 and quant_results[2].peak_memory_gb > 0 else 0,
            }
    
    # Save results
    if output_dir:
        # Save JSON
        json_path = output_path / 'memory.json'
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
            csv_path = output_path / 'memory_benchmark_results.csv'
            df.to_csv(csv_path, index=False)
            print(f"CSV saved to {csv_path}")
    
    print("\n" + "=" * 60)
    print("Memory benchmark completed!")
    
    return results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Run memory benchmarks for GENA-LM")
    parser.add_argument("--model", default="AIRI-Institute/gena-lm-bert-base-t2t-multi",
                        help="Model name or path")
    parser.add_argument("--output-dir", default="results/inference",
                        help="Output directory for results")
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"],
                        help="Device to use")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    parser.add_argument("--no-baseline", action="store_true",
                        help="Skip baseline comparison with original HuggingFace model")
    
    args = parser.parse_args()
    
    run_memory_benchmark(
        model_name=args.model,
        output_dir=args.output_dir,
        device=args.device,
        seed=args.seed,
        include_baseline=not args.no_baseline,
    )
