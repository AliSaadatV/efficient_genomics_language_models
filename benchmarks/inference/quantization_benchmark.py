"""
Quantization benchmarks for Efficient GENA-LM.

This module evaluates quantization impact on efficient model performance:
- 4-bit vs 8-bit vs BF16 (efficient full precision)
- Speed comparison within efficient implementations
- Memory comparison within efficient implementations
- Accuracy preservation (embedding similarity)

Note: This compares precision modes within the efficient implementation.
BF16 serves as the "full precision" efficient baseline. For comparison
against the original FP32 baseline, use baseline_comparison.py.

Metrics:
- Memory reduction factor (vs BF16 efficient)
- Speed change (%)
- Cosine similarity of embeddings vs BF16
- Relative error in log probabilities
"""

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, asdict

import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd
from tqdm import tqdm

# Import from main package
# Note: Install package with `pip install -e .` from repo root
from efficient_glm import tokenize_unpad
from efficient_glm.tokenization import is_nt_model
from ..utils.common import (
    get_model_class_and_tokenizers,
    generate_random_sequences,
    clear_memory,
)


@dataclass
class QuantizationBenchmarkResult:
    """Results from a quantization benchmark run."""
    quantization: Optional[str]
    # Memory metrics
    model_memory_gb: float
    peak_memory_gb: float
    memory_reduction_vs_fp: float
    # Speed metrics
    throughput_seq_per_sec: float
    latency_ms_per_seq: float
    speed_change_vs_fp_percent: float
    # Accuracy metrics (mean values)
    embedding_cosine_similarity: float
    log_prob_mse: float
    log_prob_correlation: float
    # Detailed accuracy statistics (per-token)
    embedding_similarity_std: float = 0.0
    embedding_similarity_min: float = 0.0
    embedding_similarity_max: float = 0.0
    embedding_similarity_median: float = 0.0
    num_tokens_evaluated: int = 0
    # Config
    num_sequences: int = 100
    seq_length: int = 1024
    device: str = "cuda"


def get_embeddings_and_logprobs(
    model,
    sequences: List[str],
    device: torch.device,
    tokenize_unpad_fn=None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Get embeddings and log probabilities from model.
    
    Args:
        model: The model (EfficientGENALM or EfficientNT).
        sequences: List of DNA sequences.
        device: Device for computation.
        tokenize_unpad_fn: Tokenize function for unpadded input.
        
    Returns:
        Tuple of (embeddings, log_probs).
    """
    if tokenize_unpad_fn is None:
        tokenize_unpad_fn = tokenize_unpad
    
    tokens, cu_seqlens, max_seqlen = tokenize_unpad_fn(sequences)
    tokens = tokens.to(device)
    cu_seqlens = cu_seqlens.to(device)
    
    with torch.no_grad():
        embeddings = model.forward_representation(
            tokens, pad_args=(cu_seqlens, max_seqlen)
        )
        log_probs = model.predict_log_prob(
            tokens, pad_args=(cu_seqlens, max_seqlen)
        )
    
    return embeddings, log_probs


@dataclass
class EmbeddingSimilarityStats:
    """Statistics for embedding similarity comparison."""
    mean: float
    std: float
    min: float
    max: float
    median: float
    num_tokens: int


def compute_cosine_similarity(
    embeddings1: torch.Tensor,
    embeddings2: torch.Tensor,
) -> float:
    """
    Compute average cosine similarity between two embedding tensors.
    
    Args:
        embeddings1: First embeddings tensor.
        embeddings2: Second embeddings tensor.
        
    Returns:
        Average cosine similarity.
    """
    # Flatten to 2D if needed
    if embeddings1.ndim > 2:
        embeddings1 = embeddings1.reshape(-1, embeddings1.shape[-1])
        embeddings2 = embeddings2.reshape(-1, embeddings2.shape[-1])
    
    # Compute cosine similarity for each pair
    cos_sim = F.cosine_similarity(
        embeddings1.float(),
        embeddings2.float(),
        dim=-1
    )
    
    return cos_sim.mean().item()


def compute_cosine_similarity_detailed(
    embeddings1: torch.Tensor,
    embeddings2: torch.Tensor,
) -> EmbeddingSimilarityStats:
    """
    Compute detailed cosine similarity statistics between two embedding tensors.
    
    This provides per-token statistics to better understand quantization impact:
    - Mean, std, min, max, median similarity
    - Helps identify if quantization affects certain tokens more than others
    
    Args:
        embeddings1: First embeddings tensor (from full precision model).
        embeddings2: Second embeddings tensor (from quantized model).
        
    Returns:
        EmbeddingSimilarityStats with detailed statistics.
    """
    # Flatten to 2D if needed
    if embeddings1.ndim > 2:
        embeddings1 = embeddings1.reshape(-1, embeddings1.shape[-1])
        embeddings2 = embeddings2.reshape(-1, embeddings2.shape[-1])
    
    # Compute cosine similarity for each token/position
    cos_sim = F.cosine_similarity(
        embeddings1.float(),
        embeddings2.float(),
        dim=-1
    )
    
    return EmbeddingSimilarityStats(
        mean=cos_sim.mean().item(),
        std=cos_sim.std().item(),
        min=cos_sim.min().item(),
        max=cos_sim.max().item(),
        median=cos_sim.median().item(),
        num_tokens=cos_sim.numel(),
    )


def compute_log_prob_metrics(
    log_probs1: torch.Tensor,
    log_probs2: torch.Tensor,
) -> Tuple[float, float]:
    """
    Compute MSE and correlation between log probability tensors.
    
    Args:
        log_probs1: First log probs tensor.
        log_probs2: Second log probs tensor.
        
    Returns:
        Tuple of (mse, correlation).
    """
    # Flatten tensors
    lp1 = log_probs1.flatten().float()
    lp2 = log_probs2.flatten().float()
    
    # Handle inf values
    valid_mask = torch.isfinite(lp1) & torch.isfinite(lp2)
    lp1 = lp1[valid_mask]
    lp2 = lp2[valid_mask]
    
    if len(lp1) == 0:
        return float('nan'), float('nan')
    
    # MSE
    mse = F.mse_loss(lp1, lp2).item()
    
    # Correlation
    lp1_centered = lp1 - lp1.mean()
    lp2_centered = lp2 - lp2.mean()
    
    numerator = (lp1_centered * lp2_centered).sum()
    denominator = torch.sqrt((lp1_centered ** 2).sum() * (lp2_centered ** 2).sum())
    
    correlation = (numerator / denominator).item() if denominator > 0 else 0.0
    
    return mse, correlation


def measure_inference_speed(
    model,
    sequences: List[str],
    num_runs: int = 3,
    tokenize_unpad_fn=None,
) -> Tuple[float, float]:
    """
    Measure inference speed.
    
    Args:
        model: The model (EfficientGENALM or EfficientNT).
        sequences: List of DNA sequences.
        num_runs: Number of benchmark runs.
        tokenize_unpad_fn: Tokenize function for unpadded input.
        
    Returns:
        Tuple of (throughput_seq_per_sec, latency_ms_per_seq).
    """
    if tokenize_unpad_fn is None:
        tokenize_unpad_fn = tokenize_unpad
    
    device = next(model.parameters()).device
    
    tokens, cu_seqlens, max_seqlen = tokenize_unpad_fn(sequences)
    tokens = tokens.to(device)
    cu_seqlens = cu_seqlens.to(device)
    
    # Warmup
    with torch.no_grad():
        for _ in range(3):
            _ = model.forward_representation(tokens, pad_args=(cu_seqlens, max_seqlen))
    
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    
    # Benchmark
    import time
    latencies = []
    
    with torch.no_grad():
        for _ in range(num_runs):
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            
            start = time.perf_counter()
            _ = model.forward_representation(tokens, pad_args=(cu_seqlens, max_seqlen))
            
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            
            latencies.append(time.perf_counter() - start)
    
    total_time = sum(latencies)
    num_sequences = len(sequences)
    throughput = (num_sequences * num_runs) / total_time
    latency_per_seq = (np.mean(latencies) / num_sequences) * 1000  # ms
    
    return throughput, latency_per_seq


def compare_quantization_accuracy(
    model_name: str = 'AIRI-Institute/gena-lm-bert-base-t2t-multi',
    sequences: Optional[List[str]] = None,
    num_sequences: int = 100,  # Increased from 20 for more diverse evaluation
    seq_length: int = 1024,
    device: str = 'cuda',
    seed: int = 42,
    quant_strategy: str = 'conservative',
) -> Dict[str, Dict[str, Any]]:
    """
    Compare quantization accuracy against full precision.
    
    Supports both GENA-LM (EfficientGENALM) and NT (EfficientNT) models.
    
    This benchmark uses a larger number of sequences (default 100) to provide
    more comprehensive statistics and better capture domain-specific patterns.
    
    Args:
        model_name: HuggingFace model name.
        sequences: Optional pre-generated sequences.
        num_sequences: Number of sequences if generating (default: 100 for robust stats).
        seq_length: Length of sequences if generating.
        device: Device to use.
        seed: Random seed.
        quant_strategy: For NT models: 'conservative' (keep SwiGLU in FP16) or 
                       'aggressive' (quantize all). Ignored for GENA-LM.
        
    Returns:
        Dictionary with accuracy metrics for each quantization mode, including:
        - embedding_cosine_similarity: Mean cosine similarity (token-level)
        - embedding_similarity_stats: Detailed stats (mean, std, min, max, median)
        - log_prob_mse: Mean squared error of log probabilities
        - log_prob_correlation: Pearson correlation of log probabilities
    """
    if not torch.cuda.is_available():
        print("CUDA not available, skipping quantization accuracy benchmark")
        return {}
    
    if sequences is None:
        sequences = generate_random_sequences(num_sequences, seq_length, seed)
    
    # Get appropriate model class and tokenizers
    model_class, tokenize_fn, tokenize_unpad_fn, model_type_name = get_model_class_and_tokenizers(model_name)
    
    # Check if this is an NT model (strategy only applies to NT)
    is_nt = is_nt_model(model_name)
    
    results = {}
    
    # Load full precision model and get reference outputs
    print(f"Loading full precision {model_type_name}...")
    print(f"Evaluating on {len(sequences)} sequences of length ~{seq_length} bp")
    clear_memory()
    fp_model = model_class.from_pretrained(
        model_name,
        quantization=None,
        device=device,
        dtype=torch.bfloat16,
    )
    fp_model.eval()
    
    fp_embeddings, fp_log_probs = get_embeddings_and_logprobs(
        fp_model, sequences, torch.device(device), tokenize_unpad_fn=tokenize_unpad_fn
    )
    
    # Store full precision as reference with perfect similarity stats
    results['none'] = {
        'embedding_cosine_similarity': 1.0,
        'embedding_similarity_stats': asdict(EmbeddingSimilarityStats(
            mean=1.0, std=0.0, min=1.0, max=1.0, median=1.0, 
            num_tokens=fp_embeddings.reshape(-1, fp_embeddings.shape[-1]).shape[0]
        )),
        'log_prob_mse': 0.0,
        'log_prob_correlation': 1.0,
        'num_sequences': len(sequences),
    }
    
    del fp_model
    clear_memory()
    
    # Test quantized models
    for quant_mode in ['4bit', '8bit']:
        strategy_label = f" ({quant_strategy})" if is_nt else ""
        print(f"Testing {quant_mode} quantization{strategy_label}...")
        try:
            clear_memory()
            
            # Build kwargs - add quant_strategy for NT models
            load_kwargs = {
                'quantization': quant_mode,
                'device': device,
                'dtype': torch.bfloat16,
            }
            if is_nt:
                load_kwargs['quant_strategy'] = quant_strategy
            
            quant_model = model_class.from_pretrained(model_name, **load_kwargs)
            quant_model.eval()
            
            quant_embeddings, quant_log_probs = get_embeddings_and_logprobs(
                quant_model, sequences, torch.device(device), tokenize_unpad_fn=tokenize_unpad_fn
            )
            
            # Compute detailed metrics with per-token statistics
            similarity_stats = compute_cosine_similarity_detailed(fp_embeddings, quant_embeddings)
            mse, corr = compute_log_prob_metrics(fp_log_probs, quant_log_probs)
            
            results[quant_mode] = {
                'embedding_cosine_similarity': similarity_stats.mean,
                'embedding_similarity_stats': asdict(similarity_stats),
                'log_prob_mse': mse,
                'log_prob_correlation': corr,
                'quant_strategy': quant_strategy if is_nt else 'n/a',
                'num_sequences': len(sequences),
            }
            
            print(f"  Cosine similarity: {similarity_stats.mean:.6f} ± {similarity_stats.std:.6f}")
            print(f"  Similarity range:  [{similarity_stats.min:.6f}, {similarity_stats.max:.6f}]")
            print(f"  Median similarity: {similarity_stats.median:.6f}")
            print(f"  Log prob MSE:      {mse:.6f}")
            print(f"  Log prob corr:     {corr:.6f}")
            
            del quant_model
            clear_memory()
            
        except Exception as e:
            print(f"Failed to test {quant_mode}: {e}")
            import traceback
            traceback.print_exc()
            results[quant_mode] = {
                'embedding_cosine_similarity': float('nan'),
                'embedding_similarity_stats': None,
                'log_prob_mse': float('nan'),
                'log_prob_correlation': float('nan'),
            }
    
    # Clean up reference tensors
    del fp_embeddings, fp_log_probs
    clear_memory()
    
    return results


def compare_quantization_speed(
    model_name: str = 'AIRI-Institute/gena-lm-bert-base-t2t-multi',
    quantization_modes: List[Optional[str]] = [None, '4bit', '8bit'],
    num_sequences: int = 50,
    seq_length: int = 1024,
    num_runs: int = 3,
    device: str = 'cuda',
    seed: int = 42,
    quant_strategy: str = 'conservative',
) -> Dict[str, Dict[str, float]]:
    """
    Compare inference speed across quantization modes.
    
    Supports both GENA-LM (EfficientGENALM) and NT (EfficientNT) models.
    
    Args:
        model_name: HuggingFace model name.
        quantization_modes: List of quantization modes to test.
        num_sequences: Number of sequences.
        seq_length: Length of sequences.
        num_runs: Number of benchmark runs.
        device: Device to use.
        seed: Random seed.
        quant_strategy: For NT models: 'conservative' or 'aggressive'.
        
    Returns:
        Dictionary with speed metrics for each quantization mode.
    """
    if not torch.cuda.is_available():
        print("CUDA not available, skipping quantization speed benchmark")
        return {}
    
    # Get appropriate model class and tokenizers
    model_class, tokenize_fn, tokenize_unpad_fn, model_type_name = get_model_class_and_tokenizers(model_name)
    is_nt = is_nt_model(model_name)
    
    sequences = generate_random_sequences(num_sequences, seq_length, seed)
    results = {}
    base_throughput = None
    
    for quant_mode in tqdm(quantization_modes, desc="Benchmarking quantization speed"):
        try:
            clear_memory()
            
            load_kwargs = {
                'quantization': quant_mode,
                'device': device,
                'dtype': torch.bfloat16,
            }
            if is_nt and quant_mode is not None:
                load_kwargs['quant_strategy'] = quant_strategy
            
            model = model_class.from_pretrained(model_name, **load_kwargs)
            model.eval()
            
            throughput, latency = measure_inference_speed(
                model, sequences, num_runs, tokenize_unpad_fn=tokenize_unpad_fn
            )
            
            if base_throughput is None:
                base_throughput = throughput
            
            speed_change = ((throughput / base_throughput) - 1) * 100
            
            results[quant_mode or 'none'] = {
                'throughput_seq_per_sec': throughput,
                'latency_ms_per_seq': latency,
                'speed_change_vs_fp_percent': speed_change,
            }
            
            del model
            clear_memory()
            
        except Exception as e:
            print(f"Failed to benchmark {quant_mode}: {e}")
    
    return results


def compare_quantization_memory(
    model_name: str = 'AIRI-Institute/gena-lm-bert-base-t2t-multi',
    quantization_modes: List[Optional[str]] = [None, '4bit', '8bit'],
    num_sequences: int = 16,
    seq_length: int = 1024,
    device: str = 'cuda',
    seed: int = 42,
    quant_strategy: str = 'conservative',
) -> Dict[str, Dict[str, float]]:
    """
    Compare memory usage across quantization modes.
    
    Supports both GENA-LM (EfficientGENALM) and NT (EfficientNT) models.
    
    Args:
        model_name: HuggingFace model name.
        quantization_modes: List of quantization modes to test.
        num_sequences: Number of sequences.
        seq_length: Length of sequences.
        device: Device to use.
        seed: Random seed.
        quant_strategy: For NT models: 'conservative' or 'aggressive'.
        
    Returns:
        Dictionary with memory metrics for each quantization mode.
    """
    if not torch.cuda.is_available():
        print("CUDA not available, skipping quantization memory benchmark")
        return {}
    
    # Get appropriate model class and tokenizers
    model_class, tokenize_fn, tokenize_unpad_fn, model_type_name = get_model_class_and_tokenizers(model_name)
    is_nt = is_nt_model(model_name)
    
    sequences = generate_random_sequences(num_sequences, seq_length, seed)
    results = {}
    base_memory = None
    
    for quant_mode in tqdm(quantization_modes, desc="Benchmarking quantization memory"):
        try:
            clear_memory()
            
            # Record memory before loading
            torch.cuda.reset_peak_memory_stats()
            
            load_kwargs = {
                'quantization': quant_mode,
                'device': device,
                'dtype': torch.bfloat16,
            }
            if is_nt and quant_mode is not None:
                load_kwargs['quant_strategy'] = quant_strategy
            
            model = model_class.from_pretrained(model_name, **load_kwargs)
            model.eval()
            
            torch.cuda.synchronize()
            model_memory = torch.cuda.memory_allocated() / (1024 ** 3)
            
            # Run inference to measure peak memory
            tokens, cu_seqlens, max_seqlen = tokenize_unpad_fn(sequences)
            tokens = tokens.to(device)
            cu_seqlens = cu_seqlens.to(device)
            
            torch.cuda.reset_peak_memory_stats()
            
            with torch.no_grad():
                _ = model.forward_representation(tokens, pad_args=(cu_seqlens, max_seqlen))
            
            torch.cuda.synchronize()
            peak_memory = torch.cuda.max_memory_allocated() / (1024 ** 3)
            
            if base_memory is None:
                base_memory = peak_memory
            
            memory_reduction = base_memory / peak_memory if peak_memory > 0 else 0
            
            results[quant_mode or 'none'] = {
                'model_memory_gb': model_memory,
                'peak_memory_gb': peak_memory,
                'memory_reduction_vs_fp': memory_reduction,
            }
            
            del model
            clear_memory()
            
        except Exception as e:
            print(f"Failed to benchmark {quant_mode}: {e}")
    
    return results


def run_quantization_benchmark(
    model_name: str = 'AIRI-Institute/gena-lm-bert-base-t2t-multi',
    output_dir: Optional[str] = None,
    device: str = 'cuda',
    seed: int = 42,
    num_runs: int = 3,
    quant_strategy: str = 'conservative',
) -> Dict[str, Any]:
    """
    Run all quantization benchmarks.
    
    Args:
        model_name: HuggingFace model name.
        output_dir: Directory to save results.
        device: Device to use.
        seed: Random seed.
        num_runs: Number of benchmark runs for speed tests.
        quant_strategy: For NT models: 'conservative' (keep SwiGLU in FP16, 
                       better accuracy) or 'aggressive' (quantize all, max 
                       memory savings but lower accuracy).
        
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
        'quant_strategy': quant_strategy,
        'benchmarks': {}
    }
    
    # Check device availability
    if device == 'cuda' and not torch.cuda.is_available():
        print("CUDA not available, quantization benchmarks require GPU")
        return results
    
    print("Running quantization benchmarks")
    print(f"Strategy: {quant_strategy}")
    print("=" * 60)
    
    # 1. Accuracy comparison (with detailed per-token statistics)
    print("\n1. Comparing quantization accuracy...")
    print("   Using 100 sequences for robust statistics")
    accuracy_results = compare_quantization_accuracy(
        model_name=model_name,
        num_sequences=100,  # Increased for more comprehensive evaluation
        seq_length=1024,
        device=device,
        seed=seed,
        quant_strategy=quant_strategy,
    )
    results['benchmarks']['accuracy'] = accuracy_results
    
    # 2. Speed comparison
    print("\n2. Comparing quantization speed...")
    speed_results = compare_quantization_speed(
        model_name=model_name,
        num_sequences=50,
        seq_length=1024,
        num_runs=num_runs,
        device=device,
        seed=seed,
        quant_strategy=quant_strategy,
    )
    results['benchmarks']['speed'] = speed_results
    
    for mode, metrics in speed_results.items():
        print(f"   {mode}: {metrics['throughput_seq_per_sec']:.1f} seq/s ({metrics['speed_change_vs_fp_percent']:+.1f}%)")
    
    # 3. Memory comparison
    print("\n3. Comparing quantization memory...")
    memory_results = compare_quantization_memory(
        model_name=model_name,
        num_sequences=16,
        seq_length=1024,
        device=device,
        seed=seed,
        quant_strategy=quant_strategy,
    )
    results['benchmarks']['memory'] = memory_results
    
    for mode, metrics in memory_results.items():
        print(f"   {mode}: {metrics['peak_memory_gb']:.3f} GB ({metrics['memory_reduction_vs_fp']:.2f}x reduction)")
    
    # Combine into summary with detailed statistics
    summary = []
    for quant_mode in [None, '4bit', '8bit']:
        key = quant_mode or 'none'
        if key in accuracy_results and key in speed_results and key in memory_results:
            # Extract detailed similarity stats if available
            sim_stats = accuracy_results[key].get('embedding_similarity_stats', {})
            summary.append(QuantizationBenchmarkResult(
                quantization=quant_mode,
                model_memory_gb=memory_results[key]['model_memory_gb'],
                peak_memory_gb=memory_results[key]['peak_memory_gb'],
                memory_reduction_vs_fp=memory_results[key]['memory_reduction_vs_fp'],
                throughput_seq_per_sec=speed_results[key]['throughput_seq_per_sec'],
                latency_ms_per_seq=speed_results[key]['latency_ms_per_seq'],
                speed_change_vs_fp_percent=speed_results[key]['speed_change_vs_fp_percent'],
                embedding_cosine_similarity=accuracy_results[key]['embedding_cosine_similarity'],
                log_prob_mse=accuracy_results[key]['log_prob_mse'],
                log_prob_correlation=accuracy_results[key]['log_prob_correlation'],
                embedding_similarity_std=sim_stats.get('std', 0.0) if sim_stats else 0.0,
                embedding_similarity_min=sim_stats.get('min', 0.0) if sim_stats else 0.0,
                embedding_similarity_max=sim_stats.get('max', 0.0) if sim_stats else 0.0,
                embedding_similarity_median=sim_stats.get('median', 0.0) if sim_stats else 0.0,
                num_tokens_evaluated=sim_stats.get('num_tokens', 0) if sim_stats else 0,
                num_sequences=accuracy_results[key].get('num_sequences', 100),
                seq_length=1024,
                device=device,
            ))
    
    results['summary'] = [asdict(r) for r in summary]
    
    # Save results
    if output_dir:
        # Save JSON
        json_path = output_path / 'quantization.json'
        with open(json_path, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to {json_path}")
        
        # Save CSV summary
        if summary:
            df = pd.DataFrame([asdict(r) for r in summary])
            csv_path = output_path / 'quantization_benchmark_results.csv'
            df.to_csv(csv_path, index=False)
            print(f"CSV saved to {csv_path}")
    
    print("\n" + "=" * 60)
    print("Quantization benchmark completed!")
    
    return results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Run quantization benchmarks for GENA-LM and NT models")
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
    parser.add_argument("--quant-strategy", default="conservative", 
                        choices=["conservative", "aggressive"],
                        help="Quantization strategy for NT models: "
                             "'conservative' keeps SwiGLU in FP16 (better accuracy), "
                             "'aggressive' quantizes all layers (max memory savings)")
    
    args = parser.parse_args()
    
    run_quantization_benchmark(
        model_name=args.model,
        output_dir=args.output_dir,
        device=args.device,
        num_runs=args.num_runs,
        seed=args.seed,
        quant_strategy=args.quant_strategy,
    )
