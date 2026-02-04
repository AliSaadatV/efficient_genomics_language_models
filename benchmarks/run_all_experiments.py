#!/usr/bin/env python
"""
Main experiment runner for Efficient DNA Language Model benchmarks.

This script orchestrates all benchmarks from the ESM-Efficient paper,
adapted for GENA-LM and Nucleotide Transformer DNA language models.

Usage:
    # Run all experiments
    python -m benchmarks.run_all_experiments --all
    
    # Run inference benchmarks only
    python -m benchmarks.run_all_experiments --inference
    
    # Run specific benchmark
    python -m benchmarks.run_all_experiments --inference --speed
    
    # Run downstream tasks only
    python -m benchmarks.run_all_experiments --downstream
    
    # Run baseline comparison (Original vs Efficient)
    python -m benchmarks.run_all_experiments --baseline-comparison
    
    # Run with multiple models
    python -m benchmarks.run_all_experiments --inference --models genalm-110m nt-500m
    
    # Run specific benchmarks (canonical names):
    python -m benchmarks.run_all_experiments --benchmark perplexity
    python -m benchmarks.run_all_experiments --benchmark quantization
    python -m benchmarks.run_all_experiments --benchmark memory_ablation
    python -m benchmarks.run_all_experiments --benchmark training_time
    python -m benchmarks.run_all_experiments --benchmark memory_progressive
    python -m benchmarks.run_all_experiments --benchmark lora_sweep
    python -m benchmarks.run_all_experiments --benchmark efficiency_comparison
"""

import argparse
import json
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional

import torch

# Import benchmarks
from .inference.speed_benchmark import run_speed_benchmark
from .inference.memory_benchmark import run_memory_benchmark
from .inference.quantization_benchmark import run_quantization_benchmark
from .inference.baseline_comparison import run_baseline_comparison, MODEL_ALIASES, get_model_display_name

from .downstream.promoter_prediction import run_promoter_benchmark
from .downstream.enhancer_prediction import run_enhancer_benchmark
from .downstream.tf_binding_prediction import run_tf_binding_benchmark
from .downstream.variant_effect_prediction import run_variant_benchmark
from .downstream.sequence_classification import run_classification_benchmark

# New benchmarks (Efficient ESM paper style)
try:
    from .downstream.quantization_metrics import run_full_benchmark as run_quantization_metrics_benchmark
    QUANTIZATION_METRICS_AVAILABLE = True
except ImportError:
    QUANTIZATION_METRICS_AVAILABLE = False
    run_quantization_metrics_benchmark = None

try:
    from .inference.memory_ablation import run_full_ablation as run_memory_ablation_benchmark
    MEMORY_ABLATION_AVAILABLE = True
except ImportError:
    MEMORY_ABLATION_AVAILABLE = False
    run_memory_ablation_benchmark = None

try:
    from .downstream.training_time import run_full_benchmark as run_training_time_benchmark
    TRAINING_TIME_AVAILABLE = True
except ImportError:
    TRAINING_TIME_AVAILABLE = False
    run_training_time_benchmark = None

try:
    from .inference.perplexity_benchmark import run_perplexity_benchmark
    PERPLEXITY_BENCHMARK_AVAILABLE = True
except ImportError:
    PERPLEXITY_BENCHMARK_AVAILABLE = False
    run_perplexity_benchmark = None

try:
    from .downstream.lora_ablation import run_lora_ablation
    LORA_ABLATION_AVAILABLE = True
except ImportError:
    LORA_ABLATION_AVAILABLE = False
    run_lora_ablation = None

# Downstream baseline comparison (new)
try:
    from .downstream.baseline_comparison import (
        run_full_downstream_comparison as run_downstream_baseline_comparison,
    )
    DOWNSTREAM_BASELINE_AVAILABLE = True
except ImportError:
    DOWNSTREAM_BASELINE_AVAILABLE = False
    run_downstream_baseline_comparison = None

# Training memory benchmark (new)
try:
    from .downstream.training_memory_benchmark import (
        run_full_memory_benchmark as run_training_memory_benchmark,
    )
    TRAINING_MEMORY_AVAILABLE = True
except ImportError:
    TRAINING_MEMORY_AVAILABLE = False
    run_training_memory_benchmark = None


# Model aliases are now defined in baseline_comparison.py
# No extensions needed - use MODEL_ALIASES directly


def resolve_model_name(model: str) -> str:
    """Resolve model alias to full HuggingFace name."""
    return MODEL_ALIASES.get(model, model)


def construct_output_dir_name(
    base_dir: str,
    mode: str,
    benchmark_name: Optional[str] = None,
    batch_size: Optional[int] = None,
    seq_length: Optional[int] = None,
    seq_lengths: Optional[List[int]] = None,
    lora_rank: Optional[int] = None,
) -> str:
    """
    Construct a descriptive output directory name based on benchmark mode and parameters.
    
    Output format: {base_dir}/{mode}_{benchmark}[_bs{batch_size}][_seq{seq_length}][_r{rank}]
    
    Naming conventions:
    - No abbreviations in benchmark names (e.g., 'memory_ablation' not 'mem_ablation')
    - Use 'r' for LoRA rank (e.g., 'r16' not 'lora16')
    - Use 'throughput' instead of 'speed_memory'
    - Use 'tasks' instead of 'downstream' for fine-tuning tasks
    
    Args:
        base_dir: Base output directory (e.g., 'results')
        mode: Benchmark mode ('inference', 'training', 'finetuning')
        benchmark_name: Specific benchmark name (e.g., 'memory_ablation', 'throughput')
        batch_size: Batch size used
        seq_length: Single sequence length used
        seq_lengths: List of sequence lengths (will be formatted as range)
        lora_rank: LoRA rank if applicable
    
    Returns:
        Constructed output directory path
    """
    # Normalize benchmark names for consistency
    BENCHMARK_NAME_MAP = {
        # Legacy -> Standardized (no abbreviations, clearer names)
        'mem_ablation': 'memory_ablation',
        'speed_memory': 'throughput',
        'downstream': 'tasks',
        'downstream_baseline': 'comparison',
        'lora_ablation': 'lora_sweep',
        'training_memory': 'memory_progressive',
    }
    
    parts = [mode]
    
    if benchmark_name:
        # Normalize benchmark name
        normalized_name = BENCHMARK_NAME_MAP.get(benchmark_name, benchmark_name)
        parts.append(normalized_name)
    
    if batch_size is not None:
        parts.append(f"bs{batch_size}")
    
    if seq_length is not None:
        parts.append(f"seq{seq_length}")
    elif seq_lengths:
        if len(seq_lengths) == 1:
            parts.append(f"seq{seq_lengths[0]}")
        else:
            parts.append(f"seq{min(seq_lengths)}-{max(seq_lengths)}")
    
    if lora_rank is not None:
        parts.append(f"r{lora_rank}")  # Use 'r' instead of 'lora' for brevity
    
    subdir = "_".join(parts)
    return f"{base_dir}/{subdir}"


def get_system_info() -> Dict[str, Any]:
    """Get system information for reproducibility."""
    info = {
        'timestamp': datetime.now().isoformat(),
        'pytorch_version': torch.__version__,
        'cuda_available': torch.cuda.is_available(),
    }
    
    if torch.cuda.is_available():
        info['cuda_version'] = torch.version.cuda
        info['gpu_name'] = torch.cuda.get_device_name(0)
        info['gpu_count'] = torch.cuda.device_count()
        info['gpu_memory_gb'] = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    
    return info


def run_inference_benchmarks(
    model_name: str,
    output_dir: str,
    device: str,
    seed: int,
    run_speed: bool = True,
    run_memory: bool = True,
    run_quantization: bool = True,
    run_baseline: bool = False,
    num_runs: int = 3,
) -> Dict[str, Any]:
    """Run all inference benchmarks for a single model."""
    results = {}
    
    if run_speed:
        print("\n" + "=" * 70)
        print("RUNNING SPEED BENCHMARK")
        print("=" * 70)
        results['speed'] = run_speed_benchmark(
            model_name=model_name,
            output_dir=f"{output_dir}/inference",
            device=device,
            seed=seed,
            num_runs=num_runs,
            include_quantization=False,
        )
    
    if run_memory:
        print("\n" + "=" * 70)
        print("RUNNING MEMORY BENCHMARK")
        print("=" * 70)
        results['memory'] = run_memory_benchmark(
            model_name=model_name,
            output_dir=f"{output_dir}/inference",
            device=device,
            seed=seed,
            include_quantization=False,
        )
    
    if run_quantization:
        print("\n" + "=" * 70)
        print("RUNNING QUANTIZATION BENCHMARK")
        print("=" * 70)
        results['quantization'] = run_quantization_benchmark(
            model_name=model_name,
            output_dir=f"{output_dir}/inference",
            device=device,
            seed=seed,
        )
    
    return results


def run_multi_model_inference_benchmarks(
    model_names: List[str],
    output_dir: str,
    device: str,
    seed: int,
    run_speed: bool = True,
    run_memory: bool = True,
    run_quantization: bool = True,
    run_baseline: bool = False,
    num_runs: int = 3,
) -> Dict[str, Any]:
    """Run inference benchmarks across multiple models."""
    all_model_results = {}
    
    for model_name in model_names:
        full_model_name = resolve_model_name(model_name)
        model_key = model_name if model_name in MODEL_ALIASES else 'custom'
        
        print("\n" + "=" * 70)
        print(f"BENCHMARKING MODEL: {model_name}")
        print(f"Full name: {full_model_name}")
        print("=" * 70)
        
        # Create model-specific output directory
        model_output_dir = f"{output_dir}/{model_key}"
        Path(model_output_dir).mkdir(parents=True, exist_ok=True)
        
        model_results = run_inference_benchmarks(
            model_name=full_model_name,
            output_dir=model_output_dir,
            device=device,
            seed=seed,
            run_speed=run_speed,
            run_memory=run_memory,
            run_quantization=run_quantization,
            run_baseline=run_baseline,
            num_runs=num_runs,
        )
        
        all_model_results[model_key] = {
            'model_name': full_model_name,
            'model_alias': model_key,
            'benchmarks': model_results,
        }
    
    return all_model_results


def run_baseline_comparison_benchmark(
    model_names: List[str],
    output_dir: str,
    device: str,
    seed: int,
    num_sequences: int = 32,
    seq_length: int = 1024,
    num_runs: int = 3,
    run_scaling: bool = True,
) -> Dict[str, Any]:
    """Run baseline comparison benchmarks (Original vs Efficient)."""
    print("\n" + "=" * 70)
    print("RUNNING BASELINE COMPARISON BENCHMARK")
    print("Original HuggingFace Model vs Efficient Implementation")
    print("(EfficientGENALM for GENA-LM, EfficientNT for Nucleotide Transformer)")
    print("=" * 70)
    
    return run_baseline_comparison(
        model_names=model_names,
        output_dir=f"{output_dir}/inference",
        num_sequences=num_sequences,
        seq_length=seq_length,
        num_runs=num_runs,
        run_scaling=run_scaling,
        device=device,
        seed=seed,
    )


def run_downstream_benchmarks(
    model_name: str,
    output_dir: str,
    device: str,
    seed: int,
    num_epochs: int = 5,
    batch_size: int = 16,
    lora_rank: int = 16,
    run_promoter: bool = True,
    run_enhancer: bool = True,
    run_tf_binding: bool = True,
    run_variant: bool = True,
    run_classification: bool = True,
) -> Dict[str, Any]:
    """Run all downstream task benchmarks."""
    results = {}
    
    if run_promoter:
        print("\n" + "=" * 70)
        print("RUNNING PROMOTER PREDICTION BENCHMARK")
        print("=" * 70)
        results['promoter'] = run_promoter_benchmark(
            model_name=model_name,
            output_dir=f"{output_dir}/downstream",
            device=device,
            num_epochs=num_epochs,
            batch_size=batch_size,
            lora_rank=lora_rank,
            seed=seed,
        )
    
    if run_enhancer:
        print("\n" + "=" * 70)
        print("RUNNING ENHANCER PREDICTION BENCHMARK")
        print("=" * 70)
        results['enhancer'] = run_enhancer_benchmark(
            model_name=model_name,
            output_dir=f"{output_dir}/downstream",
            device=device,
            num_epochs=num_epochs,
            batch_size=batch_size,
            lora_rank=lora_rank,
            seed=seed,
        )
    
    if run_tf_binding:
        print("\n" + "=" * 70)
        print("RUNNING TF BINDING PREDICTION BENCHMARK")
        print("=" * 70)
        results['tf_binding'] = run_tf_binding_benchmark(
            model_name=model_name,
            output_dir=f"{output_dir}/downstream",
            device=device,
            num_epochs=num_epochs,
            batch_size=batch_size,
            lora_rank=lora_rank,
            seed=seed,
        )
    
    if run_variant:
        print("\n" + "=" * 70)
        print("RUNNING VARIANT EFFECT PREDICTION BENCHMARK")
        print("=" * 70)
        results['variant'] = run_variant_benchmark(
            model_name=model_name,
            output_dir=f"{output_dir}/downstream",
            device=device,
            seed=seed,
        )
    
    if run_classification:
        print("\n" + "=" * 70)
        print("RUNNING SEQUENCE CLASSIFICATION BENCHMARK")
        print("=" * 70)
        results['classification'] = run_classification_benchmark(
            model_name=model_name,
            output_dir=f"{output_dir}/downstream",
            device=device,
            num_epochs=num_epochs,
            batch_size=batch_size,
            lora_rank=lora_rank,
            seed=seed,
        )
    
    return results


def generate_summary_report(
    all_results: Dict[str, Any],
    output_dir: str,
) -> str:
    """Generate a markdown summary report with efficiency gains tables."""
    lines = [
        "# Efficient DNA Language Model Benchmark Results",
        "",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
    ]
    
    # System info
    if 'system_info' in all_results:
        info = all_results['system_info']
        lines.extend([
            "## System Information",
            "",
            f"- PyTorch Version: {info.get('pytorch_version', 'N/A')}",
            f"- CUDA Available: {info.get('cuda_available', False)}",
        ])
        if info.get('cuda_available'):
            lines.extend([
                f"- CUDA Version: {info.get('cuda_version', 'N/A')}",
                f"- GPU: {info.get('gpu_name', 'N/A')}",
                f"- GPU Memory: {info.get('gpu_memory_gb', 0):.1f} GB",
            ])
        lines.append("")
    
    # Models tested
    if 'models' in all_results:
        models = all_results['models']
        lines.extend([
            "## Models Tested",
            "",
        ])
        for model in models:
            full_name = resolve_model_name(model)
            lines.append(f"- **{model}**: `{full_name}`")
        lines.append("")
    
    # Baseline comparison (Efficient vs Original) - KEY SECTION
    if 'baseline_comparison' in all_results:
        baseline = all_results['baseline_comparison']
        lines.extend([
            "## Efficiency Gains vs Original Model",
            "",
            "This section compares the efficient implementation against the original HuggingFace model.",
            "",
        ])
        
        if 'comparisons' in baseline:
            # Multi-model comparison table
            lines.extend([
                "### Summary Table",
                "",
                "| Model | Original Speed | Efficient Speed | Speedup | Original Memory | Efficient Memory | Memory Reduction |",
                "|-------|----------------|-----------------|---------|-----------------|------------------|------------------|",
            ])
            
            for model_key, model_data in baseline['comparisons'].items():
                main = model_data.get('main', {})
                orig_speed = main.get('original_throughput_seq_per_sec', 0)
                eff_speed = main.get('efficient_throughput_seq_per_sec', 0)
                speedup = main.get('speedup_factor', 0)
                orig_mem = main.get('original_peak_memory_gb', 0)
                eff_mem = main.get('efficient_peak_memory_gb', 0)
                mem_reduction = main.get('memory_reduction_factor', 0)
                
                lines.append(
                    f"| {get_model_display_name(model_key)} | "
                    f"{orig_speed:.1f} seq/s | "
                    f"{eff_speed:.1f} seq/s | "
                    f"**{speedup:.2f}x** | "
                    f"{orig_mem:.2f} GB | "
                    f"{eff_mem:.2f} GB | "
                    f"**{mem_reduction:.2f}x** |"
                )
            lines.append("")
            
            # Detailed results per model
            for model_key, model_data in baseline['comparisons'].items():
                main = model_data.get('main', {})
                lines.extend([
                    f"### {get_model_display_name(model_key)} Model Details",
                    "",
                    f"- **Speedup**: {main.get('speedup_factor', 0):.2f}x faster",
                    f"- **Memory Reduction**: {main.get('memory_reduction_factor', 0):.2f}x less memory",
                    f"- **Latency Reduction**: {main.get('latency_reduction_percent', 0):.1f}% lower latency",
                    "",
                ])
        
        elif 'summary' in baseline:
            # Single summary format
            for entry in baseline['summary']:
                lines.extend([
                    f"### {entry.get('Model', 'Unknown')} Model",
                    "",
                    f"| Metric | Original | Efficient | Improvement |",
                    f"|--------|----------|-----------|-------------|",
                    f"| Throughput | {entry.get('Original (seq/s)', 'N/A')} | {entry.get('Efficient (seq/s)', 'N/A')} | {entry.get('Speedup', 'N/A')} |",
                    f"| Memory | {entry.get('Orig Mem (GB)', 'N/A')} | {entry.get('Eff Mem (GB)', 'N/A')} | {entry.get('Mem Reduction', 'N/A')} |",
                    "",
                ])
    
    # Inference benchmarks
    if 'inference' in all_results:
        inference = all_results['inference']
        
        # Check for multi-model results
        # Single-model structure has keys like 'speed', 'memory', 'quantization'
        # Multi-model structure has model names as keys with 'benchmarks' inside
        single_model_keys = {'speed', 'memory', 'quantization'}
        is_multi_model = isinstance(inference, dict) and not any(
            k in single_model_keys for k in inference.keys()
        ) and any(
            isinstance(v, dict) and 'benchmarks' in v for v in inference.values()
        )
        
        if is_multi_model:
            lines.extend([
                "## Inference Benchmarks (Per Model)",
                "",
            ])
            for model_key, model_inf in inference.items():
                if isinstance(model_inf, dict) and 'benchmarks' in model_inf:
                    lines.append(f"### {get_model_display_name(model_key)} Model")
                    lines.append("")
                    _add_inference_results(lines, model_inf.get('benchmarks', {}))
        else:
            lines.extend([
                "## Inference Benchmarks",
                "",
            ])
            if 'speed' in inference and 'benchmarks' in inference['speed']:
                _add_inference_results(lines, inference['speed']['benchmarks'])
            if 'memory' in inference and 'benchmarks' in inference['memory']:
                _add_memory_results(lines, inference['memory']['benchmarks'])
            if 'quantization' in inference and 'summary' in inference['quantization']:
                _add_quantization_results(lines, inference['quantization'])
    
    # Downstream benchmarks
    if 'downstream' in all_results:
        downstream = all_results['downstream']
        
        # Check for multi-model results
        is_multi_model = isinstance(downstream, dict) and all(
            isinstance(v, dict) and not any(k in v for k in ['test_metrics', 'accuracy'])
            for v in downstream.values()
        )
        
        if is_multi_model:
            lines.extend([
                "## Downstream Task Benchmarks (Per Model)",
                "",
            ])
            for model_key, model_ds in downstream.items():
                if isinstance(model_ds, dict):
                    lines.append(f"### {get_model_display_name(model_key)} Model")
                    lines.append("")
                    _add_downstream_results(lines, model_ds)
        else:
            lines.extend([
                "## Downstream Task Benchmarks",
                "",
            ])
            _add_downstream_results(lines, downstream)
    
    # Write report
    report = "\n".join(lines)
    
    report_path = Path(output_dir) / "benchmark_report.md"
    with open(report_path, 'w') as f:
        f.write(report)
    
    print(f"\nReport saved to {report_path}")
    
    # Generate basic figures if visualization available
    try:
        from .utils.visualization import generate_benchmark_figures
        figure_paths = generate_benchmark_figures(all_results, output_dir)
        if figure_paths:
            print(f"Basic figures saved: {len(figure_paths)} files")
    except ImportError:
        pass
    except Exception as e:
        print(f"Warning: Could not generate basic figures: {e}")
    
    # Generate publication-ready figures
    try:
        from .utils.publication_plots import generate_publication_figures
        pub_paths = generate_publication_figures(all_results, output_dir)
        if pub_paths:
            print(f"Publication figures saved: {len(pub_paths)} files")
    except ImportError:
        print("Note: publication_plots not available for publication figures")
    except Exception as e:
        print(f"Warning: Could not generate publication figures: {e}")
    
    return report


def _add_inference_results(lines: List[str], benchmarks: Dict[str, Any]) -> None:
    """Add inference benchmark results to report lines."""
    # Baseline comparison
    if 'baseline_comparison' in benchmarks:
        bc = benchmarks['baseline_comparison']
        lines.extend([
            "#### Efficient vs Original Comparison",
            "",
        ])
        if bc.get('original'):
            lines.append(f"- Original throughput: {bc['original']['throughput_seq_per_sec']:.1f} seq/s")
        lines.append(f"- Efficient throughput: {bc['efficient']['throughput_seq_per_sec']:.1f} seq/s")
        lines.append(f"- **Speedup: {bc['speedup']:.2f}x**")
        lines.append("")
    
    # Padded vs Unpadded
    if 'padded_vs_unpadded' in benchmarks:
        pvu = benchmarks['padded_vs_unpadded']
        lines.extend([
            "#### Padded vs Partition-Attention",
            "",
            f"- Padded throughput: {pvu['padded']['throughput_seq_per_sec']:.1f} seq/s",
            f"- Partition-Attention throughput: {pvu['unpadded']['throughput_seq_per_sec']:.1f} seq/s",
            f"- Speedup: {pvu['speedup']:.2f}x",
            "",
        ])


def _add_memory_results(lines: List[str], benchmarks: Dict[str, Any]) -> None:
    """Add memory benchmark results to report lines."""
    # Baseline comparison
    if 'baseline_comparison' in benchmarks:
        bc = benchmarks['baseline_comparison']
        lines.extend([
            "#### Memory: Efficient vs Original",
            "",
        ])
        if bc.get('original'):
            lines.append(f"- Original peak memory: {bc['original']['peak_memory_gb']:.3f} GB")
        lines.append(f"- Efficient peak memory: {bc['efficient']['peak_memory_gb']:.3f} GB")
        lines.append(f"- **Memory reduction: {bc['memory_reduction_factor']:.2f}x**")
        lines.append("")
    
    # Padded vs Unpadded
    if 'padded_vs_unpadded' in benchmarks:
        pvu = benchmarks['padded_vs_unpadded']
        lines.extend([
            "#### Memory: Padded vs Partition-Attention",
            "",
            f"- Padded peak memory: {pvu['padded']['peak_memory_gb']:.3f} GB",
            f"- Partition-Attention peak memory: {pvu['unpadded']['peak_memory_gb']:.3f} GB",
            f"- Memory reduction: {pvu['memory_reduction']:.2f}x",
            "",
        ])


def _add_quantization_results(lines: List[str], quantization: Dict[str, Any]) -> None:
    """Add quantization benchmark results to report lines."""
    if 'summary' in quantization:
        lines.extend([
            "#### Quantization Impact",
            "",
            "| Mode | Memory (GB) | Memory Reduction | Speed Change | Cosine Similarity |",
            "|------|-------------|------------------|--------------|-------------------|",
        ])
        for entry in quantization['summary']:
            lines.append(
                f"| {entry['quantization'] or 'none'} | "
                f"{entry['peak_memory_gb']:.3f} | "
                f"{entry['memory_reduction_vs_fp']:.2f}x | "
                f"{entry['speed_change_vs_fp_percent']:+.1f}% | "
                f"{entry['embedding_cosine_similarity']:.4f} |"
            )
        lines.append("")


def _add_downstream_results(lines: List[str], downstream: Dict[str, Any]) -> None:
    """Add downstream task results to report lines."""
    # Summary table
    lines.extend([
        "| Task | Accuracy | F1 Score | AU-ROC | AU-PRC |",
        "|------|----------|----------|--------|--------|",
    ])
    
    for task_name, task_results in downstream.items():
        if isinstance(task_results, dict) and 'test_metrics' in task_results:
            metrics = task_results['test_metrics']
            acc = metrics.get('accuracy', 'N/A')
            f1 = metrics.get('f1_score', metrics.get('macro_f1', 'N/A'))
            auroc = metrics.get('auroc', metrics.get('macro_auroc', 'N/A'))
            auprc = metrics.get('auprc', metrics.get('macro_auprc', 'N/A'))
            
            acc_str = f"{acc:.4f}" if isinstance(acc, float) else str(acc)
            f1_str = f"{f1:.4f}" if isinstance(f1, float) else str(f1)
            auroc_str = f"{auroc:.4f}" if isinstance(auroc, float) else str(auroc)
            auprc_str = f"{auprc:.4f}" if isinstance(auprc, float) else str(auprc)
            
            lines.append(f"| {task_name} | {acc_str} | {f1_str} | {auroc_str} | {auprc_str} |")
    
    lines.append("")
    
    # Variant effect special metrics
    if 'variant' in downstream:
        variant = downstream['variant']
        if isinstance(variant, dict) and 'test_metrics' in variant:
            metrics = variant['test_metrics']
            lines.extend([
                "**Variant Effect Prediction (Zero-shot)**",
                "",
                f"- Spearman Correlation: {metrics.get('spearman_correlation', 'N/A')}",
                f"- Pearson Correlation: {metrics.get('pearson_correlation', 'N/A')}",
                "",
            ])


def run_new_benchmarks(
    benchmark_name: str,
    model_names: List[str],
    output_dir: str,
    device: str,
    seed: int,
    **kwargs,
) -> Dict[str, Any]:
    """
    Run benchmarks (Efficient ESM paper style).
    
    Available benchmarks (canonical names):
    - perplexity: Validate perplexity between original and efficient
    - quantization: Measure how quantization affects F1/Accuracy/AU-ROC
    - memory_ablation: Compare memory across FlashAttn/Checkpointing/DeepSpeed
    - training_time: Compare training speed (baseline vs efficient)
    - memory_progressive: Training memory with progressive optimizations
    - lora_sweep: LoRA hyperparameter sweep (rank, alpha)
    - efficiency_comparison: Baseline vs efficient implementation comparison
    
    Args:
        benchmark_name: Name of benchmark to run (canonical or legacy name).
        model_names: List of model aliases.
        output_dir: Output directory.
        device: Device to use.
        seed: Random seed.
        **kwargs: Additional benchmark-specific arguments.
        
    Returns:
        Benchmark results dictionary.
    """
    # Canonical benchmark names (single source of truth)
    # Legacy names are mapped to canonical names for backward compatibility
    CANONICAL_NAMES = {
        'perplexity',           # Perplexity validation
        'quantization',         # Quantization impact on downstream tasks
        'memory_ablation',      # Memory ablation study
        'training_time',        # Training time benchmark
        'memory_progressive',   # Progressive memory optimizations
        'lora_sweep',           # LoRA hyperparameter sweep
        'efficiency_comparison', # Efficient vs baseline comparison
    }
    
    # Legacy name mapping (deprecated names -> canonical names)
    LEGACY_NAME_MAPPING = {
        'perplexity_validation': 'perplexity',
        'quantization_impact': 'quantization',
        'quantization_metrics': 'quantization',
        'training_memory': 'memory_progressive',
        'lora_ablation': 'lora_sweep',
        'downstream_baseline': 'efficiency_comparison',
    }
    
    # Normalize to canonical name (supports legacy names for backward compatibility)
    canonical_name = LEGACY_NAME_MAPPING.get(benchmark_name, benchmark_name)
    
    results = {}
    
    if canonical_name == 'quantization':
        if not QUANTIZATION_METRICS_AVAILABLE:
            raise ImportError("quantization benchmark not available")
        
        print("\n" + "=" * 70)
        print("RUNNING QUANTIZATION IMPACT BENCHMARK")
        print("Tasks: promoter_all, enhancers, splice_sites_all")
        print("Quantization: None, 8-bit, 4-bit")
        print("=" * 70)
        
        results = run_quantization_metrics_benchmark(
            models=model_names,
            tasks=kwargs.get('tasks', ['promoter_all', 'enhancers', 'splice_sites_all']),
            quantizations=kwargs.get('quantizations', [None, '8bit', '4bit']),
            output_dir=output_dir,
            device=device,
            seed=seed,
            num_epochs=kwargs.get('num_epochs', 5),
            batch_size=kwargs.get('batch_size', 16),
            learning_rate=kwargs.get('learning_rate', 1e-4),
            lora_rank=kwargs.get('lora_rank', 16),
        )
    
    elif canonical_name == 'memory_ablation':
        if not MEMORY_ABLATION_AVAILABLE:
            raise ImportError("memory_ablation benchmark not available")
        
        print("\n" + "=" * 70)
        print("RUNNING MEMORY ABLATION STUDY")
        print("Configs: Baseline, +FlashAttn, +Checkpointing, +DeepSpeed")
        print("=" * 70)
        
        results = run_memory_ablation_benchmark(
            models=model_names,
            batch_sizes=kwargs.get('batch_sizes', [16]),
            seq_lengths=kwargs.get('seq_lengths', [1000]),
            output_dir=output_dir,
            device=device,
            include_zero=kwargs.get('include_zero', True),
        )
    
    elif canonical_name == 'training_time':
        if not TRAINING_TIME_AVAILABLE:
            raise ImportError("training_time benchmark not available")
        
        print("\n" + "=" * 70)
        print("RUNNING TRAINING TIME BENCHMARK")
        print("Task: H3K27ac (30k sequences, 1000bp)")
        print("Comparison: Baseline vs Efficient")
        print("=" * 70)
        
        results = run_training_time_benchmark(
            models=model_names,
            task=kwargs.get('task', 'H3K27ac'),
            batch_sizes=kwargs.get('batch_sizes', [16]),
            output_dir=output_dir,
            device=device,
            seed=seed,
        )
    
    elif canonical_name == 'perplexity':
        if not PERPLEXITY_BENCHMARK_AVAILABLE:
            raise ImportError("perplexity benchmark not available")
        
        print("\n" + "=" * 70)
        print("RUNNING PERPLEXITY VALIDATION BENCHMARK")
        print("Comparing original HF vs efficient implementation")
        print("=" * 70)
        
        all_results = {}
        for model_name in model_names:
            print(f"\nBenchmarking: {model_name}")
            model_results = run_perplexity_benchmark(
                model_name=model_name,
                num_sequences=kwargs.get('num_sequences', 50),
                seq_length=kwargs.get('seq_length', 1000),
                device=device,
                seed=seed,
                output_dir=output_dir,
            )
            all_results[model_name] = model_results
        
        results = all_results if len(all_results) > 1 else list(all_results.values())[0]
    
    elif canonical_name == 'lora_sweep':
        if not LORA_ABLATION_AVAILABLE:
            raise ImportError("lora_sweep benchmark not available")
        
        print("\n" + "=" * 70)
        print("RUNNING LORA HYPERPARAMETER SWEEP")
        print("Testing different LoRA ranks and alpha values")
        print("=" * 70)
        
        all_results = {}
        for model_name in model_names:
            print(f"\nBenchmarking: {model_name}")
            model_results = run_lora_ablation(
                model_name=model_name,
                ranks=kwargs.get('ranks', [4, 8, 16, 32]),
                alphas=kwargs.get('alphas', [8, 16, 32]),
                num_samples=kwargs.get('num_samples', 1000),
                num_epochs=kwargs.get('num_epochs', 3),
                device=device,
                seed=seed,
                output_dir=output_dir,
            )
            all_results[model_name] = model_results
        
        results = all_results if len(all_results) > 1 else list(all_results.values())[0]
    
    elif canonical_name == 'efficiency_comparison':
        if not DOWNSTREAM_BASELINE_AVAILABLE:
            raise ImportError("efficiency_comparison benchmark not available")
        
        print("\n" + "=" * 70)
        print("RUNNING EFFICIENCY COMPARISON BENCHMARK")
        print("Comparing baseline HuggingFace vs efficient implementation")
        print("Tasks: promoter, enhancer, tf_binding, classification")
        print("=" * 70)
        
        results = run_downstream_baseline_comparison(
            models=model_names,
            tasks=kwargs.get('tasks', ['promoter', 'enhancer']),
            num_epochs=kwargs.get('num_epochs', 5),
            batch_size=kwargs.get('batch_size', 16),
            learning_rate=kwargs.get('learning_rate', 1e-4),
            use_lora=kwargs.get('use_lora', True),  # Default: True - same for baseline and efficient
            lora_rank=kwargs.get('lora_rank', 16),
            use_checkpointing=kwargs.get('use_checkpointing', 'auto'),  # Smart checkpointing based on model size
            use_synthetic=kwargs.get('use_synthetic', True),
            num_samples=kwargs.get('num_samples', 2000),
            device=device,
            seed=seed,
            output_dir=output_dir,
        )
    
    elif canonical_name == 'memory_progressive':
        if not TRAINING_MEMORY_AVAILABLE:
            raise ImportError("memory_progressive benchmark not available")
        
        print("\n" + "=" * 70)
        print("RUNNING MEMORY PROGRESSIVE BENCHMARK")
        print("Measuring memory with progressive optimizations")
        print("Configs: Baseline, +FlashAttn, +Checkpointing, +LoRA, +DeepSpeed")
        print("=" * 70)
        
        results = run_training_memory_benchmark(
            models=model_names,
            task=kwargs.get('task', 'H3K27ac'),
            batch_sizes=kwargs.get('batch_sizes', [16]),
            lora_rank=kwargs.get('lora_rank', 16),
            device=device,
            seed=seed,
            output_dir=output_dir,
        )
    
    else:
        available = sorted(CANONICAL_NAMES)
        raise ValueError(f"Unknown benchmark: {benchmark_name}. Available: {available}")
    
    return results


def main():
    parser = argparse.ArgumentParser(
        description="Run Efficient DNA Language Model benchmarks (GENA-LM and NT)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Run all experiments
    python benchmarks/run_all_experiments.py --all
    
    # Run inference benchmarks only
    python benchmarks/run_all_experiments.py --inference
    
    # Run specific inference benchmark
    python benchmarks/run_all_experiments.py --inference --speed
    
    # Run downstream tasks only
    python benchmarks/run_all_experiments.py --downstream
    
    # Run specific downstream task
    python benchmarks/run_all_experiments.py --downstream --promoter --enhancer
    
    # Run baseline comparison (Original vs Efficient)
    python benchmarks/run_all_experiments.py --baseline-comparison
    
    # Run with multiple models
    python benchmarks/run_all_experiments.py --inference --models genalm-110m genalm-336m
    
    # Run baseline comparison with all models
    python benchmarks/run_all_experiments.py --baseline-comparison --models genalm-110m genalm-336m nt-500m nt-2.5b

Available model aliases:
  GENA-LM models:
    - genalm-110m: AIRI-Institute/gena-lm-bert-base-t2t-multi (110M params)
    - genalm-336m: AIRI-Institute/gena-lm-bert-large-t2t (336M params)
  
  Nucleotide Transformer v1 models:
    - nt-500m: InstaDeepAI/nucleotide-transformer-500m-human-ref (500M params)
    - nt-2.5b: InstaDeepAI/nucleotide-transformer-2.5b-multi-species (2.5B params)
        """
    )
    
    # Model and output settings
    parser.add_argument("--model", default="genalm-110m",
                        help="Model name or path (for single model runs)")
    parser.add_argument("--models", nargs='+', default=None,
                        help="Multiple model names or aliases to benchmark (e.g., genalm-110m nt-500m)")
    parser.add_argument("--output-dir", default="results",
                        help="Output directory for results")
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"],
                        help="Device to use")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    
    # Benchmark selection
    parser.add_argument("--all", action="store_true",
                        help="Run all benchmarks")
    parser.add_argument("--inference", action="store_true",
                        help="Run inference benchmarks")
    parser.add_argument("--downstream", action="store_true",
                        help="Run downstream task benchmarks")
    parser.add_argument("--baseline-comparison", action="store_true",
                        help="Run baseline comparison (Original vs Efficient model)")
    
    # Specific inference benchmarks
    parser.add_argument("--speed", action="store_true",
                        help="Run speed benchmark")
    parser.add_argument("--memory", action="store_true",
                        help="Run memory benchmark")
    parser.add_argument("--quantization", action="store_true",
                        help="Run quantization benchmark")
    
    # Specific downstream tasks
    parser.add_argument("--promoter", action="store_true",
                        help="Run promoter prediction benchmark")
    parser.add_argument("--enhancer", action="store_true",
                        help="Run enhancer prediction benchmark")
    parser.add_argument("--tf-binding", action="store_true",
                        help="Run TF binding prediction benchmark")
    parser.add_argument("--variant", action="store_true",
                        help="Run variant effect prediction benchmark")
    parser.add_argument("--classification", action="store_true",
                        help="Run sequence classification benchmark")
    
    # Training settings for downstream tasks
    parser.add_argument("--epochs", type=int, default=5,
                        help="Number of training epochs for downstream tasks")
    parser.add_argument("--batch-size", type=int, default=16,
                        help="Batch size for downstream tasks")
    parser.add_argument("--lora-rank", type=int, default=16,
                        help="LoRA rank for fine-tuning")
    
    # Benchmark settings
    parser.add_argument("--num-runs", type=int, default=10,
                        help="Number of benchmark runs for timing")
    parser.add_argument("--num-sequences", type=int, default=32,
                        help="Number of sequences for baseline comparison")
    parser.add_argument("--seq-length", type=int, default=1024,
                        help="Sequence length in basepairs for baseline comparison (1024 bp ≈ 186 tokens)")
    parser.add_argument("--no-scaling", action="store_true",
                        help="Skip sequence length and batch size scaling tests in baseline comparison")
    
    # Figure generation
    parser.add_argument("--generate-figures", action="store_true",
                        help="Generate publication figures from existing summary.json")
    parser.add_argument("--results-file", type=str, default=None,
                        help="Path to existing summary.json for figure generation")
    
    # Benchmarks (Efficient ESM paper style)
    # Canonical names are the primary interface; legacy names supported for backward compatibility
    parser.add_argument("--benchmark", type=str, default=None,
                        choices=[
                            # Canonical names (preferred)
                            'perplexity', 'quantization', 'memory_ablation',
                            'training_time', 'memory_progressive', 'lora_sweep',
                            'efficiency_comparison',
                            # Legacy names (deprecated, kept for backward compatibility)
                            'perplexity_validation', 'quantization_impact', 'quantization_metrics',
                            'lora_ablation', 'downstream_baseline', 'training_memory',
                        ],
                        help="Run a specific benchmark: perplexity, quantization, memory_ablation, "
                             "training_time, memory_progressive, lora_sweep, efficiency_comparison")
    parser.add_argument("--include-zero", action="store_true",
                        help="Include DeepSpeed ZeRO-offload in memory ablation")
    
    args = parser.parse_args()
    
    # Handle figure generation from existing results
    if args.generate_figures:
        if args.results_file:
            results_file = Path(args.results_file)
        else:
            # Try standardized name first, then legacy
            results_file = Path(args.output_dir) / "summary.json"
            if not results_file.exists():
                results_file = Path(args.output_dir) / "benchmark_summary.json"
        
        if not Path(results_file).exists():
            print(f"Error: Results file not found. Looked for:")
            print(f"  - {args.output_dir}/summary.json")
            print(f"  - {args.output_dir}/benchmark_summary.json")
            print("Run benchmarks first or specify --results-file path")
            return
        
        print("=" * 70)
        print("GENERATING PUBLICATION FIGURES")
        print("=" * 70)
        print(f"Loading results from: {results_file}")
        
        try:
            from .utils.publication_plots import load_results_and_generate
            saved_paths = load_results_and_generate(results_file, args.output_dir)
            print(f"\nGenerated {len(saved_paths)} figure files")
            for path in saved_paths:
                print(f"  - {path}")
        except Exception as e:
            print(f"Error generating figures: {e}")
            import traceback
            traceback.print_exc()
        return
    
    # Determine what to run
    run_all = args.all
    run_inference = args.inference or run_all
    run_downstream = args.downstream or run_all
    run_baseline = args.baseline_comparison
    run_new_benchmark = args.benchmark is not None
    
    # If specific benchmarks are specified, use those
    specific_inference = args.speed or args.memory or args.quantization
    specific_downstream = (args.promoter or args.enhancer or args.tf_binding or 
                          args.variant or args.classification)
    
    # If nothing specified, show help
    if not (run_all or run_inference or run_downstream or run_baseline or
            specific_inference or specific_downstream or run_new_benchmark):
        parser.print_help()
        return
    
    # Determine models to use
    if args.models:
        model_list = args.models
    else:
        # Use single model (resolve alias if needed)
        model_list = [args.model]
    
    use_multi_model = len(model_list) > 1 or (args.models is not None)
    
    # Create output directory
    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    print("=" * 70)
    print("EFFICIENT DNA LANGUAGE MODEL BENCHMARK SUITE")
    print("Supports GENA-LM and Nucleotide Transformer models")
    print("=" * 70)
    if use_multi_model:
        print(f"Models: {', '.join(model_list)}")
    else:
        print(f"Model: {model_list[0]}")
    print(f"Device: {args.device}")
    print(f"Output: {args.output_dir}")
    print(f"Seed: {args.seed}")
    
    start_time = time.time()
    
    # Collect results
    all_results = {
        'system_info': get_system_info(),
        'models': model_list,
        'multi_model': use_multi_model,
    }
    
    # Run baseline comparison benchmark
    if run_baseline:
        all_results['baseline_comparison'] = run_baseline_comparison_benchmark(
            model_names=model_list,
            output_dir=args.output_dir,
            device=args.device,
            seed=args.seed,
            num_sequences=args.num_sequences,
            seq_length=args.seq_length,
            num_runs=args.num_runs,
            run_scaling=not args.no_scaling,
        )
    
    # Run new-style benchmarks (Efficient ESM paper style)
    if run_new_benchmark:
        try:
            benchmark_results = run_new_benchmarks(
                benchmark_name=args.benchmark,
                model_names=model_list,
                output_dir=args.output_dir,
                device=args.device,
                seed=args.seed,
                num_epochs=args.epochs,
                batch_size=args.batch_size,
                lora_rank=args.lora_rank,
                include_zero=args.include_zero,
            )
            # Convert dataclass results to dictionaries for JSON serialization
            # memory_ablation returns List[MemoryAblationResult] dataclass objects
            if args.benchmark == 'memory_ablation' and isinstance(benchmark_results, list):
                all_results[args.benchmark] = [asdict(r) for r in benchmark_results]
            else:
                all_results[args.benchmark] = benchmark_results
        except Exception as e:
            print(f"Error running {args.benchmark} benchmark: {e}")
            import traceback
            traceback.print_exc()
    
    # Run inference benchmarks
    if run_inference or specific_inference:
        run_speed = args.speed or (run_inference and not specific_inference)
        run_memory = args.memory or (run_inference and not specific_inference)
        run_quant = args.quantization
        
        if use_multi_model:
            all_results['inference'] = run_multi_model_inference_benchmarks(
                model_names=model_list,
                output_dir=args.output_dir,
                device=args.device,
                seed=args.seed,
                run_speed=run_speed,
                run_memory=run_memory,
                run_quantization=run_quant,
                num_runs=args.num_runs,
            )
        else:
            model_name = resolve_model_name(model_list[0])
            all_results['inference'] = run_inference_benchmarks(
                model_name=model_name,
                output_dir=args.output_dir,
                device=args.device,
                seed=args.seed,
                run_speed=run_speed,
                run_memory=run_memory,
                run_quantization=run_quant,
                num_runs=args.num_runs,
            )
    
    # Run downstream benchmarks
    if run_downstream or specific_downstream:
        run_prom = args.promoter or (run_downstream and not specific_downstream)
        run_enh = args.enhancer or (run_downstream and not specific_downstream)
        run_tf = args.tf_binding or (run_downstream and not specific_downstream)
        run_var = args.variant or (run_downstream and not specific_downstream)
        run_class = args.classification or (run_downstream and not specific_downstream)
        
        # For downstream, run with each model
        if use_multi_model:
            all_results['downstream'] = {}
            for model_name in model_list:
                full_model_name = resolve_model_name(model_name)
                model_key = model_name if model_name in MODEL_ALIASES else 'custom'
                model_output_dir = f"{args.output_dir}/{model_key}"
                Path(model_output_dir).mkdir(parents=True, exist_ok=True)
                
                all_results['downstream'][model_key] = run_downstream_benchmarks(
                    model_name=full_model_name,
                    output_dir=model_output_dir,
                    device=args.device,
                    seed=args.seed,
                    num_epochs=args.epochs,
                    batch_size=args.batch_size,
                    lora_rank=args.lora_rank,
                    run_promoter=run_prom,
                    run_enhancer=run_enh,
                    run_tf_binding=run_tf,
                    run_variant=run_var,
                    run_classification=run_class,
                )
        else:
            model_name = resolve_model_name(model_list[0])
            all_results['downstream'] = run_downstream_benchmarks(
                model_name=model_name,
                output_dir=args.output_dir,
                device=args.device,
                seed=args.seed,
                num_epochs=args.epochs,
                batch_size=args.batch_size,
                lora_rank=args.lora_rank,
                run_promoter=run_prom,
                run_enhancer=run_enh,
                run_tf_binding=run_tf,
                run_variant=run_var,
                run_classification=run_class,
            )
    
    total_time = time.time() - start_time
    all_results['total_time_seconds'] = total_time
    
    # Save results - use benchmark-specific filename for individual benchmarks
    if run_new_benchmark and args.benchmark:
        # Individual benchmark - save to benchmark-specific file, skip generic report/figures
        # Use standardized filename: {canonical_name}.json (not {name}_results.json)
        canonical_name = args.benchmark
        results_path = output_path / f"{canonical_name}.json"
        with open(results_path, 'w') as f:
            json.dump(all_results, f, indent=2, default=str)
        print(f"\nResults saved to {results_path}")
        
        # Generate benchmark-specific figures only
        try:
            from .utils.publication_plots import generate_benchmark_specific_figures
            figure_paths = generate_benchmark_specific_figures(
                benchmark_name=canonical_name,
                results=all_results,
                output_dir=args.output_dir,
            )
            if figure_paths:
                print(f"Figures saved: {len(figure_paths)} files")
                for path in figure_paths:
                    print(f"  - {path}")
        except ImportError:
            print("Note: Could not import figure generation functions")
        except Exception as e:
            print(f"Warning: Could not generate figures: {e}")
    else:
        # Core benchmarks or --all - save to summary.json and generate full report
        results_path = output_path / "summary.json"
        with open(results_path, 'w') as f:
            json.dump(all_results, f, indent=2, default=str)
        print(f"\nAll results saved to {results_path}")
        
        # Generate summary report with all figures
        generate_summary_report(all_results, args.output_dir)
    
    print("\n" + "=" * 70)
    print("BENCHMARKS COMPLETED!")
    print(f"Total time: {total_time / 60:.1f} minutes")
    print("=" * 70)


if __name__ == "__main__":
    main()
