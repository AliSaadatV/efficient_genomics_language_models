#!/usr/bin/env python
"""
Aggregate benchmark results from existing result directories into a unified all_results.json.

This script scans result directories (genalm-*, nt-*), loads individual benchmark JSON files,
combines them into a single all_results.json file, and generates:
- benchmark_report.md: Markdown summary report
- figures/: Publication-ready figures (PNG and PDF)

Usage:
    # Aggregate results and generate report + figures
    python -m benchmarks.aggregate_results
    
    # Specify custom directories
    python -m benchmarks.aggregate_results --results-dir results/ --output-dir results/
    
    # Skip figure generation
    python -m benchmarks.aggregate_results --no-figures
    
    # Skip report generation
    python -m benchmarks.aggregate_results --no-report
"""

import argparse
import json
import glob
import os
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional

import torch


# Model aliases mapping (same as in run_all_experiments.py)
MODEL_ALIASES = {
    'genalm-110m': 'AIRI-Institute/gena-lm-bert-base-t2t-multi',
    'genalm-336m': 'AIRI-Institute/gena-lm-bert-large-t2t',
    'nt-500m': 'InstaDeepAI/nucleotide-transformer-500m-human-ref',
    'nt-2.5b': 'InstaDeepAI/nucleotide-transformer-2.5b-multi-species',
}

# Display names for models
MODEL_DISPLAY_NAMES = {
    'genalm-110m': 'GENA-LM 110M',
    'genalm-336m': 'GENA-LM 336M',
    'nt-500m': 'NT 500M',
    'nt-2.5b': 'NT 2.5B',
}


def get_model_display_name(model_key: str) -> str:
    """Get display name for a model key."""
    return MODEL_DISPLAY_NAMES.get(model_key, model_key.capitalize())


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


def scan_result_directories(results_dir: str) -> List[str]:
    """
    Find all model directories matching genalm* or nt* patterns.
    
    Args:
        results_dir: Base results directory path.
        
    Returns:
        List of model directory names (e.g., ['genalm-110m', 'genalm-336m', 'nt-500m', 'nt-2.5b']).
    """
    results_path = Path(results_dir)
    model_dirs = []
    
    # Find genalm* directories
    genalm_dirs = sorted(results_path.glob('genalm*'))
    model_dirs.extend([d.name for d in genalm_dirs if d.is_dir()])
    
    # Find nt* directories
    nt_dirs = sorted(results_path.glob('nt*'))
    model_dirs.extend([d.name for d in nt_dirs if d.is_dir()])
    
    return model_dirs


def load_json_file(file_path: Path) -> Optional[Dict[str, Any]]:
    """Load a JSON file, returning None if not found."""
    if file_path.exists():
        with open(file_path, 'r') as f:
            return json.load(f)
    return None


def load_inference_results(model_dir: Path) -> Dict[str, Any]:
    """
    Load speed, memory, and quantization benchmark results from inference/ directory.
    
    Args:
        model_dir: Path to model directory (e.g., results/genalm-110m/).
        
    Returns:
        Dictionary with 'speed', 'memory', 'quantization' keys containing benchmark data.
    """
    inference_dir = model_dir / 'inference'
    results = {}
    
    def try_load(*paths):
        """Try loading from multiple paths, return first successful."""
        for path in paths:
            data = load_json_file(inference_dir / path)
            if data:
                return data
        return None
    
    # Load speed benchmark (standardized then legacy)
    speed_data = try_load('speed.json', 'speed_benchmark_results.json')
    if speed_data:
        results['speed'] = speed_data
    
    # Load memory benchmark (standardized then legacy)
    memory_data = try_load('memory.json', 'memory_benchmark_results.json')
    if memory_data:
        results['memory'] = memory_data
    
    # Load quantization benchmark (standardized then legacy)
    quant_data = try_load('quantization.json', 'quantization_benchmark_results.json')
    if quant_data:
        results['quantization'] = quant_data
    
    return results


def load_downstream_results(model_dir: Path) -> Dict[str, Any]:
    """
    Load all downstream task results from downstream/ directory.
    
    Args:
        model_dir: Path to model directory (e.g., results/genalm-110m/).
        
    Returns:
        Dictionary with task names as keys (e.g., 'promoter', 'enhancer', etc.).
    """
    downstream_dir = model_dir / 'downstream'
    results = {}
    
    if not downstream_dir.exists():
        return results
    
    # Mapping from task keys to file names (standardized first, then legacy)
    task_files = {
        'promoter': ['promoter.json', 'promoter_prediction_results.json'],
        'enhancer': ['enhancer.json', 'enhancer_prediction_results.json'],
        'tf_binding': ['tf_binding.json', 'tf_binding_prediction_results.json'],
        'variant': ['variant_effect.json', 'variant_effect_prediction_results.json'],
        'classification': ['classification.json', 'sequence_classification_results.json'],
    }
    
    for task_key, filenames in task_files.items():
        for filename in filenames:
            file_path = downstream_dir / filename
            task_data = load_json_file(file_path)
            if task_data:
                results[task_key] = task_data
                break  # Found the file, move to next task
    
    return results


def load_downstream_comparison_results(results_dir: Path) -> Optional[Dict[str, Any]]:
    """
    Load downstream baseline comparison results.
    
    Args:
        results_dir: Base results directory.
        
    Returns:
        Dictionary with downstream comparison results or None.
    """
    # Check for downstream_comparison directory
    comparison_dir = results_dir / 'downstream_comparison'
    
    if not comparison_dir.exists():
        # Also check for downstream_baseline directory
        comparison_dir = results_dir / 'downstream_baseline'
    
    if not comparison_dir.exists():
        return None
    
    # Load aggregated results
    all_results_file = comparison_dir / 'downstream_comparison_all.json'
    if all_results_file.exists():
        return load_json_file(all_results_file)
    
    # Otherwise, load individual result files
    results = {'results': {}, 'summaries': []}
    
    for json_file in comparison_dir.glob('downstream_comparison_*.json'):
        if json_file.name == 'downstream_comparison_all.json':
            continue
        
        data = load_json_file(json_file)
        if data:
            # Extract model and task from filename
            parts = json_file.stem.replace('downstream_comparison_', '').split('_')
            if len(parts) >= 2:
                model = parts[0]
                task = parts[1]
                
                if model not in results['results']:
                    results['results'][model] = {}
                
                results['results'][model][task] = data
                
                if 'summary' in data:
                    results['summaries'].append(data['summary'])
    
    return results if results['results'] else None


def load_training_memory_results(results_dir: Path) -> Optional[Dict[str, Any]]:
    """
    Load training memory benchmark results.
    
    Args:
        results_dir: Base results directory.
        
    Returns:
        Dictionary with training memory results or None.
    """
    memory_dir = results_dir / 'training_memory'
    
    if not memory_dir.exists():
        return None
    
    # Load aggregated results
    all_results_file = memory_dir / 'training_memory_all.json'
    if all_results_file.exists():
        return load_json_file(all_results_file)
    
    # Otherwise, load individual result files
    results = {'models': [], 'results': {}}
    
    for json_file in memory_dir.glob('training_memory_*.json'):
        if json_file.name == 'training_memory_all.json':
            continue
        
        data = load_json_file(json_file)
        if data:
            model = json_file.stem.replace('training_memory_', '')
            results['models'].append(model)
            results['results'][model] = data
    
    return results if results['models'] else None


def build_baseline_comparison(
    all_inference: Dict[str, Dict[str, Any]]
) -> Dict[str, Any]:
    """
    Build the baseline_comparison structure from individual model inference results.
    
    This extracts the baseline_comparison section from each model's speed and memory
    benchmarks and combines them into the multi-model format expected by plotting functions.
    
    Args:
        all_inference: Dictionary mapping model keys to their inference results.
        
    Returns:
        baseline_comparison dictionary in multi-model format.
    """
    comparisons = {}
    
    for model_key, inference in all_inference.items():
        speed_data = inference.get('speed', {})
        memory_data = inference.get('memory', {})
        
        speed_benchmarks = speed_data.get('benchmarks', {})
        memory_benchmarks = memory_data.get('benchmarks', {})
        
        speed_baseline = speed_benchmarks.get('baseline_comparison', {})
        memory_baseline = memory_benchmarks.get('baseline_comparison', {})
        
        # Extract metrics for 'main' comparison
        main_metrics = {}
        
        # Speed metrics
        if speed_baseline:
            original = speed_baseline.get('original', {})
            efficient = speed_baseline.get('efficient', {})
            
            main_metrics['original_throughput_seq_per_sec'] = original.get('throughput_seq_per_sec', 0)
            main_metrics['efficient_throughput_seq_per_sec'] = efficient.get('throughput_seq_per_sec', 0)
            main_metrics['original_latency_ms_per_seq'] = original.get('latency_ms_per_seq', 0)
            main_metrics['efficient_latency_ms_per_seq'] = efficient.get('latency_ms_per_seq', 0)
            main_metrics['speedup_factor'] = speed_baseline.get('speedup', 1.0)
            main_metrics['latency_reduction_percent'] = speed_baseline.get('latency_reduction_percent', 0)
            main_metrics['original_std_latency_ms'] = original.get('std_latency_ms', 0)
            main_metrics['efficient_std_latency_ms'] = efficient.get('std_latency_ms', 0)
        
        # Memory metrics
        mem_reduction = 1.0
        if memory_baseline:
            original = memory_baseline.get('original', {})
            efficient = memory_baseline.get('efficient', {})
            
            main_metrics['original_peak_memory_gb'] = original.get('peak_memory_gb', 0)
            main_metrics['efficient_peak_memory_gb'] = efficient.get('peak_memory_gb', 0)
            main_metrics['memory_reduction_factor'] = memory_baseline.get('memory_reduction_factor', 1.0)
            main_metrics['memory_saved_gb'] = memory_baseline.get('memory_saved_gb', 0)
            mem_reduction = memory_baseline.get('memory_reduction_factor', 1.0)
        
        # Build memory sequence length lookup
        mem_seq_data = {}
        for entry in memory_benchmarks.get('sequence_lengths', []):
            seq_len = entry.get('seq_length', 0)
            mem_seq_data[seq_len] = entry
        
        # Build memory batch size lookup
        mem_batch_data = {}
        for entry in memory_benchmarks.get('batch_sizes', []):
            batch_size = entry.get('batch_size', 0)
            mem_batch_data[batch_size] = entry
        
        # Build sequence length scaling data with memory metrics
        seq_scaling = []
        speedup_factor = main_metrics.get('speedup_factor', 1.0)
        for entry in speed_benchmarks.get('sequence_lengths', []):
            seq_len = entry.get('seq_length', 0)
            eff_throughput = entry.get('throughput_seq_per_sec', 0)
            
            scaling_entry = {
                'seq_length': seq_len,
                'efficient_throughput_seq_per_sec': eff_throughput,
                'original_throughput_seq_per_sec': eff_throughput / speedup_factor if speedup_factor > 0 else 0,
                'speedup_factor': speedup_factor,
            }
            
            # Add memory metrics if available
            if seq_len in mem_seq_data:
                mem_entry = mem_seq_data[seq_len]
                eff_mem = mem_entry.get('peak_memory_gb', 0)
                scaling_entry['efficient_peak_memory_gb'] = eff_mem
                scaling_entry['original_peak_memory_gb'] = eff_mem * mem_reduction if mem_reduction > 0 else 0
                scaling_entry['memory_reduction_factor'] = mem_reduction
            
            seq_scaling.append(scaling_entry)
        
        # Build batch size scaling data with memory metrics
        batch_scaling = []
        for entry in speed_benchmarks.get('batch_sizes', []):
            batch_size = entry.get('batch_size', 0)
            eff_throughput = entry.get('throughput_seq_per_sec', 0)
            
            scaling_entry = {
                'batch_size': batch_size,
                'efficient_throughput_seq_per_sec': eff_throughput,
                'original_throughput_seq_per_sec': eff_throughput / speedup_factor if speedup_factor > 0 else 0,
                'speedup_factor': speedup_factor,
            }
            
            # Add memory metrics if available
            if batch_size in mem_batch_data:
                mem_entry = mem_batch_data[batch_size]
                eff_mem = mem_entry.get('peak_memory_gb', 0)
                scaling_entry['efficient_peak_memory_gb'] = eff_mem
                scaling_entry['original_peak_memory_gb'] = eff_mem * mem_reduction if mem_reduction > 0 else 0
                scaling_entry['memory_reduction_factor'] = mem_reduction
            
            batch_scaling.append(scaling_entry)
        
        comparisons[model_key] = {
            'main': main_metrics,
            'sequence_length_scaling': seq_scaling,
            'batch_size_scaling': batch_scaling,
        }
    
    return {'comparisons': comparisons}


def aggregate_all_results(results_dir: str) -> Dict[str, Any]:
    """
    Aggregate all benchmark results from result directories into unified structure.
    
    Args:
        results_dir: Base results directory path.
        
    Returns:
        Unified all_results dictionary.
    """
    results_path = Path(results_dir)
    
    # Scan for model directories
    model_dirs = scan_result_directories(results_dir)
    
    if not model_dirs:
        raise ValueError(f"No model directories found in {results_dir}")
    
    print(f"Found {len(model_dirs)} model directories: {', '.join(model_dirs)}")
    
    # Load results for each model
    all_inference = {}
    all_downstream = {}
    
    for model_key in model_dirs:
        model_path = results_path / model_key
        print(f"\nLoading results for {model_key}...")
        
        # Load inference results
        inference = load_inference_results(model_path)
        if inference:
            # Get model name from the data
            model_name = None
            for bench_type in ['speed', 'memory', 'quantization']:
                if bench_type in inference:
                    model_name = inference[bench_type].get('model_name')
                    if model_name:
                        break
            
            all_inference[model_key] = {
                'model_name': model_name or MODEL_ALIASES.get(model_key, model_key),
                'model_alias': model_key,
                'benchmarks': inference,
            }
            print(f"  - Loaded inference results: {list(inference.keys())}")
        
        # Load downstream results
        downstream = load_downstream_results(model_path)
        if downstream:
            all_downstream[model_key] = downstream
            print(f"  - Loaded downstream results: {list(downstream.keys())}")
        else:
            print(f"  - No downstream results found")
    
    # Build baseline comparison
    baseline_comparison = build_baseline_comparison({
        k: v['benchmarks'] for k, v in all_inference.items()
    })
    
    # Load downstream comparison results
    downstream_comparison = load_downstream_comparison_results(results_path)
    if downstream_comparison:
        print(f"\n  - Loaded downstream baseline comparison results")
    
    # Load training memory results
    training_memory = load_training_memory_results(results_path)
    if training_memory:
        print(f"\n  - Loaded training memory benchmark results")
    
    # Build unified results structure
    all_results = {
        'system_info': get_system_info(),
        'models': model_dirs,
        'multi_model': True,
        'baseline_comparison': baseline_comparison,
        'inference': all_inference,
        'downstream': all_downstream if all_downstream else None,
        'downstream_comparison': downstream_comparison,
        'training_memory': training_memory,
    }
    
    # Remove None values
    all_results = {k: v for k, v in all_results.items() if v is not None}
    
    return all_results


def generate_summary_report(
    all_results: Dict[str, Any],
    output_dir: str,
) -> str:
    """
    Generate a markdown summary report with efficiency gains tables.
    
    This is adapted from run_all_experiments.py's generate_summary_report function.
    """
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
            full_name = MODEL_ALIASES.get(model, model)
            lines.append(f"- **{get_model_display_name(model)}**: `{full_name}`")
        lines.append("")
    
    # Baseline comparison (Efficient vs Original)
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
    
    # Inference benchmarks
    if 'inference' in all_results:
        inference = all_results['inference']
        
        lines.extend([
            "## Inference Benchmarks (Per Model)",
            "",
        ])
        
        for model_key, model_inf in inference.items():
            if isinstance(model_inf, dict) and 'benchmarks' in model_inf:
                lines.append(f"### {get_model_display_name(model_key)} Model")
                lines.append("")
                
                benchmarks = model_inf.get('benchmarks', {})
                
                # Speed benchmark summary
                if 'speed' in benchmarks:
                    speed = benchmarks['speed'].get('benchmarks', benchmarks['speed'])
                    if 'baseline_comparison' in speed:
                        bc = speed['baseline_comparison']
                        lines.extend([
                            "#### Speed Benchmark",
                            "",
                            f"- Original throughput: {bc.get('original', {}).get('throughput_seq_per_sec', 0):.1f} seq/s",
                            f"- Efficient throughput: {bc.get('efficient', {}).get('throughput_seq_per_sec', 0):.1f} seq/s",
                            f"- **Speedup: {bc.get('speedup', 1.0):.2f}x**",
                            "",
                        ])
                
                # Memory benchmark summary
                if 'memory' in benchmarks:
                    memory = benchmarks['memory'].get('benchmarks', benchmarks['memory'])
                    if 'baseline_comparison' in memory:
                        bc = memory['baseline_comparison']
                        lines.extend([
                            "#### Memory Benchmark",
                            "",
                            f"- Original peak memory: {bc.get('original', {}).get('peak_memory_gb', 0):.3f} GB",
                            f"- Efficient peak memory: {bc.get('efficient', {}).get('peak_memory_gb', 0):.3f} GB",
                            f"- **Memory reduction: {bc.get('memory_reduction_factor', 1.0):.2f}x**",
                            "",
                        ])
                
                # Quantization summary
                if 'quantization' in benchmarks:
                    quant = benchmarks['quantization']
                    if 'summary' in quant:
                        lines.extend([
                            "#### Quantization Impact",
                            "",
                            "| Mode | Memory (GB) | Memory Reduction | Speed Change | Cosine Similarity |",
                            "|------|-------------|------------------|--------------|-------------------|",
                        ])
                        for entry in quant['summary']:
                            lines.append(
                                f"| {entry.get('quantization') or 'none'} | "
                                f"{entry.get('peak_memory_gb', 0):.3f} | "
                                f"{entry.get('memory_reduction_vs_fp', 1.0):.2f}x | "
                                f"{entry.get('speed_change_vs_fp_percent', 0):+.1f}% | "
                                f"{entry.get('embedding_cosine_similarity', 1.0):.4f} |"
                            )
                        lines.append("")
    
    # Downstream benchmarks
    if 'downstream' in all_results:
        downstream = all_results['downstream']
        
        lines.extend([
            "## Downstream Task Benchmarks",
            "",
        ])
        
        for model_key, model_ds in downstream.items():
            if isinstance(model_ds, dict):
                lines.append(f"### {get_model_display_name(model_key)} Model")
                lines.append("")
                
                # Summary table
                lines.extend([
                    "| Task | Accuracy | F1 Score | AU-ROC | AU-PRC |",
                    "|------|----------|----------|--------|--------|",
                ])
                
                for task_name, task_results in model_ds.items():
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
    
    # Downstream Baseline Comparison (New section)
    if 'downstream_comparison' in all_results:
        ds_comp = all_results['downstream_comparison']
        lines.extend([
            "## Downstream Task Baseline Comparison",
            "",
            "This section compares the baseline HuggingFace model vs the efficient implementation on downstream tasks.",
            "",
        ])
        
        if 'summaries' in ds_comp and ds_comp['summaries']:
            lines.extend([
                "### Summary Table",
                "",
                "| Model | Task | Baseline F1 | Efficient F1 | F1 Diff | Speedup | Memory Reduction |",
                "|-------|------|-------------|--------------|---------|---------|------------------|",
            ])
            
            for summary in ds_comp['summaries']:
                model = summary.get('model_alias', 'N/A')
                task = summary.get('task', 'N/A')
                base_f1 = summary.get('baseline_f1', 0)
                eff_f1 = summary.get('efficient_f1', 0)
                f1_diff = summary.get('f1_diff', 0)
                speedup = summary.get('training_speedup', 1.0)
                mem_red = summary.get('memory_reduction', 1.0)
                
                base_f1_str = f"{base_f1:.4f}" if base_f1 else "N/A"
                eff_f1_str = f"{eff_f1:.4f}" if eff_f1 else "N/A"
                f1_diff_str = f"{f1_diff:+.4f}" if f1_diff is not None else "N/A"
                
                lines.append(
                    f"| {model} | {task} | {base_f1_str} | {eff_f1_str} | {f1_diff_str} | "
                    f"**{speedup:.2f}x** | **{mem_red:.2f}x** |"
                )
            lines.append("")
    
    # Training Memory Benchmark (New section)
    if 'training_memory' in all_results:
        mem_results = all_results['training_memory']
        lines.extend([
            "## Training Memory with Progressive Optimizations",
            "",
            "Memory usage during training with incremental optimization techniques.",
            "",
        ])
        
        if 'results' in mem_results:
            for model, model_results in mem_results['results'].items():
                lines.append(f"### {get_model_display_name(model)}")
                lines.append("")
                lines.extend([
                    "| Configuration | Peak Memory (GB) | Reduction |",
                    "|---------------|------------------|-----------|",
                ])
                
                if isinstance(model_results, dict):
                    for batch_size, configs in model_results.items():
                        baseline_mem = None
                        for cfg in configs if isinstance(configs, list) else [configs]:
                            cfg_name = cfg.get('config_name', 'unknown')
                            peak_mem = cfg.get('peak_memory_gb', 0)
                            oom = cfg.get('oom_error', False)
                            
                            if cfg_name == 'baseline':
                                baseline_mem = peak_mem
                            
                            if oom:
                                lines.append(f"| {cfg_name} | OOM | - |")
                            else:
                                reduction = f"{baseline_mem/peak_mem:.2f}x" if baseline_mem and peak_mem > 0 else "-"
                                lines.append(f"| {cfg_name} | {peak_mem:.2f} | {reduction} |")
                
                lines.append("")
    
    # Write report
    report = "\n".join(lines)
    
    report_path = Path(output_dir) / "benchmark_report.md"
    with open(report_path, 'w') as f:
        f.write(report)
    
    print(f"\nReport saved to {report_path}")
    
    return report


def main():
    parser = argparse.ArgumentParser(
        description="Aggregate benchmark results from existing result directories",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Aggregate results and generate report + figures
    python -m benchmarks.aggregate_results
    
    # Specify custom directories
    python -m benchmarks.aggregate_results --results-dir results/ --output-dir results/
    
    # Skip figure generation
    python -m benchmarks.aggregate_results --no-figures
    
    # Skip report generation  
    python -m benchmarks.aggregate_results --no-report
        """
    )
    
    parser.add_argument(
        "--results-dir", "-r",
        type=str,
        default="results",
        help="Directory containing model result subdirectories (default: results/)"
    )
    
    parser.add_argument(
        "--output-dir", "-o",
        type=str,
        default=None,
        help="Output directory for all_results.json, report, and figures (default: same as results-dir)"
    )
    
    parser.add_argument(
        "--no-figures",
        action="store_true",
        help="Skip figure generation"
    )
    
    parser.add_argument(
        "--no-report",
        action="store_true",
        help="Skip report generation"
    )
    
    args = parser.parse_args()
    
    # Determine output directory
    output_dir = args.output_dir or args.results_dir
    
    print("=" * 70)
    print("AGGREGATING BENCHMARK RESULTS")
    print("=" * 70)
    print(f"Results directory: {args.results_dir}")
    print(f"Output directory: {output_dir}")
    print()
    
    # Aggregate results
    all_results = aggregate_all_results(args.results_dir)
    
    # Save summary.json (standardized name)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    results_file = output_path / "summary.json"
    with open(results_file, 'w') as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\nAll results saved to {results_file}")
    
    # Generate report
    if not args.no_report:
        print("\n" + "=" * 70)
        print("GENERATING BENCHMARK REPORT")
        print("=" * 70)
        generate_summary_report(all_results, output_dir)
    
    # Generate figures
    if not args.no_figures:
        print("\n" + "=" * 70)
        print("GENERATING PUBLICATION FIGURES")
        print("=" * 70)
        
        try:
            from .utils.publication_plots import generate_publication_figures
            saved_paths = generate_publication_figures(all_results, output_dir)
            if saved_paths:
                print(f"\nGenerated {len(saved_paths)} figure files:")
                for path in saved_paths:
                    print(f"  - {path}")
        except ImportError as e:
            print(f"Warning: Could not import publication_plots: {e}")
            print("Trying alternative import...")
            try:
                from benchmarks.utils.publication_plots import generate_publication_figures
                saved_paths = generate_publication_figures(all_results, output_dir)
                if saved_paths:
                    print(f"\nGenerated {len(saved_paths)} figure files:")
                    for path in saved_paths:
                        print(f"  - {path}")
            except Exception as e2:
                print(f"Error generating figures: {e2}")
    
    print("\n" + "=" * 70)
    print("AGGREGATION COMPLETE!")
    print("=" * 70)
    print(f"\nOutput files:")
    print(f"  - {results_file}")
    if not args.no_report:
        print(f"  - {output_path / 'benchmark_report.md'}")
    if not args.no_figures:
        print(f"  - {output_path / 'figures/'}")


if __name__ == "__main__":
    main()
