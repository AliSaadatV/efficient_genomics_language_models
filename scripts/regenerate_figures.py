#!/usr/bin/env python
"""
Standalone script to regenerate figures from existing benchmark results.

This script regenerates all figures from existing JSON/CSV results files
without re-running any benchmarks. Useful for:
- Regenerating figures after modifying plot styles
- Creating figures with different settings
- Batch figure generation

Usage:
    # Regenerate all figures
    python scripts/regenerate_figures.py
    
    # Regenerate specific folder
    python scripts/regenerate_figures.py --folder inference_perplexity_bs16
    
    # List available folders
    python scripts/regenerate_figures.py --list
    
    # Custom results directory
    python scripts/regenerate_figures.py --results-dir /path/to/results
    
    # Generate only PNG (no PDF)
    python scripts/regenerate_figures.py --formats png
"""

import argparse
import json
import sys
from pathlib import Path

# Note: Install package with `pip install -e .` from repo root

from benchmarks.utils.publication_plots import (
    generate_benchmark_specific_figures,
    generate_perplexity_figures,
    generate_training_time_figures,
    generate_training_memory_figures,
    generate_lora_ablation_figures,
    generate_quantization_metrics_figures,
    generate_downstream_baseline_figures,
    generate_downstream_lora_figures,
    generate_memory_ablation_figures,
    generate_inference_scaling_figures,
    generate_quantization_embedding_figures,
    generate_combined_memory_time_ablation_figures,
)


# Mapping of folder names to benchmark types and JSON file patterns
# Includes both standardized names and legacy names for backward compatibility
FOLDER_CONFIG = {
    # Standardized names (preferred)
    'inference_perplexity_bs16': {
        'benchmark_type': 'perplexity',
        'json_files': ['perplexity.json', 'perplexity_results.json', 'perplexity_benchmark_results.json'],
    },
    'inference_throughput_bs16_seq256-2048': {
        'benchmark_type': 'inference_scaling',
        'json_files': ['throughput.json', 'all_results.json'],
        'has_subfolders': True,  # Per-model subfolders
    },
    'inference_quantization_bs16': {
        'benchmark_type': 'quantization',
        'json_files': ['quantization.json', 'quantization_metrics_results.json'],
    },
    'inference_quantization_embedding_bs16': {
        'benchmark_type': 'quantization_embedding',
        'json_files': ['summary.json', 'benchmark_summary.json'],
        'has_subfolders': True,  # Per-model subfolders with quantization data
    },
    'training_memory_ablation_bs16_seq1000': {
        'benchmark_type': 'memory_ablation',
        'json_files': ['memory_ablation.json', 'memory_ablation_results.json'],
    },
    'training_time_bs16_seq1000': {
        'benchmark_type': 'training_time',
        'json_files': ['training_time.json', 'training_time_results.json'],
    },
    'training_memory_progressive_bs16_seq1000': {
        'benchmark_type': 'memory_progressive',
        'json_files': ['memory_progressive.json', 'training_memory_all.json', 'training_memory_results.json'],
    },
    'finetuning_comparison_bs16': {
        'benchmark_type': 'efficiency_comparison',
        'json_files': ['efficiency_comparison.json', 'downstream_baseline_results.json'],
    },
    'finetuning_tasks_bs16_r16': {
        'benchmark_type': 'downstream_lora',
        'json_files': ['tasks.json', 'downstream_results.json'],
        'has_subfolders': True,
    },
    'finetuning_lora_sweep_bs16': {
        'benchmark_type': 'lora_sweep',
        'json_files': ['lora_sweep.json', 'lora_ablation_results.json'],
    },
    
    # Legacy names (backward compatibility)
    'inference_speed_memory_bs16_seq256-2048': {
        'benchmark_type': 'inference_scaling',
        'json_files': ['all_results.json'],
        'has_subfolders': True,
    },
    'training_mem_ablation_bs16_seq1000': {
        'benchmark_type': 'memory_ablation',
        'json_files': ['memory_ablation_results.json'],
    },
    'training_memory_bs16_seq1000': {
        'benchmark_type': 'memory_progressive',
        'json_files': ['training_memory_all.json', 'training_memory_results.json'],
    },
    'finetuning_downstream_baseline_bs16': {
        'benchmark_type': 'efficiency_comparison',
        'json_files': ['downstream_baseline_results.json'],
    },
    'finetuning_downstream_bs16_lora16': {
        'benchmark_type': 'downstream_lora',
        'json_files': ['all_results.json'],
    },
    'finetuning_lora_ablation_bs16': {
        'benchmark_type': 'lora_sweep',
        'json_files': ['lora_sweep.json', 'lora_ablation_results.json'],
    },
}


def list_folders(results_dir: Path) -> None:
    """List available result folders."""
    print("\nAvailable result folders:")
    print("-" * 60)
    
    for folder_name, config in FOLDER_CONFIG.items():
        folder_path = results_dir / folder_name
        if folder_path.exists():
            status = "exists"
            # Check for figures
            figures_dir = folder_path / 'figures'
            if figures_dir.exists():
                num_figures = len(list(figures_dir.glob('*.png')))
                status = f"exists ({num_figures} figures)"
        else:
            status = "not found"
        
        benchmark_type = config['benchmark_type']
        print(f"  {folder_name:45} [{benchmark_type:20}] - {status}")
    
    print("\n")


def find_json_file(folder_path: Path, json_patterns: list) -> Path:
    """Find the JSON file matching the patterns in the folder."""
    for pattern in json_patterns:
        json_path = folder_path / pattern
        if json_path.exists():
            return json_path
    return None


def regenerate_folder_figures(
    folder_name: str,
    results_dir: Path,
    formats: list = ['png', 'pdf'],
) -> list:
    """Regenerate figures for a specific folder."""
    config = FOLDER_CONFIG.get(folder_name)
    if not config:
        print(f"Warning: Unknown folder '{folder_name}'")
        return []
    
    folder_path = results_dir / folder_name
    if not folder_path.exists():
        print(f"Warning: Folder not found: {folder_path}")
        return []
    
    benchmark_type = config['benchmark_type']
    json_patterns = config.get('json_files', [])
    has_subfolders = config.get('has_subfolders', False)
    
    print(f"\n{'='*60}")
    print(f"Regenerating figures for: {folder_name}")
    print(f"Benchmark type: {benchmark_type}")
    print(f"{'='*60}")
    
    saved_paths = []
    
    # Special handling for inference_scaling which needs the folder path, not JSON
    if benchmark_type == 'inference_scaling':
        try:
            paths = generate_inference_scaling_figures(folder_path, folder_path, formats)
            saved_paths.extend(paths)
        except Exception as e:
            print(f"Error generating inference scaling figures: {e}")
        return saved_paths
    
    # Special handling for quantization_embedding which generates quantization tradeoff figures
    if benchmark_type == 'quantization_embedding':
        try:
            paths = generate_quantization_embedding_figures(folder_path, folder_path, formats)
            saved_paths.extend(paths)
        except Exception as e:
            print(f"Error generating quantization embedding figures: {e}")
        return saved_paths
    
    # Find and load JSON file
    json_path = find_json_file(folder_path, json_patterns)
    if not json_path:
        print(f"Warning: No JSON file found matching patterns: {json_patterns}")
        return []
    
    print(f"Loading results from: {json_path}")
    
    try:
        with open(json_path) as f:
            results = json.load(f)
    except Exception as e:
        print(f"Error loading JSON file: {e}")
        return []
    
    # Generate figures using the appropriate generator
    try:
        paths = generate_benchmark_specific_figures(
            benchmark_type, results, folder_path, formats
        )
        saved_paths.extend(paths)
    except Exception as e:
        print(f"Error generating figures: {e}")
    
    return saved_paths


def regenerate_combined_memory_time_ablation(
    results_dir: Path,
    formats: list = ['png', 'pdf'],
) -> list:
    """
    Generate combined memory and time ablation figure from memory_ablation and memory_progressive data.
    
    This merges data from training_memory_ablation_bs16_seq1000 and training_memory_progressive_bs16_seq1000
    to create a unified visualization. Also supports legacy directory names for backward compatibility.
    """
    # Try standardized names first, then fall back to legacy names
    memory_ablation_dirs = [
        results_dir / 'training_memory_ablation_bs16_seq1000',  # Standardized
        results_dir / 'training_mem_ablation_bs16_seq1000',     # Legacy
    ]
    memory_progressive_dirs = [
        results_dir / 'training_memory_progressive_bs16_seq1000',  # Standardized
        results_dir / 'training_memory_bs16_seq1000',              # Legacy
    ]
    
    # Find existing directories
    mem_ablation_dir = next((d for d in memory_ablation_dirs if d.exists()), None)
    training_memory_dir = next((d for d in memory_progressive_dirs if d.exists()), None)
    
    # Need at least one of the directories
    if not mem_ablation_dir and not training_memory_dir:
        print("  Skipping combined memory/time ablation (no data directories found)")
        return []
    
    print(f"\n{'='*60}")
    print("Generating combined memory/time ablation figure")
    print(f"{'='*60}")
    
    # Load memory_ablation results
    mem_ablation_results = {}
    if mem_ablation_dir:
        # Try standardized filename first, then legacy
        for json_name in ['memory_ablation.json', 'memory_ablation_results.json']:
            mem_ablation_file = mem_ablation_dir / json_name
            if mem_ablation_file.exists():
                try:
                    with open(mem_ablation_file) as f:
                        mem_ablation_results = json.load(f)
                    print(f"Loaded: {mem_ablation_file}")
                    break
                except Exception as e:
                    print(f"Warning: Could not load {mem_ablation_file}: {e}")
    
    # Load memory_progressive results
    training_memory_results = {}
    if training_memory_dir:
        for json_name in ['memory_progressive.json', 'training_memory_all.json', 'training_memory_results.json']:
            training_memory_file = training_memory_dir / json_name
            if training_memory_file.exists():
                try:
                    with open(training_memory_file) as f:
                        training_memory_results = json.load(f)
                    print(f"Loaded: {training_memory_file}")
                    break
                except Exception as e:
                    print(f"Warning: Could not load {training_memory_file}: {e}")
    
    if not mem_ablation_results and not training_memory_results:
        print("  No data loaded for combined analysis")
        return []
    
    # Generate combined figures (output to memory_ablation directory if available, else memory_progressive)
    output_dir = mem_ablation_dir if mem_ablation_dir else training_memory_dir
    try:
        paths = generate_combined_memory_time_ablation_figures(
            mem_ablation_results, training_memory_results, output_dir, formats
        )
        return paths
    except Exception as e:
        print(f"Error generating combined memory/time ablation figures: {e}")
        return []


def regenerate_all_figures(
    results_dir: Path,
    formats: list = ['png', 'pdf'],
) -> dict:
    """Regenerate figures for all available folders."""
    all_saved = {}
    
    for folder_name in FOLDER_CONFIG.keys():
        folder_path = results_dir / folder_name
        if folder_path.exists():
            paths = regenerate_folder_figures(folder_name, results_dir, formats)
            all_saved[folder_name] = paths
        else:
            print(f"Skipping {folder_name} (not found)")
    
    # Generate combined memory/time ablation figure
    combined_paths = regenerate_combined_memory_time_ablation(results_dir, formats)
    if combined_paths:
        all_saved['combined_memory_time_ablation'] = combined_paths
    
    return all_saved


def main():
    parser = argparse.ArgumentParser(
        description="Regenerate figures from existing benchmark results",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    
    parser.add_argument(
        '--results-dir',
        type=Path,
        default=Path(__file__).parent.parent / 'results',
        help='Directory containing benchmark results (default: results/)'
    )
    
    parser.add_argument(
        '--folder',
        type=str,
        help='Regenerate figures for a specific folder only'
    )
    
    parser.add_argument(
        '--list',
        action='store_true',
        help='List available result folders'
    )
    
    parser.add_argument(
        '--formats',
        nargs='+',
        default=['png', 'pdf'],
        choices=['png', 'pdf', 'svg', 'eps'],
        help='Output formats (default: png pdf)'
    )
    
    parser.add_argument(
        '-v', '--verbose',
        action='store_true',
        help='Verbose output'
    )
    
    args = parser.parse_args()
    
    results_dir = args.results_dir.resolve()
    
    if not results_dir.exists():
        print(f"Error: Results directory not found: {results_dir}")
        sys.exit(1)
    
    print(f"Results directory: {results_dir}")
    
    if args.list:
        list_folders(results_dir)
        return
    
    if args.folder:
        # Regenerate specific folder
        saved_paths = regenerate_folder_figures(
            args.folder, results_dir, args.formats
        )
        print(f"\nSaved {len(saved_paths)} figures")
        if args.verbose:
            for path in saved_paths:
                print(f"  - {path}")
    else:
        # Regenerate all folders
        all_saved = regenerate_all_figures(results_dir, args.formats)
        
        print("\n" + "="*60)
        print("Summary")
        print("="*60)
        
        total = 0
        for folder_name, paths in all_saved.items():
            count = len(paths)
            total += count
            status = f"{count} figures" if count > 0 else "no figures generated"
            print(f"  {folder_name}: {status}")
        
        print(f"\nTotal: {total} figures generated")


if __name__ == '__main__':
    main()
