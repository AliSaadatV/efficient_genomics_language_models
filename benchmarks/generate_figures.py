#!/usr/bin/env python
"""
Standalone script to generate publication-ready figures from benchmark results.

This script regenerates all figures from an existing summary.json file
without running any benchmarks. Useful for:
- Regenerating figures after modifying plot styles
- Creating figures on a different machine
- Batch generating figures with different settings

Usage:
    # Generate figures from default results location
    python benchmarks/generate_figures.py
    
    # Specify custom results file
    python benchmarks/generate_figures.py --results path/to/summary.json
    
    # Generate only PNG (no PDF)
    python benchmarks/generate_figures.py --formats png
    
    # Custom output directory
    python benchmarks/generate_figures.py --output my_figures/
    
    # Generate specific figures only
    python benchmarks/generate_figures.py --figures main scaling quantization
"""

import argparse
import json
import sys
from pathlib import Path

# Note: Install package with `pip install -e .` from repo root
from benchmarks.utils.publication_plots import (
    check_matplotlib,
    setup_publication_style,
    plot_main_comparison,
    plot_sequence_length_scaling,
    plot_batch_size_scaling,
    plot_quantization_tradeoffs,
    plot_benchmark_dashboard,
    plot_downstream_results,
    plot_training_curves,
    plot_memory_ablation,
    plot_training_time_comparison,
    save_figure,
    generate_publication_figures,
    _normalize_results_for_plotting,
    COLORS,
    LINE_STYLES,
    BAR_STYLE,
    get_model_display_name,
    # Finetuning comparison functions
    plot_finetuning_performance_comparison,
    plot_finetuning_efficiency_summary,
    plot_finetuning_tradeoff_scatter,
    plot_finetuning_comprehensive_dashboard,
    plot_finetuning_scaling_analysis,
    generate_finetuning_figures,
)

# Import centralized model colors from plot_style
from plot_style import MODEL_COLORS, MODEL_ORDER


def plot_downstream_baseline_comparison(results, save_path=None, figsize=None):
    """
    Plot downstream task baseline comparison showing efficiency vs performance.
    
    Creates a 2x2 panel layout:
    - Top-left: F1 Score comparison (Baseline vs Efficient)
    - Top-right: Training Speedup
    - Bottom-left: Memory Reduction
    - Bottom-right: Parameter Reduction (with LoRA)
    
    Args:
        results: Benchmark results dictionary containing 'downstream_comparison' key.
        save_path: Path to save figure (without extension).
        figsize: Figure size tuple. If None, uses (14, 10).
        
    Returns:
        Matplotlib figure or None if no data available.
    """
    import matplotlib.pyplot as plt
    
    check_matplotlib()
    setup_publication_style()
    
    ds_comp = results.get('downstream_comparison', {})
    if not ds_comp or 'summaries' not in ds_comp:
        print("      No downstream comparison data available")
        return None
    
    summaries = ds_comp['summaries']
    if not summaries:
        print("      No downstream comparison summaries available")
        return None
    
    if figsize is None:
        figsize = (14, 10)
    
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    
    # Extract data
    labels = []
    baseline_f1 = []
    efficient_f1 = []
    baseline_auroc = []
    efficient_auroc = []
    speedups = []
    mem_reductions = []
    param_reductions = []
    
    for s in summaries:
        model = s.get('model_alias', '')
        task = s.get('task', '')
        # Use display name if available
        display_model = get_model_display_name(model) if model else model
        label = f"{display_model}\n{task}"
        labels.append(label)
        baseline_f1.append(s.get('baseline_f1', 0) or 0)
        efficient_f1.append(s.get('efficient_f1', 0) or 0)
        baseline_auroc.append(s.get('baseline_auroc', 0) or 0)
        efficient_auroc.append(s.get('efficient_auroc', 0) or 0)
        speedups.append(s.get('training_speedup', 1))
        mem_reductions.append(s.get('memory_reduction', 1))
        param_reductions.append(s.get('param_reduction_percent', 0))
    
    x = range(len(labels))
    width = 0.35
    num_items = len(labels)
    fontsize_labels = 8 if num_items > 4 else 9
    fontsize_annotations = 8 if num_items > 4 else 9
    
    # Panel 1: F1 Score comparison (grouped bar)
    ax = axes[0, 0]
    bars1 = ax.bar([i - width/2 for i in x], baseline_f1, width, 
                   label='Baseline (HF)', color=COLORS['original'], 
                   edgecolor=BAR_STYLE['edgecolor'], linewidth=BAR_STYLE['linewidth'],
                   alpha=BAR_STYLE['alpha'])
    bars2 = ax.bar([i + width/2 for i in x], efficient_f1, width, 
                   label='Efficient', color=COLORS['efficient'],
                   edgecolor=BAR_STYLE['edgecolor'], linewidth=BAR_STYLE['linewidth'],
                   alpha=BAR_STYLE['alpha'])
    ax.set_ylabel('F1 Score')
    ax.set_title('Task Performance (F1 Score)', fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=fontsize_labels)
    ax.legend(loc='upper right', framealpha=0.9)
    ax.set_ylim(0, 1.15)
    
    # Difference annotations removed for publication style
    
    # Panel 2: Training Speedup
    ax = axes[0, 1]
    bars = ax.bar(x, speedups, color=COLORS['accent'],
                  edgecolor=BAR_STYLE['edgecolor'], linewidth=BAR_STYLE['linewidth'],
                  alpha=BAR_STYLE['alpha'])
    ax.axhline(y=1, color='gray', linestyle=LINE_STYLES['baseline_ref'], alpha=0.5, 
               label='No improvement (1x)')
    ax.set_ylabel('Training Speedup (x)')
    ax.set_title('Training Speedup', fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=fontsize_labels)
    
    # Value labels removed for publication style
    
    # Set y-axis to start from 0
    max_speedup = max(speedups) if speedups else 2
    ax.set_ylim(0, max_speedup * 1.2)
    
    # Panel 3: Memory Reduction
    ax = axes[1, 0]
    bars = ax.bar(x, mem_reductions, color=COLORS['neutral'],
                  edgecolor=BAR_STYLE['edgecolor'], linewidth=BAR_STYLE['linewidth'],
                  alpha=BAR_STYLE['alpha'])
    ax.axhline(y=1, color='gray', linestyle=LINE_STYLES['baseline_ref'], alpha=0.5,
               label='No reduction (1x)')
    ax.set_ylabel('Memory Reduction (x)')
    ax.set_title('Peak Memory Reduction', fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=fontsize_labels)
    
    # Value labels removed for publication style
    
    max_mem = max(mem_reductions) if mem_reductions else 2
    ax.set_ylim(0, max_mem * 1.2)
    
    # Panel 4: Parameter Reduction (LoRA)
    ax = axes[1, 1]
    bars = ax.bar(x, param_reductions, color=COLORS['optimization']['lora'],
                  edgecolor=BAR_STYLE['edgecolor'], linewidth=BAR_STYLE['linewidth'],
                  alpha=BAR_STYLE['alpha'])
    ax.set_ylabel('Parameter Reduction (%)')
    ax.set_title('Trainable Parameters Reduction (LoRA)', fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=fontsize_labels)
    
    # Value labels removed for publication style
    
    max_param = max(param_reductions) if param_reductions and max(param_reductions) > 0 else 100
    ax.set_ylim(0, min(100, max_param * 1.2))
    
    # Add overall title
    fig.suptitle('Downstream Task: Baseline vs Efficient Comparison', 
                 fontsize=14, fontweight='bold', y=1.02)
    
    plt.tight_layout()
    
    if save_path:
        save_figure(fig, save_path)
    
    return fig


def plot_training_memory_benchmark(results, save_path=None, figsize=None):
    """
    Plot training memory usage with progressive optimizations.
    
    Creates a visualization showing memory reduction at each optimization stage:
    Baseline -> +FlashAttention -> +Checkpointing -> +LoRA
    
    Features:
    - Color-coded bars for each optimization stage
    - OOM configurations shown with hatched bars
    - Progressive reduction annotations with arrows
    - Memory breakdown (model vs activation) when available
    
    Args:
        results: Benchmark results dictionary containing 'training_memory' key.
        save_path: Path to save figure (without extension).
        figsize: Figure size tuple. If None, auto-calculated based on model count.
        
    Returns:
        Matplotlib figure or None if no data available.
    """
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    
    check_matplotlib()
    setup_publication_style()
    
    mem_results = results.get('training_memory', {})
    if not mem_results or 'results' not in mem_results:
        print("      No training memory data available")
        return None
    
    model_results = mem_results['results']
    if not model_results:
        print("      No training memory results available")
        return None
    
    # Count models and determine layout
    num_models = len(model_results)
    
    if figsize is None:
        figsize = (max(7, 5 * num_models), 6)
    
    fig, axes = plt.subplots(1, num_models, figsize=figsize, squeeze=False)
    axes = axes[0]  # Flatten for single row
    
    # Config display names and ordering
    config_order = ['baseline', 'flashattn', 'checkpointing', 'lora', 'all_combined']
    config_display_names = {
        'baseline': 'Baseline',
        'flashattn': '+FlashAttn',
        'checkpointing': '+Checkpoint',
        'lora': '+LoRA',
        'all_combined': 'All Combined'
    }
    
    for idx, (model, data) in enumerate(model_results.items()):
        ax = axes[idx]
        
        # Collect all configs for this model across batch sizes
        config_data = {}  # config_name -> {peak_memory, oom, model_memory, activation_memory}
        
        if isinstance(data, dict):
            for batch_size, cfg_list in data.items():
                cfg_items = cfg_list if isinstance(cfg_list, list) else [cfg_list]
                for cfg in cfg_items:
                    cfg_name = cfg.get('config_name', 'unknown')
                    peak_mem = cfg.get('peak_memory_gb', 0)
                    oom = cfg.get('oom_error', False)
                    model_mem = cfg.get('model_memory_gb', 0)
                    activation_mem = cfg.get('activation_memory_gb', 0)
                    
                    # Keep the first non-OOM result, or the OOM result if that's all we have
                    if cfg_name not in config_data or (config_data[cfg_name]['oom'] and not oom):
                        config_data[cfg_name] = {
                            'peak_memory': peak_mem,
                            'oom': oom,
                            'model_memory': model_mem,
                            'activation_memory': activation_mem,
                            'batch_size': batch_size,
                        }
        
        # Order configs according to predefined order
        ordered_configs = []
        for cfg in config_order:
            if cfg in config_data:
                ordered_configs.append(cfg)
        # Add any remaining configs not in our predefined order
        for cfg in config_data:
            if cfg not in ordered_configs:
                ordered_configs.append(cfg)
        
        if not ordered_configs:
            ax.text(0.5, 0.5, 'No data', ha='center', va='center', transform=ax.transAxes)
            ax.set_title(get_model_display_name(model), fontweight='bold')
            continue
        
        # Prepare bar data
        x = range(len(ordered_configs))
        memories = []
        colors = []
        oom_flags = []
        
        for cfg in ordered_configs:
            info = config_data[cfg]
            memories.append(info['peak_memory'] if not info['oom'] else 0)
            colors.append(COLORS['optimization'].get(cfg, '#888888'))
            oom_flags.append(info['oom'])
        
        # Draw bars
        bars = ax.bar(x, memories, color=colors,
                      edgecolor=BAR_STYLE['edgecolor'], linewidth=BAR_STYLE['linewidth'],
                      alpha=BAR_STYLE['alpha'])
        
        # Mark OOM configurations with hatching and red color
        for i, (bar, oom) in enumerate(zip(bars, oom_flags)):
            if oom:
                bar.set_hatch('///')
                bar.set_facecolor('#ffcccc')
                bar.set_edgecolor('red')
                bar.set_linewidth(2)
                # Add OOM label
                ax.annotate('OOM', xy=(i, 0.5), ha='center', va='bottom',
                           fontsize=9, fontweight='bold', color='red')
        
        # Add value labels above bars
        for i, (bar, mem, oom) in enumerate(zip(bars, memories, oom_flags)):
            if not oom and mem > 0:
                ax.annotate(f'{mem:.1f} GB', xy=(i, mem), xytext=(0, 5),
                           textcoords='offset points', ha='center',
                           fontsize=8, fontweight='bold',
                           color=COLORS['optimization'].get(ordered_configs[i], 'black'))
        
        # Add reduction arrows between consecutive bars
        for i in range(len(memories) - 1):
            # Reduction annotations removed for publication style
            pass
        
        # Configure axes
        ax.set_xticks(x)
        ax.set_xticklabels([config_display_names.get(c, c) for c in ordered_configs],
                          rotation=45, ha='right', fontsize=9)
        ax.set_ylabel('Peak Memory (GB)')
        ax.set_title(get_model_display_name(model), fontweight='bold')
        
        # Set y-axis limits
        max_mem = max(memories) if memories and max(memories) > 0 else 10
        ax.set_ylim(0, max_mem * 1.3)
        
        # Total reduction annotation removed for publication style
    
    # Create legend
    legend_elements = [
        mpatches.Patch(facecolor=COLORS['optimization']['baseline'], 
                       edgecolor='black', label='Baseline'),
        mpatches.Patch(facecolor=COLORS['optimization']['flashattn'], 
                       edgecolor='black', label='+FlashAttention'),
        mpatches.Patch(facecolor=COLORS['optimization']['checkpointing'], 
                       edgecolor='black', label='+Checkpointing'),
        mpatches.Patch(facecolor=COLORS['optimization']['lora'], 
                       edgecolor='black', label='+LoRA'),
        mpatches.Patch(facecolor='#ffcccc', edgecolor='red', hatch='///', 
                       label='OOM'),
    ]
    fig.legend(handles=legend_elements, loc='upper center', ncol=5, 
               bbox_to_anchor=(0.5, 1.02), fontsize=9)
    
    # Add overall title
    fig.suptitle('Training Memory with Progressive Optimizations', 
                 fontsize=14, fontweight='bold', y=1.08)
    
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    
    if save_path:
        save_figure(fig, save_path)
    
    return fig


def plot_downstream_metrics_comprehensive(results, save_path=None, figsize=None):
    """
    Plot comprehensive downstream task metrics in a 2x2 panel layout.
    
    Panels:
    - Top-left: Classification metrics (Accuracy, F1, AUROC, AUPRC) as grouped bars
    - Top-right: Training efficiency (time per epoch, total time)
    - Bottom-left: Memory usage comparison (baseline vs efficient)
    - Bottom-right: Parameter count (total vs trainable with LoRA)
    
    Args:
        results: Benchmark results dictionary containing 'downstream_comparison' key.
        save_path: Path to save figure (without extension).
        figsize: Figure size tuple. If None, uses (16, 12).
        
    Returns:
        Matplotlib figure or None if no data available.
    """
    import matplotlib.pyplot as plt
    import numpy as np
    
    check_matplotlib()
    setup_publication_style()
    
    ds_comp = results.get('downstream_comparison', {})
    if not ds_comp:
        print("      No downstream comparison data available")
        return None
    
    # Try to get detailed results first, fall back to summaries
    detailed_results = ds_comp.get('results', [])
    summaries = ds_comp.get('summaries', [])
    
    if not detailed_results and not summaries:
        print("      No downstream comparison results or summaries available")
        return None
    
    if figsize is None:
        figsize = (16, 12)
    
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    
    # Prepare data from summaries (or detailed results)
    data_source = summaries if summaries else detailed_results
    
    labels = []
    baseline_accuracy = []
    efficient_accuracy = []
    baseline_f1 = []
    efficient_f1 = []
    baseline_auroc = []
    efficient_auroc = []
    baseline_auprc = []
    efficient_auprc = []
    baseline_time = []
    efficient_time = []
    baseline_memory = []
    efficient_memory = []
    baseline_params = []
    efficient_params = []
    
    for item in data_source:
        model = item.get('model_alias', '')
        task = item.get('task', '')
        display_model = get_model_display_name(model) if model else model
        labels.append(f"{display_model}\n{task}")
        
        # Metrics
        baseline_accuracy.append(item.get('baseline_accuracy', 0) or 0)
        efficient_accuracy.append(item.get('efficient_accuracy', 0) or 0)
        baseline_f1.append(item.get('baseline_f1', 0) or 0)
        efficient_f1.append(item.get('efficient_f1', 0) or 0)
        baseline_auroc.append(item.get('baseline_auroc', 0) or 0)
        efficient_auroc.append(item.get('efficient_auroc', 0) or 0)
        baseline_auprc.append(item.get('baseline_auprc', item.get('baseline_auroc', 0)) or 0)
        efficient_auprc.append(item.get('efficient_auprc', item.get('efficient_auroc', 0)) or 0)
        
        # Training time
        baseline_time.append(item.get('baseline_training_time_s', 0) or 0)
        efficient_time.append(item.get('efficient_training_time_s', 0) or 0)
        
        # Memory
        baseline_memory.append(item.get('baseline_peak_memory_gb', 0) or 0)
        efficient_memory.append(item.get('efficient_peak_memory_gb', 0) or 0)
        
        # Parameters
        baseline_params.append(item.get('baseline_trainable_params', 0) or 0)
        efficient_params.append(item.get('efficient_trainable_params', 0) or 0)
    
    num_items = len(labels)
    x = np.arange(num_items)
    width = 0.18
    fontsize_labels = 7 if num_items > 4 else 8
    fontsize_annotations = 7 if num_items > 4 else 8
    
    # Panel 1: Classification Metrics (grouped bars)
    ax = axes[0, 0]
    
    # Only plot metrics that have non-zero values
    metrics_to_plot = []
    if any(v > 0 for v in baseline_accuracy + efficient_accuracy):
        metrics_to_plot.append(('Accuracy', baseline_accuracy, efficient_accuracy, COLORS['metrics']['accuracy']))
    if any(v > 0 for v in baseline_f1 + efficient_f1):
        metrics_to_plot.append(('F1', baseline_f1, efficient_f1, COLORS['metrics']['f1']))
    if any(v > 0 for v in baseline_auroc + efficient_auroc):
        metrics_to_plot.append(('AUROC', baseline_auroc, efficient_auroc, COLORS['metrics']['auroc']))
    if any(v > 0 for v in baseline_auprc + efficient_auprc):
        metrics_to_plot.append(('AUPRC', baseline_auprc, efficient_auprc, COLORS['metrics']['auprc']))
    
    if metrics_to_plot:
        num_metrics = len(metrics_to_plot)
        group_width = width * num_metrics * 2 + 0.1
        
        for i, (metric_name, baseline_vals, efficient_vals, color) in enumerate(metrics_to_plot):
            offset = (i - num_metrics/2 + 0.5) * width * 2
            ax.bar(x + offset - width/2, baseline_vals, width, 
                   color=color, alpha=0.5, edgecolor=color, linewidth=1,
                   label=f'{metric_name} (Baseline)', hatch='///')
            ax.bar(x + offset + width/2, efficient_vals, width,
                   color=color, alpha=BAR_STYLE['alpha'], edgecolor='black', linewidth=1,
                   label=f'{metric_name} (Efficient)')
    
    ax.set_ylabel('Score')
    ax.set_title('Classification Metrics', fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=fontsize_labels)
    ax.set_ylim(0, 1.15)
    ax.legend(loc='upper right', fontsize=7, ncol=2)
    
    # Panel 2: Training Time
    ax = axes[0, 1]
    width_time = 0.35
    
    bars1 = ax.bar(x - width_time/2, baseline_time, width_time,
                   label='Baseline', color=COLORS['original'],
                   edgecolor=BAR_STYLE['edgecolor'], linewidth=BAR_STYLE['linewidth'],
                   alpha=BAR_STYLE['alpha'])
    bars2 = ax.bar(x + width_time/2, efficient_time, width_time,
                   label='Efficient', color=COLORS['efficient'],
                   edgecolor=BAR_STYLE['edgecolor'], linewidth=BAR_STYLE['linewidth'],
                   alpha=BAR_STYLE['alpha'])
    
    ax.set_ylabel('Training Time (seconds)')
    ax.set_title('Training Time Comparison', fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=fontsize_labels)
    ax.legend(loc='upper right')
    
    # Speedup annotations removed for publication style
    
    # Panel 3: Memory Usage
    ax = axes[1, 0]
    
    bars1 = ax.bar(x - width_time/2, baseline_memory, width_time,
                   label='Baseline', color=COLORS['original'],
                   edgecolor=BAR_STYLE['edgecolor'], linewidth=BAR_STYLE['linewidth'],
                   alpha=BAR_STYLE['alpha'])
    bars2 = ax.bar(x + width_time/2, efficient_memory, width_time,
                   label='Efficient', color=COLORS['efficient'],
                   edgecolor=BAR_STYLE['edgecolor'], linewidth=BAR_STYLE['linewidth'],
                   alpha=BAR_STYLE['alpha'])
    
    ax.set_ylabel('Peak Memory (GB)')
    ax.set_title('Memory Usage Comparison', fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=fontsize_labels)
    ax.legend(loc='upper right')
    
    # Reduction annotations removed for publication style
    
    # Panel 4: Parameter Count
    ax = axes[1, 1]
    
    # Convert to millions for readability
    baseline_params_m = [p / 1e6 if p > 0 else 0 for p in baseline_params]
    efficient_params_m = [p / 1e6 if p > 0 else 0 for p in efficient_params]
    
    bars1 = ax.bar(x - width_time/2, baseline_params_m, width_time,
                   label='Baseline (Full)', color=COLORS['original'],
                   edgecolor=BAR_STYLE['edgecolor'], linewidth=BAR_STYLE['linewidth'],
                   alpha=BAR_STYLE['alpha'])
    bars2 = ax.bar(x + width_time/2, efficient_params_m, width_time,
                   label='Efficient (LoRA)', color=COLORS['optimization']['lora'],
                   edgecolor=BAR_STYLE['edgecolor'], linewidth=BAR_STYLE['linewidth'],
                   alpha=BAR_STYLE['alpha'])
    
    ax.set_ylabel('Trainable Parameters (Millions)')
    ax.set_title('Trainable Parameters Comparison', fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=fontsize_labels)
    ax.legend(loc='upper right')
    
    # Parameter reduction annotations removed for publication style
    
    # Overall title
    fig.suptitle('Comprehensive Downstream Task Metrics', fontsize=14, fontweight='bold', y=1.02)
    
    plt.tight_layout()
    
    if save_path:
        save_figure(fig, save_path)
    
    return fig


def plot_memory_progression(results, save_path=None, figsize=None):
    """
    Plot memory progression as a line plot showing optimization stages.
    
    X-axis: Optimization stage (Baseline -> +FlashAttn -> +Checkpointing -> +LoRA)
    Y-axis: Peak memory (GB)
    One line per model, using dashed for baseline transitioning to solid for optimized.
    
    Args:
        results: Benchmark results dictionary containing 'training_memory' key.
        save_path: Path to save figure (without extension).
        figsize: Figure size tuple. If None, uses (12, 6).
        
    Returns:
        Matplotlib figure or None if no data available.
    """
    import matplotlib.pyplot as plt
    import numpy as np
    
    check_matplotlib()
    setup_publication_style()
    
    mem_results = results.get('training_memory', {})
    if not mem_results or 'results' not in mem_results:
        print("      No training memory data available")
        return None
    
    model_results = mem_results['results']
    if not model_results:
        print("      No training memory results available")
        return None
    
    if figsize is None:
        figsize = (12, 6)
    
    fig, ax = plt.subplots(1, 1, figsize=figsize)
    
    # Config ordering and display
    config_order = ['baseline', 'flashattn', 'checkpointing', 'lora']
    config_display = ['Baseline', '+FlashAttn', '+Checkpoint', '+LoRA']
    
    # Model markers
    model_markers = {
        'genalm-110m': 'o',
        'genalm-336m': 's',
        'nt-500m': 'p',
        'nt-2.5b': 'h',
    }
    
    # Model colors
    model_colors = {
        'genalm-110m': COLORS['genalm-110m'],
        'genalm-336m': COLORS['genalm-336m'],
        'nt-500m': COLORS['nt-500m'],
        'nt-2.5b': COLORS['nt-2.5b'],
    }
    
    x_positions = np.arange(len(config_order))
    
    for model, data in model_results.items():
        # Collect memory values for each config
        config_memories = {}
        
        if isinstance(data, dict):
            for batch_size, cfg_list in data.items():
                cfg_items = cfg_list if isinstance(cfg_list, list) else [cfg_list]
                for cfg in cfg_items:
                    cfg_name = cfg.get('config_name', 'unknown')
                    peak_mem = cfg.get('peak_memory_gb', 0)
                    oom = cfg.get('oom_error', False)
                    
                    if cfg_name in config_order and not oom and peak_mem > 0:
                        if cfg_name not in config_memories:
                            config_memories[cfg_name] = peak_mem
        
        # Build memory values in order
        memories = []
        valid_x = []
        for i, cfg in enumerate(config_order):
            if cfg in config_memories:
                memories.append(config_memories[cfg])
                valid_x.append(i)
        
        if len(memories) < 2:
            continue
        
        marker = model_markers.get(model, 'o')
        color = model_colors.get(model, '#888888')
        display_name = get_model_display_name(model)
        
        # Plot line - use dashed for first segment (baseline), solid for rest
        if len(valid_x) >= 2:
            # First segment (baseline to first optimization) - dashed
            ax.plot(valid_x[:2], memories[:2], 
                   marker=marker, linestyle=LINE_STYLES['original'],
                   color=color, alpha=0.7, linewidth=2, markersize=10)
            
            # Remaining segments - solid
            if len(valid_x) > 2:
                ax.plot(valid_x[1:], memories[1:],
                       marker=marker, linestyle=LINE_STYLES['efficient'],
                       color=color, linewidth=2, markersize=10,
                       label=display_name)
            else:
                # Just add label via a hidden point
                ax.plot([], [], marker=marker, linestyle=LINE_STYLES['efficient'],
                       color=color, linewidth=2, markersize=10,
                       label=display_name)
        
        # Memory value annotations removed for publication style
    
    # Configure axes
    ax.set_xticks(x_positions)
    ax.set_xticklabels(config_display, fontsize=10)
    ax.set_xlabel('Optimization Stage', fontsize=11)
    ax.set_ylabel('Peak Memory (GB)', fontsize=11)
    ax.set_title('Memory Progression with Progressive Optimizations', fontsize=14, fontweight='bold')
    
    # Add legend
    ax.legend(loc='upper right', framealpha=0.9, fontsize=9)
    
    # Add baseline reference line
    ax.axhline(y=0, color='gray', linestyle=LINE_STYLES['baseline_ref'], alpha=0.3)
    
    # Add annotation explaining line styles
    ax.text(0.02, 0.98, 'Dashed: Baseline\nSolid: Optimized',
           transform=ax.transAxes, ha='left', va='top',
           fontsize=8, fontstyle='italic',
           bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))
    
    plt.tight_layout()
    
    if save_path:
        save_figure(fig, save_path)
    
    return fig


def main():
    parser = argparse.ArgumentParser(
        description="Generate publication-ready benchmark figures",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Generate all figures from default results
    python benchmarks/generate_figures.py
    
    # Use custom results file
    python benchmarks/generate_figures.py --results results/summary.json
    
    # Generate only PNG files
    python benchmarks/generate_figures.py --formats png
    
    # Generate specific figures
    python benchmarks/generate_figures.py --figures main dashboard
    
Available figure names:
    main        - Efficiency summary (throughput, memory, latency) -> summary_efficiency.*
    scaling     - Sequence length scaling -> scaling_sequence_length.*
    batch       - Batch size scaling -> scaling_batch_size.*
    quant       - Quantization trade-offs -> inference_quantization_tradeoffs.*
    dashboard   - Benchmark overview -> summary_benchmark_overview.*
    downstream  - Task performance (accuracy, F1, AU-ROC) -> finetuning_task_performance.*
    training    - Training curves (loss over epochs) -> finetuning_training_curves.*
    ablation    - Memory ablation study -> training_memory_ablation.*
    time        - Training time comparison -> training_time_comparison.*
    downstream_comparison - Efficiency comparison -> finetuning_efficiency_comparison.*
    training_memory       - Memory progressive -> training_memory_progressive.*
    downstream_metrics    - Downstream metrics -> finetuning_downstream_metrics.*
    memory_progression    - Memory progression line plot -> training_memory_progression.*
    all         - All figures (default)

Finetuning Comparison Figures (use --finetuning-results):
    When --finetuning-results is provided, generates these additional figures:
    - performance_comparison.* - 2x2 grid of Accuracy, F1, AUROC, AUPRC
    - efficiency_summary.*     - Training speedup and memory reduction bars
    - tradeoff_scatter.*       - Efficiency vs performance scatter plot
    - comprehensive_dashboard.* - 2x3 grid with all key metrics
    - scaling_analysis.*       - Speedup/memory vs model size

Example:
    python benchmarks/generate_figures.py --finetuning-results results/finetuning_comparison_bs16/efficiency_comparison.json
        """
    )
    
    parser.add_argument(
        "--results", "-r",
        type=str,
        default="results/summary.json",
        help="Path to summary.json file (default: results/summary.json)"
    )
    
    parser.add_argument(
        "--output", "-o",
        type=str,
        default=None,
        help="Output directory for figures (default: same directory as results file)"
    )
    
    parser.add_argument(
        "--formats", "-f",
        nargs='+',
        default=['png', 'pdf'],
        help="Output formats (default: png pdf)"
    )
    
    parser.add_argument(
        "--figures",
        nargs='+',
        default=['all'],
        choices=['all', 'main', 'scaling', 'batch', 'quant', 'dashboard', 
                 'downstream', 'training', 'ablation', 'time', 
                 'downstream_comparison', 'training_memory',
                 'downstream_metrics', 'memory_progression'],
        help="Which figures to generate (default: all)"
    )
    
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="DPI for raster outputs (default: 300)"
    )
    
    parser.add_argument(
        "--finetuning-results",
        type=str,
        default=None,
        help="Path to finetuning comparison results (efficiency_comparison.json or downstream_comparison_all.json)"
    )
    
    args = parser.parse_args()
    
    # Check matplotlib availability
    try:
        check_matplotlib()
    except ImportError as e:
        print(f"Error: {e}")
        sys.exit(1)
    
    # If only finetuning results are provided, skip main results requirement
    if args.finetuning_results and args.results == "results/summary.json":
        finetuning_path = Path(args.finetuning_results)
        if not finetuning_path.exists():
            print(f"Error: Finetuning results file not found: {finetuning_path}")
            sys.exit(1)
        
        # Generate only finetuning figures
        import matplotlib.pyplot as plt
        setup_publication_style()
        plt.rcParams['savefig.dpi'] = args.dpi
        plt.rcParams['figure.dpi'] = args.dpi
        
        print(f"Loading finetuning results from: {finetuning_path}")
        with open(finetuning_path, 'r') as f:
            finetuning_results = json.load(f)
        
        finetuning_output_dir = finetuning_path.parent
        print(f"Output directory: {finetuning_output_dir / 'figures'}")
        print(f"Formats: {', '.join(args.formats)}")
        print(f"DPI: {args.dpi}")
        print()
        print("=" * 60)
        print("Generating Finetuning Comparison Figures")
        print("=" * 60)
        
        saved_paths = generate_finetuning_figures(
            finetuning_results,
            finetuning_output_dir,
            formats=args.formats
        )
        
        print()
        print("=" * 60)
        print(f"Generated {len(saved_paths)} figure files:")
        print("=" * 60)
        for path in sorted(saved_paths):
            print(f"  {path}")
        
        print()
        print("Figures are publication-ready at 300 DPI.")
        print("Use the PDF versions for vector graphics in papers.")
        return
    
    # Load main results
    results_path = Path(args.results)
    if not results_path.exists():
        print(f"Error: Results file not found: {results_path}")
        print("\nMake sure you've run benchmarks first:")
        print("  python benchmarks/run_all_experiments.py --inference --baseline-comparison")
        sys.exit(1)
    
    print(f"Loading results from: {results_path}")
    with open(results_path, 'r') as f:
        results = json.load(f)
    
    # Determine output directory
    if args.output:
        output_dir = Path(args.output)
    else:
        output_dir = results_path.parent
    
    figures_dir = output_dir / 'figures'
    figures_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Output directory: {figures_dir}")
    print(f"Formats: {', '.join(args.formats)}")
    print(f"DPI: {args.dpi}")
    print()
    
    # Setup style
    setup_publication_style()
    
    # Import matplotlib for closing figures
    import matplotlib.pyplot as plt
    plt.rcParams['savefig.dpi'] = args.dpi
    plt.rcParams['figure.dpi'] = args.dpi
    
    # Determine which figures to generate
    # Note: 'dashboard' has been removed from all_figures as it's not needed
    generate_all = 'all' in args.figures
    all_figures = {'main', 'scaling', 'batch', 'quant', 
                   'downstream', 'training', 'ablation', 'time', 
                   'downstream_comparison', 'training_memory',
                   'downstream_metrics', 'memory_progression'}
    figures_to_generate = set(args.figures) if not generate_all else all_figures
    
    saved_paths = []
    total_figures = len(figures_to_generate)
    current_fig = 0
    
    # Normalize results for plotting
    normalized_results = _normalize_results_for_plotting(results)
    
    # Generate requested figures (using descriptive filenames)
    if 'main' in figures_to_generate:
        current_fig += 1
        print(f"[{current_fig}/{total_figures}] Generating efficiency summary figure...")
        try:
            fig = plot_main_comparison(
                normalized_results,
                save_path=str(figures_dir / 'summary_efficiency')
            )
            saved_paths.extend([str(figures_dir / f'summary_efficiency.{fmt}') for fmt in args.formats])
            plt.close(fig)
            print("      Done!")
        except Exception as e:
            print(f"      Error: {e}")
    
    if 'scaling' in figures_to_generate:
        current_fig += 1
        print(f"[{current_fig}/{total_figures}] Generating sequence length scaling figure...")
        try:
            fig = plot_sequence_length_scaling(
                normalized_results,
                save_path=str(figures_dir / 'scaling_sequence_length')
            )
            saved_paths.extend([str(figures_dir / f'scaling_sequence_length.{fmt}') for fmt in args.formats])
            plt.close(fig)
            print("      Done!")
        except Exception as e:
            print(f"      Error: {e}")
    
    if 'batch' in figures_to_generate:
        current_fig += 1
        print(f"[{current_fig}/{total_figures}] Generating batch size scaling figure...")
        try:
            fig = plot_batch_size_scaling(
                normalized_results,
                save_path=str(figures_dir / 'scaling_batch_size')
            )
            saved_paths.extend([str(figures_dir / f'scaling_batch_size.{fmt}') for fmt in args.formats])
            plt.close(fig)
            print("      Done!")
        except Exception as e:
            print(f"      Error: {e}")
    
    if 'quant' in figures_to_generate:
        current_fig += 1
        print(f"[{current_fig}/{total_figures}] Generating quantization trade-offs figure...")
        try:
            fig = plot_quantization_tradeoffs(
                normalized_results,
                model_key=None,
                save_path=str(figures_dir / 'inference_quantization_tradeoffs')
            )
            saved_paths.extend([str(figures_dir / f'inference_quantization_tradeoffs.{fmt}') for fmt in args.formats])
            plt.close(fig)
            print("      Done!")
        except Exception as e:
            print(f"      Error: {e}")
    
    if 'dashboard' in figures_to_generate:
        current_fig += 1
        print(f"[{current_fig}/{total_figures}] Generating benchmark overview figure...")
        try:
            fig = plot_benchmark_dashboard(
                normalized_results,
                save_path=str(figures_dir / 'summary_benchmark_overview')
            )
            saved_paths.extend([str(figures_dir / f'summary_benchmark_overview.{fmt}') for fmt in args.formats])
            plt.close(fig)
            print("      Done!")
        except Exception as e:
            print(f"      Error: {e}")
    
    if 'downstream' in figures_to_generate:
        current_fig += 1
        print(f"[{current_fig}/{total_figures}] Generating task performance figure...")
        try:
            fig = plot_downstream_results(
                results,
                save_path=str(figures_dir / 'finetuning_task_performance')
            )
            saved_paths.extend([str(figures_dir / f'finetuning_task_performance.{fmt}') for fmt in args.formats])
            plt.close(fig)
            print("      Done!")
        except Exception as e:
            print(f"      Error: {e}")
    
    if 'training' in figures_to_generate:
        current_fig += 1
        print(f"[{current_fig}/{total_figures}] Generating training curves figure...")
        try:
            fig = plot_training_curves(
                results,
                save_path=str(figures_dir / 'finetuning_training_curves')
            )
            saved_paths.extend([str(figures_dir / f'finetuning_training_curves.{fmt}') for fmt in args.formats])
            plt.close(fig)
            print("      Done!")
        except Exception as e:
            print(f"      Error: {e}")
    
    if 'ablation' in figures_to_generate:
        current_fig += 1
        print(f"[{current_fig}/{total_figures}] Generating memory ablation figure...")
        try:
            fig = plot_memory_ablation(
                results,
                save_path=str(figures_dir / 'training_memory_ablation')
            )
            saved_paths.extend([str(figures_dir / f'training_memory_ablation.{fmt}') for fmt in args.formats])
            plt.close(fig)
            print("      Done!")
        except Exception as e:
            print(f"      Error: {e}")
    
    if 'time' in figures_to_generate:
        current_fig += 1
        print(f"[{current_fig}/{total_figures}] Generating training time figure...")
        try:
            fig = plot_training_time_comparison(
                results,
                save_path=str(figures_dir / 'training_time_comparison')
            )
            saved_paths.extend([str(figures_dir / f'training_time_comparison.{fmt}') for fmt in args.formats])
            plt.close(fig)
            print("      Done!")
        except Exception as e:
            print(f"      Error: {e}")
    
    if 'downstream_comparison' in figures_to_generate:
        current_fig += 1
        print(f"[{current_fig}/{total_figures}] Generating efficiency comparison figure...")
        try:
            fig = plot_downstream_baseline_comparison(
                results,
                save_path=str(figures_dir / 'finetuning_efficiency_comparison')
            )
            if fig:
                saved_paths.extend([str(figures_dir / f'finetuning_efficiency_comparison.{fmt}') for fmt in args.formats])
                plt.close(fig)
            print("      Done!")
        except Exception as e:
            print(f"      Error: {e}")
    
    if 'training_memory' in figures_to_generate:
        current_fig += 1
        print(f"[{current_fig}/{total_figures}] Generating memory progressive figure...")
        try:
            fig = plot_training_memory_benchmark(
                results,
                save_path=str(figures_dir / 'training_memory_progressive')
            )
            if fig:
                saved_paths.extend([str(figures_dir / f'training_memory_progressive.{fmt}') for fmt in args.formats])
                plt.close(fig)
            print("      Done!")
        except Exception as e:
            print(f"      Error: {e}")
    
    if 'downstream_metrics' in figures_to_generate:
        current_fig += 1
        print(f"[{current_fig}/{total_figures}] Generating downstream metrics figure...")
        try:
            fig = plot_downstream_metrics_comprehensive(
                results,
                save_path=str(figures_dir / 'finetuning_downstream_metrics')
            )
            if fig:
                saved_paths.extend([str(figures_dir / f'finetuning_downstream_metrics.{fmt}') for fmt in args.formats])
                plt.close(fig)
            print("      Done!")
        except Exception as e:
            print(f"      Error: {e}")
    
    if 'memory_progression' in figures_to_generate:
        current_fig += 1
        print(f"[{current_fig}/{total_figures}] Generating memory progression figure...")
        try:
            fig = plot_memory_progression(
                results,
                save_path=str(figures_dir / 'training_memory_progression')
            )
            if fig:
                saved_paths.extend([str(figures_dir / f'training_memory_progression.{fmt}') for fmt in args.formats])
                plt.close(fig)
            print("      Done!")
        except Exception as e:
            print(f"      Error: {e}")
    
    # Generate finetuning comparison figures if specified
    if args.finetuning_results:
        finetuning_path = Path(args.finetuning_results)
        if finetuning_path.exists():
            print()
            print("=" * 60)
            print("Generating Finetuning Comparison Figures")
            print("=" * 60)
            
            with open(finetuning_path, 'r') as f:
                finetuning_results = json.load(f)
            
            # Determine output directory for finetuning figures
            finetuning_output_dir = finetuning_path.parent
            finetuning_figures_dir = finetuning_output_dir / 'figures'
            finetuning_figures_dir.mkdir(parents=True, exist_ok=True)
            
            print(f"Loading finetuning results from: {finetuning_path}")
            print(f"Output directory: {finetuning_figures_dir}")
            print()
            
            # Generate all finetuning figures
            finetuning_saved = generate_finetuning_figures(
                finetuning_results,
                finetuning_output_dir,
                formats=args.formats
            )
            saved_paths.extend(finetuning_saved)
            
            print(f"Generated {len(finetuning_saved)} finetuning figure files")
        else:
            print(f"Warning: Finetuning results file not found: {finetuning_path}")
    
    # Summary
    print()
    print("=" * 60)
    print(f"Generated {len(saved_paths)} figure files:")
    print("=" * 60)
    for path in sorted(saved_paths):
        print(f"  {path}")
    
    print()
    print("Figures are publication-ready at 300 DPI.")
    print("Use the PDF versions for vector graphics in papers.")


if __name__ == "__main__":
    main()
