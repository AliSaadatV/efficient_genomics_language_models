"""
Visualization utilities for benchmark results.

This module provides plotting functions for:
- Speed benchmarks (bar charts, line plots)
- Memory benchmarks (line plots, comparisons)
- Quantization impact (comparison plots)
- Downstream task results (metrics visualization)
- Confusion matrices
"""

from pathlib import Path
from typing import Dict, List, Optional, Union, Any, Tuple

import numpy as np

# Try to import matplotlib
try:
    import matplotlib.pyplot as plt
    import matplotlib.colors as mcolors
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False
    plt = None

# Try to import seaborn
try:
    import seaborn as sns
    SEABORN_AVAILABLE = True
except ImportError:
    SEABORN_AVAILABLE = False
    sns = None

# Import centralized plot styling
from .plot_style import (
    MODEL_COLORS,
    MODEL_ORDER,
    apply_rcparams,
    get_model_color,
    get_model_display_name,
)


def check_matplotlib():
    """Check if matplotlib is available."""
    if not MATPLOTLIB_AVAILABLE:
        raise ImportError(
            "matplotlib is required for visualization. "
            "Install with: pip install matplotlib"
        )


def detect_model_family(results: Dict) -> str:
    """
    Detect if results are for NT or GENALM models.
    
    Args:
        results: Benchmark results dictionary.
        
    Returns:
        'nt' for Nucleotide Transformer models, 'genalm' for GENA-LM models.
    """
    # Check baseline_comparison for model keys
    comparison = results.get('baseline_comparison', {})
    comparisons = comparison.get('comparisons', {})
    model_keys = list(comparisons.keys())
    
    # Check if any key starts with 'nt-'
    if any(k.startswith('nt-') for k in model_keys):
        return 'nt'
    return 'genalm'


def get_efficient_model_name(results: Dict) -> str:
    """
    Get appropriate efficient model name for labels based on model family.
    
    Args:
        results: Benchmark results dictionary.
        
    Returns:
        'EfficientNT' or 'EfficientGENALM' depending on model family.
    """
    family = detect_model_family(results)
    return 'EfficientNT' if family == 'nt' else 'EfficientGENALM'


def setup_style():
    """Set up consistent plotting style using centralized rcParams."""
    check_matplotlib()
    
    # Use centralized publication-style settings
    apply_rcparams()


def save_figure(
    fig: Any,
    path: Union[str, Path],
    formats: List[str] = ['png', 'pdf'],
    dpi: int = 150,
) -> List[str]:
    """
    Save figure in multiple formats.
    
    Args:
        fig: Matplotlib figure.
        path: Base path (without extension).
        formats: List of formats to save.
        dpi: DPI for raster formats.
        
    Returns:
        List of saved file paths.
    """
    check_matplotlib()
    
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    
    saved_paths = []
    for fmt in formats:
        save_path = path.with_suffix(f'.{fmt}')
        fig.savefig(save_path, format=fmt, dpi=dpi, bbox_inches='tight')
        saved_paths.append(str(save_path))
    
    return saved_paths


def plot_speed_comparison(
    labels: List[str],
    throughputs: List[float],
    title: str = "Inference Speed Comparison",
    ylabel: str = "Throughput (sequences/second)",
    colors: Optional[List[str]] = None,
    save_path: Optional[str] = None,
) -> Any:
    """
    Create bar chart for speed comparison.
    
    Args:
        labels: Configuration labels.
        throughputs: Throughput values.
        title: Plot title.
        ylabel: Y-axis label.
        colors: Bar colors.
        save_path: Path to save figure.
        
    Returns:
        Matplotlib figure.
    """
    check_matplotlib()
    setup_style()
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    x = np.arange(len(labels))
    
    if colors is None:
        colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(labels)))
    
    bars = ax.bar(x, throughputs, color=colors, edgecolor='black', linewidth=1)
    
    # Add value labels on bars
    for bar, val in zip(bars, throughputs):
        height = bar.get_height()
        ax.annotate(f'{val:.1f}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=10)
    
    ax.set_xlabel('Configuration')
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha='right')
    
    plt.tight_layout()
    
    if save_path:
        save_figure(fig, save_path)
    
    return fig


def plot_speed_vs_sequence_length(
    seq_lengths: List[int],
    throughputs: List[float],
    title: str = "Throughput vs Sequence Length",
    save_path: Optional[str] = None,
) -> Any:
    """
    Create line plot for speed vs sequence length.
    
    Args:
        seq_lengths: Sequence lengths.
        throughputs: Throughput values.
        title: Plot title.
        save_path: Path to save figure.
        
    Returns:
        Matplotlib figure.
    """
    check_matplotlib()
    setup_style()
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    ax.plot(seq_lengths, throughputs, 'o-', linewidth=2, markersize=8,
            color='#2ecc71', label='Throughput')
    
    ax.set_xlabel('Sequence Length (tokens)')
    ax.set_ylabel('Throughput (sequences/second)')
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    
    # Add trend line
    z = np.polyfit(seq_lengths, throughputs, 2)
    p = np.poly1d(z)
    x_smooth = np.linspace(min(seq_lengths), max(seq_lengths), 100)
    ax.plot(x_smooth, p(x_smooth), '--', color='#3498db', alpha=0.5, label='Trend')
    
    ax.legend()
    plt.tight_layout()
    
    if save_path:
        save_figure(fig, save_path)
    
    return fig


def plot_memory_comparison(
    labels: List[str],
    memory_values: List[float],
    title: str = "Memory Usage Comparison",
    ylabel: str = "Peak Memory (GB)",
    colors: Optional[List[str]] = None,
    save_path: Optional[str] = None,
) -> Any:
    """
    Create bar chart for memory comparison.
    
    Args:
        labels: Configuration labels.
        memory_values: Memory values in GB.
        title: Plot title.
        ylabel: Y-axis label.
        colors: Bar colors.
        save_path: Path to save figure.
        
    Returns:
        Matplotlib figure.
    """
    check_matplotlib()
    setup_style()
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    x = np.arange(len(labels))
    
    if colors is None:
        colors = plt.cm.plasma(np.linspace(0.2, 0.8, len(labels)))
    
    bars = ax.bar(x, memory_values, color=colors, edgecolor='black', linewidth=1)
    
    # Add value labels
    for bar, val in zip(bars, memory_values):
        height = bar.get_height()
        ax.annotate(f'{val:.2f}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=10)
    
    ax.set_xlabel('Configuration')
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha='right')
    
    plt.tight_layout()
    
    if save_path:
        save_figure(fig, save_path)
    
    return fig


def plot_memory_vs_sequence_length(
    seq_lengths: List[int],
    memory_values: List[float],
    title: str = "Memory Usage vs Sequence Length",
    save_path: Optional[str] = None,
) -> Any:
    """
    Create line plot for memory vs sequence length.
    
    Args:
        seq_lengths: Sequence lengths.
        memory_values: Memory values in GB.
        title: Plot title.
        save_path: Path to save figure.
        
    Returns:
        Matplotlib figure.
    """
    check_matplotlib()
    setup_style()
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    ax.plot(seq_lengths, memory_values, 'o-', linewidth=2, markersize=8,
            color='#e74c3c', label='Peak Memory')
    
    ax.set_xlabel('Sequence Length (tokens)')
    ax.set_ylabel('Peak Memory (GB)')
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    
    ax.legend()
    plt.tight_layout()
    
    if save_path:
        save_figure(fig, save_path)
    
    return fig


def plot_quantization_impact(
    quantization_modes: List[str],
    memory_values: List[float],
    speed_values: List[float],
    accuracy_values: List[float],
    title: str = "Quantization Impact",
    save_path: Optional[str] = None,
) -> Any:
    """
    Create multi-panel plot for quantization impact.
    
    Args:
        quantization_modes: Quantization mode labels.
        memory_values: Memory reduction factors.
        speed_values: Speed change percentages.
        accuracy_values: Accuracy preservation (e.g., cosine similarity).
        title: Plot title.
        save_path: Path to save figure.
        
    Returns:
        Matplotlib figure.
    """
    check_matplotlib()
    setup_style()
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    x = np.arange(len(quantization_modes))
    
    # Memory reduction
    axes[0].bar(x, memory_values, color='#3498db', edgecolor='black')
    axes[0].set_xlabel('Quantization')
    axes[0].set_ylabel('Memory Reduction Factor')
    axes[0].set_title('Memory Reduction')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(quantization_modes)
    axes[0].axhline(y=1, color='gray', linestyle='--', alpha=0.5)
    
    # Speed change
    colors = ['#2ecc71' if v >= 0 else '#e74c3c' for v in speed_values]
    axes[1].bar(x, speed_values, color=colors, edgecolor='black')
    axes[1].set_xlabel('Quantization')
    axes[1].set_ylabel('Speed Change (%)')
    axes[1].set_title('Speed Impact')
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(quantization_modes)
    axes[1].axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    
    # Accuracy preservation
    axes[2].bar(x, accuracy_values, color='#9b59b6', edgecolor='black')
    axes[2].set_xlabel('Quantization')
    axes[2].set_ylabel('Cosine Similarity')
    axes[2].set_title('Accuracy Preservation')
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(quantization_modes)
    axes[2].set_ylim(0.9, 1.0)
    
    fig.suptitle(title, fontsize=16, y=1.02)
    plt.tight_layout()
    
    if save_path:
        save_figure(fig, save_path)
    
    return fig


def plot_downstream_results(
    task_names: List[str],
    metrics: Dict[str, List[float]],
    title: str = "Downstream Task Performance",
    save_path: Optional[str] = None,
) -> Any:
    """
    Create grouped bar chart for downstream task results.
    
    Args:
        task_names: Names of tasks.
        metrics: Dictionary of metric_name -> values for each task.
        title: Plot title.
        save_path: Path to save figure.
        
    Returns:
        Matplotlib figure.
    """
    check_matplotlib()
    setup_style()
    
    n_tasks = len(task_names)
    n_metrics = len(metrics)
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    x = np.arange(n_tasks)
    width = 0.8 / n_metrics
    
    colors = plt.cm.Set2(np.linspace(0, 1, n_metrics))
    
    for i, (metric_name, values) in enumerate(metrics.items()):
        offset = (i - n_metrics / 2 + 0.5) * width
        bars = ax.bar(x + offset, values, width, label=metric_name, color=colors[i],
                     edgecolor='black', linewidth=0.5)
    
    ax.set_xlabel('Task')
    ax.set_ylabel('Score')
    ax.set_title(title)
    ax.set_xticks(x)
    ax.set_xticklabels(task_names, rotation=45, ha='right')
    ax.legend(loc='upper right')
    ax.set_ylim(0, 1.1)
    
    # Add horizontal line at common thresholds
    ax.axhline(y=0.5, color='gray', linestyle=':', alpha=0.5)
    ax.axhline(y=0.8, color='gray', linestyle=':', alpha=0.5)
    
    plt.tight_layout()
    
    if save_path:
        save_figure(fig, save_path)
    
    return fig


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: Optional[List[str]] = None,
    title: str = "Confusion Matrix",
    normalize: bool = False,
    cmap: str = 'Blues',
    save_path: Optional[str] = None,
) -> Any:
    """
    Create confusion matrix heatmap.
    
    Args:
        cm: Confusion matrix array.
        class_names: Names of classes.
        title: Plot title.
        normalize: Whether to normalize by row.
        cmap: Colormap name.
        save_path: Path to save figure.
        
    Returns:
        Matplotlib figure.
    """
    check_matplotlib()
    setup_style()
    
    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1, keepdims=True)
        cm = np.nan_to_num(cm)
    
    n_classes = cm.shape[0]
    
    if class_names is None:
        class_names = [str(i) for i in range(n_classes)]
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # Create heatmap
    if SEABORN_AVAILABLE:
        sns.heatmap(cm, annot=True, fmt='.2f' if normalize else 'd',
                    cmap=cmap, xticklabels=class_names, yticklabels=class_names,
                    ax=ax, cbar=True)
    else:
        im = ax.imshow(cm, interpolation='nearest', cmap=plt.get_cmap(cmap))
        ax.figure.colorbar(im, ax=ax)
        
        # Add annotations
        thresh = cm.max() / 2.
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, f'{cm[i, j]:.2f}' if normalize else f'{cm[i, j]}',
                       ha="center", va="center",
                       color="white" if cm[i, j] > thresh else "black")
        
        ax.set_xticks(np.arange(n_classes))
        ax.set_yticks(np.arange(n_classes))
        ax.set_xticklabels(class_names)
        ax.set_yticklabels(class_names)
    
    ax.set_xlabel('Predicted')
    ax.set_ylabel('True')
    ax.set_title(title)
    
    plt.tight_layout()
    
    if save_path:
        save_figure(fig, save_path)
    
    return fig


def plot_training_curves(
    train_losses: List[float],
    val_losses: Optional[List[float]] = None,
    train_metrics: Optional[Dict[str, List[float]]] = None,
    val_metrics: Optional[Dict[str, List[float]]] = None,
    title: str = "Training Curves",
    save_path: Optional[str] = None,
) -> Any:
    """
    Create training curves plot.
    
    Args:
        train_losses: Training loss per epoch.
        val_losses: Validation loss per epoch.
        train_metrics: Dictionary of training metrics per epoch.
        val_metrics: Dictionary of validation metrics per epoch.
        title: Plot title.
        save_path: Path to save figure.
        
    Returns:
        Matplotlib figure.
    """
    check_matplotlib()
    setup_style()
    
    n_plots = 1 + (1 if train_metrics else 0)
    fig, axes = plt.subplots(1, n_plots, figsize=(6 * n_plots, 5))
    
    if n_plots == 1:
        axes = [axes]
    
    epochs = range(1, len(train_losses) + 1)
    
    # Loss plot
    axes[0].plot(epochs, train_losses, 'b-', label='Train Loss', linewidth=2)
    if val_losses:
        axes[0].plot(epochs, val_losses, 'r-', label='Val Loss', linewidth=2)
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Metrics plot
    if train_metrics and len(axes) > 1:
        colors = plt.cm.tab10(np.linspace(0, 1, len(train_metrics)))
        
        for i, (metric_name, values) in enumerate(train_metrics.items()):
            axes[1].plot(epochs[:len(values)], values, '-', 
                        color=colors[i], label=f'Train {metric_name}', linewidth=2)
            
            if val_metrics and metric_name in val_metrics:
                val_values = val_metrics[metric_name]
                axes[1].plot(epochs[:len(val_values)], val_values, '--',
                            color=colors[i], label=f'Val {metric_name}', linewidth=2)
        
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Score')
        axes[1].set_title('Metrics')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
    
    fig.suptitle(title, fontsize=16, y=1.02)
    plt.tight_layout()
    
    if save_path:
        save_figure(fig, save_path)
    
    return fig


def plot_roc_curve(
    fpr: List[float],
    tpr: List[float],
    auc: float,
    title: str = "ROC Curve",
    save_path: Optional[str] = None,
) -> Any:
    """
    Create ROC curve plot.
    
    Args:
        fpr: False positive rates.
        tpr: True positive rates.
        auc: Area under curve.
        title: Plot title.
        save_path: Path to save figure.
        
    Returns:
        Matplotlib figure.
    """
    check_matplotlib()
    setup_style()
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    ax.plot(fpr, tpr, 'b-', linewidth=2, label=f'ROC (AUC = {auc:.4f})')
    ax.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random')
    
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title(title)
    ax.legend(loc='lower right')
    ax.grid(True, alpha=0.3)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1])
    
    plt.tight_layout()
    
    if save_path:
        save_figure(fig, save_path)
    
    return fig


def plot_precision_recall_curve(
    recall: List[float],
    precision: List[float],
    auc: float,
    title: str = "Precision-Recall Curve",
    save_path: Optional[str] = None,
) -> Any:
    """
    Create precision-recall curve plot.
    
    Args:
        recall: Recall values.
        precision: Precision values.
        auc: Area under curve.
        title: Plot title.
        save_path: Path to save figure.
        
    Returns:
        Matplotlib figure.
    """
    check_matplotlib()
    setup_style()
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    ax.plot(recall, precision, 'b-', linewidth=2, label=f'PR (AUC = {auc:.4f})')
    
    ax.set_xlabel('Recall')
    ax.set_ylabel('Precision')
    ax.set_title(title)
    ax.legend(loc='lower left')
    ax.grid(True, alpha=0.3)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1])
    
    plt.tight_layout()
    
    if save_path:
        save_figure(fig, save_path)
    
    return fig


def create_summary_figure(
    results: Dict[str, Any],
    save_path: Optional[str] = None,
) -> Any:
    """
    Create a summary figure with multiple panels.
    
    Supports two data formats:
    1. Flat format: results['speed'], results['memory'], etc.
    2. Nested format: results['inference'][model_name]['benchmarks']['speed']
    
    Args:
        results: Dictionary with benchmark results.
        save_path: Path to save figure.
        
    Returns:
        Matplotlib figure.
    """
    check_matplotlib()
    setup_style()
    
    # Get dynamic title based on model family
    efficient_name = get_efficient_model_name(results)
    summary_title = f'{efficient_name} Benchmark Summary'
    
    fig = plt.figure(figsize=(16, 10))
    
    # Create grid
    gs = fig.add_gridspec(2, 3, hspace=0.3, wspace=0.3)
    
    # Extract data from nested inference structure if present
    speed_labels = []
    speed_values_orig = []
    speed_values_eff = []
    memory_labels = []
    memory_values_orig = []
    memory_values_eff = []
    
    if 'inference' in results and isinstance(results['inference'], dict):
        # Handle nested structure from benchmark_summary.json
        for model_name, model_data in results['inference'].items():
            if not isinstance(model_data, dict):
                continue
            benchmarks = model_data.get('benchmarks', {})
            
            # Extract speed data
            speed_bench = benchmarks.get('speed', {})
            if isinstance(speed_bench, dict):
                inner_benchmarks = speed_bench.get('benchmarks', speed_bench)
                baseline = inner_benchmarks.get('baseline_comparison', {})
                if baseline:
                    orig = baseline.get('original', {})
                    eff = baseline.get('efficient', {})
                    if orig.get('throughput_seq_per_sec') or eff.get('throughput_seq_per_sec'):
                        speed_labels.append(model_name.upper().replace('-', ' '))
                        speed_values_orig.append(orig.get('throughput_seq_per_sec', 0))
                        speed_values_eff.append(eff.get('throughput_seq_per_sec', 0))
            
            # Extract memory data  
            memory_bench = benchmarks.get('memory', {})
            if isinstance(memory_bench, dict):
                inner_benchmarks = memory_bench.get('benchmarks', memory_bench)
                baseline = inner_benchmarks.get('baseline_comparison', {})
                if baseline:
                    orig = baseline.get('original', {})
                    eff = baseline.get('efficient', {})
                    if orig.get('peak_memory_gb') or eff.get('peak_memory_gb'):
                        memory_labels.append(model_name.upper().replace('-', ' '))
                        memory_values_orig.append(orig.get('peak_memory_gb', 0))
                        memory_values_eff.append(eff.get('peak_memory_gb', 0))
    
    # Speed comparison
    ax1 = fig.add_subplot(gs[0, 0])
    if speed_labels:
        # Plot extracted inference data (original vs efficient)
        x = np.arange(len(speed_labels))
        width = 0.35
        ax1.bar(x - width/2, speed_values_orig, width, label='Original', color='#ff7f0e', alpha=0.8)
        ax1.bar(x + width/2, speed_values_eff, width, label='Efficient', color='#1f77b4')
        ax1.set_xticks(x)
        ax1.set_xticklabels(speed_labels, rotation=45, ha='right', fontsize=8)
        ax1.set_ylabel('Throughput (seq/s)')
        ax1.set_title('Speed Comparison')
        ax1.legend(fontsize=8)
    elif 'speed' in results:
        speed_data = results['speed']
        ax1.bar(range(len(speed_data['labels'])), speed_data['values'])
        ax1.set_xticks(range(len(speed_data['labels'])))
        ax1.set_xticklabels(speed_data['labels'], rotation=45, ha='right')
        ax1.set_ylabel('Throughput (seq/s)')
        ax1.set_title('Speed Comparison')
    else:
        ax1.set_title('Speed Comparison')
        ax1.text(0.5, 0.5, 'No data', ha='center', va='center', transform=ax1.transAxes, fontsize=12, color='gray')
        ax1.set_xticks([])
        ax1.set_yticks([])
    
    # Memory comparison
    ax2 = fig.add_subplot(gs[0, 1])
    if memory_labels:
        # Plot extracted inference data (original vs efficient)
        x = np.arange(len(memory_labels))
        width = 0.35
        ax2.bar(x - width/2, memory_values_orig, width, label='Original', color='#ff7f0e', alpha=0.8)
        ax2.bar(x + width/2, memory_values_eff, width, label='Efficient', color='#1f77b4')
        ax2.set_xticks(x)
        ax2.set_xticklabels(memory_labels, rotation=45, ha='right', fontsize=8)
        ax2.set_ylabel('Peak Memory (GB)')
        ax2.set_title('Memory Comparison')
        ax2.legend(fontsize=8)
    elif 'memory' in results:
        memory_data = results['memory']
        ax2.bar(range(len(memory_data['labels'])), memory_data['values'])
        ax2.set_xticks(range(len(memory_data['labels'])))
        ax2.set_xticklabels(memory_data['labels'], rotation=45, ha='right')
        ax2.set_ylabel('Peak Memory (GB)')
        ax2.set_title('Memory Comparison')
    else:
        ax2.set_title('Memory Comparison')
        ax2.text(0.5, 0.5, 'No data', ha='center', va='center', transform=ax2.transAxes, fontsize=12, color='gray')
        ax2.set_xticks([])
        ax2.set_yticks([])
    
    # Quantization impact
    ax3 = fig.add_subplot(gs[0, 2])
    if 'quantization' in results:
        quant_data = results['quantization']
        x = np.arange(len(quant_data['labels']))
        width = 0.35
        ax3.bar(x - width/2, quant_data['memory_reduction'], width, label='Mem Reduction')
        ax3.bar(x + width/2, [1 + v/100 for v in quant_data['speed_change']], 
                width, label='Speed Factor')
        ax3.set_xticks(x)
        ax3.set_xticklabels(quant_data['labels'])
        ax3.set_ylabel('Factor')
        ax3.set_title('Quantization Impact')
        ax3.legend()
    else:
        ax3.set_title('Quantization Impact')
        ax3.text(0.5, 0.5, 'No data', ha='center', va='center', transform=ax3.transAxes, fontsize=12, color='gray')
        ax3.set_xticks([])
        ax3.set_yticks([])
    
    # Downstream tasks
    ax4 = fig.add_subplot(gs[1, :])
    if 'downstream' in results:
        downstream_data = results['downstream']
        tasks = list(downstream_data.keys())
        metrics = list(downstream_data[tasks[0]].keys()) if tasks else []
        
        x = np.arange(len(tasks))
        width = 0.8 / len(metrics) if metrics else 0.8
        
        for i, metric in enumerate(metrics):
            values = [downstream_data[task].get(metric, 0) for task in tasks]
            offset = (i - len(metrics) / 2 + 0.5) * width
            ax4.bar(x + offset, values, width, label=metric)
        
        ax4.set_xticks(x)
        ax4.set_xticklabels(tasks, rotation=45, ha='right')
        ax4.set_ylabel('Score')
        ax4.set_title('Downstream Task Performance')
        ax4.legend()
        ax4.set_ylim(0, 1.1)
    else:
        ax4.set_title('Downstream Task Performance')
        ax4.text(0.5, 0.5, 'No data', ha='center', va='center', transform=ax4.transAxes, fontsize=12, color='gray')
        ax4.set_xticks([])
        ax4.set_yticks([])
    
    fig.suptitle(summary_title, fontsize=18, y=0.98)
    
    plt.tight_layout()
    
    if save_path:
        save_figure(fig, save_path)
    
    return fig


def plot_efficient_vs_original_speedup(
    model_names: List[str],
    original_throughputs: List[float],
    efficient_throughputs: List[float],
    speedups: List[float],
    title: str = "Inference Speedup: Efficient vs Original",
    save_path: Optional[str] = None,
    efficient_label: Optional[str] = None,
) -> Any:
    """
    Create publication-quality bar chart comparing throughput and speedup.
    
    Args:
        model_names: Names of models (e.g., ['Base', 'Large'] or ['NT 50M', 'NT 100M', ...]).
        original_throughputs: Original model throughputs.
        efficient_throughputs: Efficient model throughputs.
        speedups: Speedup factors.
        title: Plot title.
        save_path: Path to save figure.
        efficient_label: Label for efficient model (default: auto-detect from model names).
        
    Returns:
        Matplotlib figure.
    """
    check_matplotlib()
    setup_style()
    
    # Auto-detect efficient model label if not provided
    if efficient_label is None:
        # Check if any model name contains 'NT' to determine model family
        if any('NT' in name.upper() for name in model_names):
            efficient_label = 'EfficientNT'
        else:
            efficient_label = 'EfficientGENALM'
    
    num_models = len(model_names)
    fig, axes = plt.subplots(1, 2, figsize=(max(14, 3 * num_models), 5))
    
    x = np.arange(len(model_names))
    width = min(0.35, 0.7 / max(2, num_models))
    
    # Throughput comparison
    ax1 = axes[0]
    bars1 = ax1.bar(x - width/2, original_throughputs, width, label='Original HF', 
                    color='#e74c3c', edgecolor='black', linewidth=1)
    bars2 = ax1.bar(x + width/2, efficient_throughputs, width, label=efficient_label,
                    color='#2ecc71', edgecolor='black', linewidth=1)
    
    # Add value labels
    for bar in bars1:
        height = bar.get_height()
        ax1.annotate(f'{height:.0f}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', va='bottom', fontsize=10)
    for bar in bars2:
        height = bar.get_height()
        ax1.annotate(f'{height:.0f}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', va='bottom', fontsize=10)
    
    # Rotate labels for many models
    rotate_labels = num_models > 3 or any(len(m) > 8 for m in model_names)
    
    ax1.set_xlabel('Model', fontsize=12)
    ax1.set_ylabel('Throughput (sequences/second)', fontsize=12)
    ax1.set_title('Inference Throughput', fontsize=14)
    ax1.set_xticks(x)
    ax1.set_xticklabels(model_names, rotation=45 if rotate_labels else 0,
                        ha='right' if rotate_labels else 'center')
    ax1.legend(loc='upper right')
    ax1.grid(True, alpha=0.3, axis='y')
    
    # Speedup chart
    ax2 = axes[1]
    colors = ['#3498db' if s >= 1 else '#e74c3c' for s in speedups]
    bars = ax2.bar(x, speedups, color=colors, edgecolor='black', linewidth=1)
    
    # Value labels removed for publication style
    
    ax2.axhline(y=1, color='gray', linestyle='--', alpha=0.5, label='Baseline (1x)')
    ax2.set_xlabel('Model', fontsize=12)
    ax2.set_ylabel('Speedup Factor', fontsize=12)
    ax2.set_title('Speedup vs Original HuggingFace', fontsize=14)
    ax2.set_xticks(x)
    ax2.set_xticklabels(model_names, rotation=45 if rotate_labels else 0,
                        ha='right' if rotate_labels else 'center')
    ax2.grid(True, alpha=0.3, axis='y')
    
    fig.suptitle(title, fontsize=16, y=1.02)
    plt.tight_layout()
    
    if save_path:
        save_figure(fig, save_path)
    
    return fig


def plot_memory_reduction_comparison(
    model_names: List[str],
    original_memory: List[float],
    efficient_memory: List[float],
    reduction_factors: List[float],
    title: str = "Memory Reduction: Efficient vs Original",
    save_path: Optional[str] = None,
    efficient_label: Optional[str] = None,
) -> Any:
    """
    Create publication-quality memory comparison chart.
    
    Args:
        model_names: Names of models.
        original_memory: Original model memory (GB).
        efficient_memory: Efficient model memory (GB).
        reduction_factors: Memory reduction factors.
        title: Plot title.
        save_path: Path to save figure.
        efficient_label: Label for efficient model (default: auto-detect from model names).
        
    Returns:
        Matplotlib figure.
    """
    check_matplotlib()
    setup_style()
    
    # Auto-detect efficient model label if not provided
    if efficient_label is None:
        if any('NT' in name.upper() for name in model_names):
            efficient_label = 'EfficientNT'
        else:
            efficient_label = 'EfficientGENALM'
    
    num_models = len(model_names)
    fig, axes = plt.subplots(1, 2, figsize=(max(14, 3 * num_models), 5))
    
    x = np.arange(len(model_names))
    width = min(0.35, 0.7 / max(2, num_models))
    rotate_labels = num_models > 3 or any(len(m) > 8 for m in model_names)
    
    # Memory comparison
    ax1 = axes[0]
    bars1 = ax1.bar(x - width/2, original_memory, width, label='Original HF',
                    color='#e74c3c', edgecolor='black', linewidth=1)
    bars2 = ax1.bar(x + width/2, efficient_memory, width, label=efficient_label,
                    color='#2ecc71', edgecolor='black', linewidth=1)
    
    for bar in bars1:
        height = bar.get_height()
        ax1.annotate(f'{height:.2f}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', va='bottom', fontsize=10)
    for bar in bars2:
        height = bar.get_height()
        ax1.annotate(f'{height:.2f}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', va='bottom', fontsize=10)
    
    ax1.set_xlabel('Model', fontsize=12)
    ax1.set_ylabel('Peak Memory (GB)', fontsize=12)
    ax1.set_title('Peak Memory Usage', fontsize=14)
    ax1.set_xticks(x)
    ax1.set_xticklabels(model_names, rotation=45 if rotate_labels else 0,
                        ha='right' if rotate_labels else 'center')
    ax1.legend(loc='upper right')
    ax1.grid(True, alpha=0.3, axis='y')
    
    # Reduction factor chart
    ax2 = axes[1]
    colors = ['#3498db' if r >= 1 else '#e74c3c' for r in reduction_factors]
    bars = ax2.bar(x, reduction_factors, color=colors, edgecolor='black', linewidth=1)
    
    # Value labels removed for publication style
    
    ax2.axhline(y=1, color='gray', linestyle='--', alpha=0.5)
    ax2.set_xlabel('Model', fontsize=12)
    ax2.set_ylabel('Memory Reduction Factor', fontsize=12)
    ax2.set_title('Memory Reduction vs Original', fontsize=14)
    ax2.set_xticks(x)
    ax2.set_xticklabels(model_names, rotation=45 if rotate_labels else 0,
                        ha='right' if rotate_labels else 'center')
    ax2.grid(True, alpha=0.3, axis='y')
    
    fig.suptitle(title, fontsize=16, y=1.02)
    plt.tight_layout()
    
    if save_path:
        save_figure(fig, save_path)
    
    return fig


def plot_sequence_length_scaling(
    seq_lengths: List[int],
    original_memory: List[float],
    efficient_memory: List[float],
    original_throughput: Optional[List[float]] = None,
    efficient_throughput: Optional[List[float]] = None,
    title: str = "Scaling with Sequence Length",
    save_path: Optional[str] = None,
    efficient_label: Optional[str] = None,
) -> Any:
    """
    Create plot showing O(n^2) vs O(n) scaling behavior.
    
    Args:
        seq_lengths: Sequence lengths.
        original_memory: Original model memory at each length.
        efficient_memory: Efficient model memory at each length.
        original_throughput: Optional original throughput values.
        efficient_throughput: Optional efficient throughput values.
        title: Plot title.
        save_path: Path to save figure.
        efficient_label: Label for efficient model (default: 'Efficient').
        
    Returns:
        Matplotlib figure.
    """
    check_matplotlib()
    setup_style()
    
    # Default efficient label
    if efficient_label is None:
        efficient_label = 'Efficient'
    
    n_plots = 2 if original_throughput and efficient_throughput else 1
    fig, axes = plt.subplots(1, n_plots, figsize=(7 * n_plots, 5))
    
    if n_plots == 1:
        axes = [axes]
    
    # Memory scaling
    ax1 = axes[0]
    ax1.plot(seq_lengths, original_memory, 'o-', linewidth=2, markersize=8,
             color='#e74c3c', label='Original HF (O(n²))')
    ax1.plot(seq_lengths, efficient_memory, 's-', linewidth=2, markersize=8,
             color='#2ecc71', label=f'{efficient_label} (O(n))')
    
    ax1.set_xlabel('Sequence Length (tokens)', fontsize=12)
    ax1.set_ylabel('Peak Memory (GB)', fontsize=12)
    ax1.set_title('Memory vs Sequence Length', fontsize=14)
    ax1.legend(loc='upper left')
    ax1.grid(True, alpha=0.3)
    
    # Throughput scaling
    if n_plots > 1:
        ax2 = axes[1]
        ax2.plot(seq_lengths, original_throughput, 'o-', linewidth=2, markersize=8,
                 color='#e74c3c', label='Original HF')
        ax2.plot(seq_lengths, efficient_throughput, 's-', linewidth=2, markersize=8,
                 color='#2ecc71', label=efficient_label)
        
        ax2.set_xlabel('Sequence Length (tokens)', fontsize=12)
        ax2.set_ylabel('Throughput (seq/s)', fontsize=12)
        ax2.set_title('Throughput vs Sequence Length', fontsize=14)
        ax2.legend(loc='upper right')
        ax2.grid(True, alpha=0.3)
    
    fig.suptitle(title, fontsize=16, y=1.02)
    plt.tight_layout()
    
    if save_path:
        save_figure(fig, save_path)
    
    return fig


def plot_model_comparison_summary(
    results: Dict[str, Any],
    title: str = "Model Comparison Summary",
    save_path: Optional[str] = None,
) -> Any:
    """
    Create comprehensive comparison plot for multiple models.
    
    Args:
        results: Dictionary containing comparison results for each model.
        title: Plot title.
        save_path: Path to save figure.
        
    Returns:
        Matplotlib figure.
    """
    check_matplotlib()
    setup_style()
    
    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(2, 2, hspace=0.3, wspace=0.3)
    
    model_names = list(results.keys())
    
    # Extract data
    speedups = []
    memory_reductions = []
    original_throughputs = []
    efficient_throughputs = []
    original_memory = []
    efficient_memory = []
    
    for model_name in model_names:
        data = results[model_name].get('main', results[model_name])
        speedups.append(data.get('speedup_factor', data.get('speedup', 0)))
        memory_reductions.append(data.get('memory_reduction_factor', 1))
        original_throughputs.append(data.get('original_throughput_seq_per_sec', 0))
        efficient_throughputs.append(data.get('efficient_throughput_seq_per_sec', 0))
        original_memory.append(data.get('original_peak_memory_gb', 0))
        efficient_memory.append(data.get('efficient_peak_memory_gb', 0))
    
    x = np.arange(len(model_names))
    width = 0.35
    
    # Speedup comparison
    ax1 = fig.add_subplot(gs[0, 0])
    bars = ax1.bar(x, speedups, color='#3498db', edgecolor='black')
    # Value labels removed for publication style
    ax1.axhline(y=1, color='gray', linestyle='--', alpha=0.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(model_names)
    ax1.set_ylabel('Speedup Factor')
    ax1.set_title('Speedup vs Original')
    ax1.grid(True, alpha=0.3, axis='y')
    
    # Memory reduction
    ax2 = fig.add_subplot(gs[0, 1])
    bars = ax2.bar(x, memory_reductions, color='#9b59b6', edgecolor='black')
    # Value labels removed for publication style
    ax2.axhline(y=1, color='gray', linestyle='--', alpha=0.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels(model_names)
    ax2.set_ylabel('Memory Reduction Factor')
    ax2.set_title('Memory Reduction vs Original')
    ax2.grid(True, alpha=0.3, axis='y')
    
    # Throughput comparison
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.bar(x - width/2, original_throughputs, width, label='Original', color='#e74c3c', edgecolor='black')
    ax3.bar(x + width/2, efficient_throughputs, width, label='Efficient', color='#2ecc71', edgecolor='black')
    ax3.set_xticks(x)
    ax3.set_xticklabels(model_names)
    ax3.set_ylabel('Throughput (seq/s)')
    ax3.set_title('Throughput Comparison')
    ax3.legend()
    ax3.grid(True, alpha=0.3, axis='y')
    
    # Memory comparison
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.bar(x - width/2, original_memory, width, label='Original', color='#e74c3c', edgecolor='black')
    ax4.bar(x + width/2, efficient_memory, width, label='Efficient', color='#2ecc71', edgecolor='black')
    ax4.set_xticks(x)
    ax4.set_xticklabels(model_names)
    ax4.set_ylabel('Peak Memory (GB)')
    ax4.set_title('Memory Comparison')
    ax4.legend()
    ax4.grid(True, alpha=0.3, axis='y')
    
    fig.suptitle(title, fontsize=18, y=0.98)
    plt.tight_layout()
    
    if save_path:
        save_figure(fig, save_path)
    
    return fig


def generate_benchmark_figures(
    results: Dict[str, Any],
    output_dir: Union[str, Path],
    formats: List[str] = ['png', 'pdf'],
) -> List[str]:
    """
    Generate all benchmark figures from results.
    
    Args:
        results: Benchmark results dictionary.
        output_dir: Directory to save figures.
        formats: Output formats.
        
    Returns:
        List of saved figure paths.
    """
    check_matplotlib()
    
    output_path = Path(output_dir) / 'figures'
    output_path.mkdir(parents=True, exist_ok=True)
    
    saved_paths = []
    
    # Check if we have baseline comparison data
    if 'baseline_comparison' in results:
        comparison = results['baseline_comparison']
        
        if 'comparisons' in comparison:
            # Multi-model results
            model_names = []
            speedups = []
            memory_reductions = []
            original_throughputs = []
            efficient_throughputs = []
            original_memory = []
            efficient_memory = []
            
            for model_key, model_data in comparison['comparisons'].items():
                main_data = model_data.get('main', {})
                model_names.append(model_key.capitalize())
                speedups.append(main_data.get('speedup_factor', 0))
                memory_reductions.append(main_data.get('memory_reduction_factor', 1))
                original_throughputs.append(main_data.get('original_throughput_seq_per_sec', 0))
                efficient_throughputs.append(main_data.get('efficient_throughput_seq_per_sec', 0))
                original_memory.append(main_data.get('original_peak_memory_gb', 0))
                efficient_memory.append(main_data.get('efficient_peak_memory_gb', 0))
            
            # Speedup and memory reduction comparison figures - SKIPPED (not needed)
            # These figures have been disabled as they duplicate data from fig1_main_comparison
            pass
    
    # Generate summary figure if we have inference results
    # NOTE: benchmark_summary figure generation disabled - not needed
    # if 'inference' in results:
    #     fig = create_summary_figure(results, save_path=str(output_path / 'benchmark_summary'))
    #     saved_paths.extend([str(output_path / f'benchmark_summary.{fmt}') for fmt in formats])
    #     plt.close(fig)
        
        # Generate inference scaling figures if we have per-model data with scaling benchmarks
        try:
            from .publication_plots import generate_inference_scaling_figures
            # Check if the output_dir contains per-model subdirectories with scaling data
            scaling_paths = generate_inference_scaling_figures(output_dir, output_dir, formats)
            saved_paths.extend(scaling_paths)
        except Exception as e:
            print(f"Warning: Could not generate inference scaling figures: {e}")
    
    # Generate quantization figures if we have quantization_metrics data
    if 'quantization_metrics' in results:
        try:
            from .publication_plots import generate_quantization_metrics_figures
            quant_paths = generate_quantization_metrics_figures(results, output_dir, formats)
            saved_paths.extend(quant_paths)
        except Exception as e:
            print(f"Warning: Could not generate quantization figures: {e}")
    
    # Generate quantization embedding figures if we have quantization data in inference results
    # This checks for embedding cosine similarity analysis (not downstream task metrics)
    has_quant_embedding = False
    if 'inference' in results and isinstance(results['inference'], dict):
        for model_data in results['inference'].values():
            if isinstance(model_data, dict):
                benchmarks = model_data.get('benchmarks', {})
                if 'quantization' in benchmarks:
                    has_quant_embedding = True
                    break
    
    if has_quant_embedding:
        try:
            from .publication_plots import generate_quantization_embedding_figures
            quant_emb_paths = generate_quantization_embedding_figures(output_dir, output_dir, formats)
            saved_paths.extend(quant_emb_paths)
        except Exception as e:
            print(f"Warning: Could not generate quantization embedding figures: {e}")
    
    return saved_paths
