"""
Publication-ready visualization utilities for benchmark results.

This module generates high-quality figures suitable for academic publications:
- 300 DPI output for PNG and PDF
- Colorblind-friendly palette
- Inline improvement annotations (no separate annotation plots)
- Professional typography and styling

ESM-Efficient Paper Alignment:

For Speed/Memory Benchmarks (Fig 1A/1B style):
    - Original (BF16): Vanilla HuggingFace models with BF16, standard attention
    - Efficient (BF16): Optimized with BF16, FlashAttention, packing
    - Fair comparison: speedup comes from algorithmic optimizations, not precision

For Correctness Benchmarks (Fig 2A/2B style):
    - Original (FP32): Vanilla HuggingFace with FP32 (higher precision reference)
    - Efficient (BF16): Optimized with BF16
    - Quantized (8-bit, 4-bit): Further reduced precision variants

Figures:
1. Main Comparison Summary (1x3): Throughput, Memory, Latency (BF16 vs BF16)
2. Sequence Length Scaling (1x2): Performance vs sequence length
3. Batch Size Scaling (1x2): Performance vs batch size
4. Quantization Trade-offs (1x3): Memory, Speed, Accuracy (within BF16/8-bit/4-bit)
5. Correctness Scatter (Fig 2A): Pseudo-perplexity correlation
6. Quantization Distribution (Fig 2B): Metric deltas for quantization
"""

import json
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple, Union

import numpy as np

# Try to import matplotlib
try:
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    from matplotlib.lines import Line2D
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
    MODEL_DISPLAY_NAMES,
    VARIANT_STYLES,
    VARIANT_DISPLAY_NAMES,
    QUANT_HATCHES,
    QUANT_MARKERS,
    QUANT_DISPLAY_NAMES,
    PUBLICATION_RCPARAMS,
    BAR_DEFAULTS,
    apply_rcparams,
    get_model_color,
    get_model_display_name,
    normalize_quant_key,
    style_for,
    bar_style_for,
    scatter_style_for,
    create_model_legend,
    create_variant_legend,
    create_quant_legend,
    create_combined_legend,
    check_matplotlib as _check_matplotlib,
)


# =============================================================================
# Backward-compatible COLORS dict (for gradual migration)
# Model colors now come from MODEL_COLORS in plot_style
# =============================================================================
COLORS = {
    # Accent colors for annotations (kept for backward compatibility)
    'accent': '#00A087',        # Green for positive annotations
    'neutral': '#3C5488',       # Dark blue for neutral elements
    'base_model': '#7E6148',    # Brown for base model distinction
    'large_model': '#B09C85',   # Tan for large model distinction
    # Implementation comparison colors
    'original': '#E64B35',      # Vermillion/red - Original/Baseline implementations
    'efficient': '#4DBBD5',     # Teal/cyan - Efficient implementations
    # Quantization colors (for backward compatibility)
    'quantization': {
        'fp32': '#E64B35',      # Vermillion/red - FP32 (correctness baseline)
        'none': '#3C5488',      # Dark blue - BF16 (no quantization)
        'bf16': '#3C5488',      # Dark blue - BF16 (explicit)
        'fp16': '#3C5488',      # Dark blue - FP16
        '8bit': '#8491B4',      # Slate blue
        '4bit': '#F39B7F',      # Coral
        'fp8': '#9467bd',       # Purple - FP8
    },
    # Optimization colors (for training memory benchmark)
    'optimization': {
        'baseline': '#E64B35',      # Vermillion/red
        'flashattn': '#4DBBD5',     # Teal/cyan
        'checkpointing': '#00A087', # Accent green
        'lora': '#3C5488',          # Neutral blue
        'zero_offload': '#9467bd',  # Purple
        'all_combined': '#7E6148',  # Brown
    },
    # Metrics colors
    'metrics': {
        'accuracy': '#E64B35',      # Vermillion/red
        'f1': '#4DBBD5',            # Teal/cyan
        'auroc': '#00A087',         # Green
        'auprc': '#3C5488',         # Dark blue
        'loss': '#7E6148',          # Brown
    },
    # Model colors - now from centralized MODEL_COLORS
    **MODEL_COLORS,
}

# =============================================================================
# Line Styles (consistent across all plots)
# Uses VARIANT_STYLES from plot_style for original/efficient encoding
# =============================================================================
LINE_STYLES = {
    'original': VARIANT_STYLES['original']['linestyle'],      # Dashed for baseline/original models
    'efficient': VARIANT_STYLES['efficient']['linestyle'],    # Solid for efficient models
    'baseline_ref': ':',    # Dotted for reference lines (e.g., y=1)
    'train': '-',           # Solid for training curves
    'val': '--',            # Dashed for validation curves
}

# =============================================================================
# Bar Styling (consistent across all bar plots)
# Uses BAR_DEFAULTS from plot_style
# =============================================================================
BAR_STYLE = BAR_DEFAULTS.copy()

# MODEL_DISPLAY_NAMES and get_model_display_name are imported from plot_style


# =============================================================================
# Implementation Labels (ESM-Efficient Paper Alignment)
# =============================================================================

def get_implementation_labels(
    benchmark_type: str = 'speed_memory',
    original_precision: str = None,
    efficient_precision: str = 'bf16',
) -> Tuple[str, str]:
    """
    Get display labels for original and efficient implementations.
    
    For Speed/Memory Benchmarks (Fig 1 style):
        - Original: 'Original (BF16)'
        - Efficient: 'Efficient (BF16)'
        
    For Correctness Benchmarks (Fig 2 style):
        - Original: 'Original (FP32)'
        - Efficient: 'Efficient (BF16)'
    
    Args:
        benchmark_type: 'speed_memory' or 'correctness'
        original_precision: Override original precision (default: based on benchmark_type)
        efficient_precision: Efficient model precision (default: 'bf16')
        
    Returns:
        Tuple of (original_label, efficient_label)
    """
    # Determine original precision based on benchmark type
    if original_precision is not None:
        orig_prec = original_precision.upper()
    elif benchmark_type == 'correctness':
        orig_prec = 'FP32'
    else:
        orig_prec = 'BF16'
    
    eff_prec = efficient_precision.upper()
    
    original_label = f'Original ({orig_prec})'
    efficient_label = f'Efficient ({eff_prec})'
    
    return original_label, efficient_label


def get_quantization_label(quantization: Optional[str]) -> str:
    """
    Get display label for a quantization mode.
    
    Args:
        quantization: Quantization mode ('8bit', '4bit', 'fp8', None)
        
    Returns:
        Display label like 'BF16', '8-bit', '4-bit', 'FP8'
    """
    if quantization is None:
        return 'BF16'
    elif quantization == '8bit':
        return '8-bit'
    elif quantization == '4bit':
        return '4-bit'
    elif quantization == 'fp8':
        return 'FP8'
    else:
        return quantization.upper()


def parse_dataclass_string(s: str) -> Dict[str, Any]:
    """
    Parse string representation of a dataclass back to a dictionary.
    
    Handles formats like:
    "ClassName(key1=value1, key2='string', key3=None, ...)"
    
    Args:
        s: String representation of a dataclass.
        
    Returns:
        Dictionary with parsed key-value pairs.
    """
    import re
    import ast
    
    if not isinstance(s, str):
        return s  # Already a dict or other type
    
    # Check if it matches dataclass pattern
    match = re.match(r'^(\w+)\((.*)\)$', s.strip(), re.DOTALL)
    if not match:
        return {'_raw': s}  # Return as-is if not matching pattern
    
    class_name = match.group(1)
    content = match.group(2)
    
    result = {'_class': class_name}
    
    # Parse key=value pairs
    # Use a state machine to handle nested structures and quoted strings
    current_key = None
    current_value = []
    in_string = False
    string_char = None
    paren_depth = 0
    bracket_depth = 0
    brace_depth = 0
    
    i = 0
    chars = content + ','  # Add trailing comma to simplify parsing
    
    while i < len(chars):
        char = chars[i]
        
        if in_string:
            current_value.append(char)
            if char == '\\' and i + 1 < len(chars):
                # Handle escape sequences
                i += 1
                current_value.append(chars[i])
            elif char == string_char:
                in_string = False
        elif char in '"\'':
            in_string = True
            string_char = char
            current_value.append(char)
        elif char == '(':
            paren_depth += 1
            current_value.append(char)
        elif char == ')':
            paren_depth -= 1
            current_value.append(char)
        elif char == '[':
            bracket_depth += 1
            current_value.append(char)
        elif char == ']':
            bracket_depth -= 1
            current_value.append(char)
        elif char == '{':
            brace_depth += 1
            current_value.append(char)
        elif char == '}':
            brace_depth -= 1
            current_value.append(char)
        elif char == '=' and current_key is None and paren_depth == 0 and bracket_depth == 0 and brace_depth == 0:
            current_key = ''.join(current_value).strip()
            current_value = []
        elif char == ',' and paren_depth == 0 and bracket_depth == 0 and brace_depth == 0:
            if current_key is not None:
                value_str = ''.join(current_value).strip()
                # Try to parse the value
                try:
                    # Handle None
                    if value_str == 'None':
                        result[current_key] = None
                    # Handle booleans
                    elif value_str == 'True':
                        result[current_key] = True
                    elif value_str == 'False':
                        result[current_key] = False
                    # Try to parse as Python literal
                    else:
                        result[current_key] = ast.literal_eval(value_str)
                except (ValueError, SyntaxError):
                    # Keep as string if parsing fails
                    result[current_key] = value_str
            current_key = None
            current_value = []
        else:
            current_value.append(char)
        
        i += 1
    
    return result


def parse_dataclass_list(items: List[Any]) -> List[Dict[str, Any]]:
    """
    Parse a list of items that may contain dataclass string representations.
    
    Args:
        items: List of items (strings or dicts).
        
    Returns:
        List of dictionaries.
    """
    return [parse_dataclass_string(item) if isinstance(item, str) else item for item in items]


def detect_model_family(results: Dict[str, Any]) -> str:
    """
    Detect if results are for NT or GENALM models.
    
    Args:
        results: Benchmark results dictionary.
        
    Returns:
        'nt' for Nucleotide Transformer models, 'genalm' for GENA-LM models.
    """
    comparison = results.get('baseline_comparison', {})
    comparisons = comparison.get('comparisons', {})
    model_keys = list(comparisons.keys())
    
    # Check if any key starts with 'nt-'
    if any(k.startswith('nt-') for k in model_keys):
        return 'nt'
    return 'genalm'


def get_efficient_model_name(results: Dict[str, Any]) -> str:
    """
    Get appropriate efficient model name for labels based on model family.
    
    Args:
        results: Benchmark results dictionary.
        
    Returns:
        'EfficientNT' or 'EfficientGENALM' depending on model family.
    """
    family = detect_model_family(results)
    return 'EfficientNT' if family == 'nt' else 'EfficientGENALM'


def get_dashboard_title(results: Dict[str, Any]) -> str:
    """
    Get appropriate dashboard title based on model family.
    
    Args:
        results: Benchmark results dictionary.
        
    Returns:
        Dashboard title string.
    """
    family = detect_model_family(results)
    if family == 'nt':
        return 'EfficientNT Benchmark Dashboard'
    return 'EfficientGENALM Benchmark Dashboard'


def check_matplotlib():
    """Check if matplotlib is available."""
    if not MATPLOTLIB_AVAILABLE:
        raise ImportError(
            "matplotlib is required for visualization. "
            "Install with: pip install matplotlib"
        )


def setup_publication_style():
    """Set up publication-quality plotting style."""
    check_matplotlib()
    
    # Use a clean style base
    if SEABORN_AVAILABLE:
        sns.set_style("whitegrid")
        sns.set_context("paper", font_scale=1.1)
    
    plt.rcParams.update({
        # Figure
        'figure.dpi': 300,
        'savefig.dpi': 300,
        'figure.figsize': (7, 5),
        'figure.facecolor': 'white',
        'savefig.facecolor': 'white',
        'savefig.bbox': 'tight',
        'savefig.pad_inches': 0.1,
        
        # Font
        'font.family': 'sans-serif',
        'font.sans-serif': ['DejaVu Sans', 'Arial', 'Helvetica', 'sans-serif'],
        'font.size': 10,
        'axes.labelsize': 11,
        'axes.titlesize': 12,
        'axes.titleweight': 'bold',
        'xtick.labelsize': 9,
        'ytick.labelsize': 9,
        'legend.fontsize': 9,
        'legend.title_fontsize': 10,
        
        # Lines and markers
        'lines.linewidth': 2,
        'lines.markersize': 7,
        
        # Axes
        'axes.linewidth': 1.2,
        'axes.edgecolor': '#333333',
        'axes.labelcolor': '#333333',
        'axes.spines.top': False,
        'axes.spines.right': False,
        
        # Grid
        'axes.grid': True,
        'grid.alpha': 0.3,
        'grid.linewidth': 0.8,
        
        # Ticks
        'xtick.direction': 'out',
        'ytick.direction': 'out',
        'xtick.major.width': 1.2,
        'ytick.major.width': 1.2,
    })


def save_figure(
    fig: Any,
    path: Union[str, Path],
    formats: List[str] = ['png', 'pdf'],
    dpi: int = 300,
) -> List[str]:
    """
    Save figure in multiple formats at publication quality.
    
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
        fig.savefig(
            save_path, 
            format=fmt, 
            dpi=dpi, 
            bbox_inches='tight',
            facecolor='white',
            edgecolor='none'
        )
        saved_paths.append(str(save_path))
    
    return saved_paths


def add_improvement_annotation(
    ax: Any,
    x: float,
    y_bottom: float,
    y_top: float,
    text: str,
    color: str = '#00A087',
    fontsize: int = 9,
    offset: float = 0.02,
):
    """
    DEPRECATED: Improvement annotations removed for publication-quality figures.
    
    This function now does nothing. Speedup/reduction text annotations
    have been removed per publication style requirements.
    """
    pass  # No-op: annotations removed


def add_bar_value_label(
    ax: Any,
    bar: Any,
    value: float,
    fmt: str = '{:.1f}',
    color: str = 'black',
    fontsize: int = 8,
    va: str = 'bottom',
    offset: float = 0.01,
):
    """
    DEPRECATED: Value labels removed for publication-quality figures.
    
    This function now does nothing. Text annotations have been removed
    per publication style requirements.
    """
    pass  # No-op: annotations removed


# =============================================================================
# Figure 1: Main Comparison Summary (1x3 layout)
# =============================================================================
def plot_main_comparison(
    results: Dict[str, Any],
    save_path: Optional[str] = None,
    figsize: Optional[Tuple[float, float]] = None,
) -> Any:
    """
    Create main comparison figure with 3 panels: Throughput, Memory, Latency.
    
    Each panel shows model variants with Original vs Efficient bars,
    with improvement annotations above each pair. Supports both GENALM (2 sizes)
    and NT (5 sizes) models with automatic layout adjustment.
    
    Args:
        results: Benchmark results dictionary containing 'baseline_comparison'.
        save_path: Path to save figure (without extension).
        figsize: Figure size (width, height). If None, auto-calculated based on model count.
        
    Returns:
        Matplotlib figure.
    """
    check_matplotlib()
    setup_publication_style()
    
    # Extract data from baseline_comparison
    if 'baseline_comparison' not in results:
        raise ValueError("Results must contain 'baseline_comparison' key")
    
    comparison = results['baseline_comparison']
    if 'comparisons' not in comparison:
        raise ValueError("baseline_comparison must contain 'comparisons' key")
    
    comparisons = comparison['comparisons']
    model_names = list(comparisons.keys())
    num_models = len(model_names)
    
    # Get dynamic efficient model name based on model family
    efficient_name = get_efficient_model_name(results)
    
    # Extract metrics for each model
    data = {
        'models': [],
        'original_throughput': [],
        'efficient_throughput': [],
        'speedup': [],
        'original_memory': [],
        'efficient_memory': [],
        'memory_reduction': [],
        'original_latency': [],
        'efficient_latency': [],
        'latency_reduction': [],
        # Standard deviations for error bars
        'original_latency_std': [],
        'efficient_latency_std': [],
    }
    
    for model_key in model_names:
        main_data = comparisons[model_key].get('main', {})
        data['models'].append(get_model_display_name(model_key))
        data['original_throughput'].append(main_data.get('original_throughput_seq_per_sec', 0))
        data['efficient_throughput'].append(main_data.get('efficient_throughput_seq_per_sec', 0))
        data['speedup'].append(main_data.get('speedup_factor', 1))
        data['original_memory'].append(main_data.get('original_peak_memory_gb', 0))
        data['efficient_memory'].append(main_data.get('efficient_peak_memory_gb', 0))
        data['memory_reduction'].append(main_data.get('memory_reduction_factor', 1))
        data['original_latency'].append(main_data.get('original_latency_ms_per_seq', 0))
        data['efficient_latency'].append(main_data.get('efficient_latency_ms_per_seq', 0))
        data['latency_reduction'].append(main_data.get('latency_reduction_percent', 0))
        # Standard deviations (if available)
        data['original_latency_std'].append(main_data.get('original_std_latency_ms', 0))
        data['efficient_latency_std'].append(main_data.get('efficient_std_latency_ms', 0))
    
    # Calculate adaptive figure size and bar width based on number of models
    if figsize is None:
        fig_width = max(14, 3.5 * num_models)
        figsize = (fig_width, 4.5)
    
    # Adaptive bar width: narrower bars for more models
    width = min(0.35, 0.7 / max(2, num_models))
    
    # Create figure
    fig, axes = plt.subplots(1, 3, figsize=figsize)
    
    x = np.arange(len(data['models']))
    
    # Determine if we need rotated labels (for > 3 models or long names)
    rotate_labels = num_models > 3 or any(len(m) > 8 for m in data['models'])
    annotation_fontsize = 10 if num_models > 3 else 11
    
    # Panel 1: Throughput
    ax1 = axes[0]
    bars1_orig = ax1.bar(x - width/2, data['original_throughput'], width, 
                         label='Original (BF16)', color=COLORS['original'], 
                         edgecolor='black', linewidth=1)
    bars1_eff = ax1.bar(x + width/2, data['efficient_throughput'], width,
                        label='Efficient (BF16)', color=COLORS['efficient'],
                        edgecolor='black', linewidth=1)
    
    ax1.set_xlabel('Model')
    ax1.set_ylabel('Throughput (seq/s)')
    ax1.set_title('Inference Throughput')
    ax1.set_xticks(x)
    ax1.set_xticklabels(data['models'], rotation=45 if rotate_labels else 0, 
                        ha='right' if rotate_labels else 'center')
    
    # Add speedup annotations
    for i, (orig, eff, speedup) in enumerate(zip(
        data['original_throughput'], data['efficient_throughput'], data['speedup']
    )):
        add_improvement_annotation(
            ax1, x[i], orig, eff, f'{speedup:.2f}x',
            color=COLORS['accent'], fontsize=annotation_fontsize, offset=0.03
        )
    
    # Panel 2: Memory
    ax2 = axes[1]
    bars2_orig = ax2.bar(x - width/2, data['original_memory'], width,
                         color=COLORS['original'],
                         edgecolor='black', linewidth=1)
    bars2_eff = ax2.bar(x + width/2, data['efficient_memory'], width,
                        color=COLORS['efficient'],
                        edgecolor='black', linewidth=1)
    
    ax2.set_xlabel('Model')
    ax2.set_ylabel('Peak Memory (GB)')
    ax2.set_title('Peak Memory Usage')
    ax2.set_xticks(x)
    ax2.set_xticklabels(data['models'], rotation=45 if rotate_labels else 0,
                        ha='right' if rotate_labels else 'center')
    
    # Add memory reduction annotations
    for i, (orig, eff, reduction) in enumerate(zip(
        data['original_memory'], data['efficient_memory'], data['memory_reduction']
    )):
        add_improvement_annotation(
            ax2, x[i], eff, orig, f'{reduction:.2f}x',
            color=COLORS['accent'], fontsize=annotation_fontsize, offset=0.03
        )
    
    # Panel 3: Latency (with error bars if std data available)
    ax3 = axes[2]
    
    # Check if we have std data for error bars
    orig_std = data['original_latency_std'] if any(s > 0 for s in data['original_latency_std']) else None
    eff_std = data['efficient_latency_std'] if any(s > 0 for s in data['efficient_latency_std']) else None
    
    bars3_orig = ax3.bar(x - width/2, data['original_latency'], width,
                         yerr=orig_std, capsize=3 if orig_std else 0,
                         color=COLORS['original'],
                         edgecolor='black', linewidth=1)
    bars3_eff = ax3.bar(x + width/2, data['efficient_latency'], width,
                        yerr=eff_std, capsize=3 if eff_std else 0,
                        color=COLORS['efficient'],
                        edgecolor='black', linewidth=1)
    
    ax3.set_xlabel('Model')
    ax3.set_ylabel('Latency (ms/seq)')
    ax3.set_title('Inference Latency')
    ax3.set_xticks(x)
    ax3.set_xticklabels(data['models'], rotation=45 if rotate_labels else 0,
                        ha='right' if rotate_labels else 'center')
    
    # Add latency reduction annotations
    for i, (orig, eff, reduction) in enumerate(zip(
        data['original_latency'], data['efficient_latency'], data['latency_reduction']
    )):
        add_improvement_annotation(
            ax3, x[i], eff, orig, f'-{reduction:.1f}%',
            color=COLORS['accent'], fontsize=annotation_fontsize, offset=0.03
        )
    
    # Add single shared legend for all subplots
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 1.02),
               ncol=2, framealpha=0.9, fontsize=9)
    
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    
    if save_path:
        save_figure(fig, save_path)
    
    return fig


# =============================================================================
# Figure 2: Sequence Length Scaling (1x2 layout)
# =============================================================================
def plot_sequence_length_scaling(
    results: Dict[str, Any],
    save_path: Optional[str] = None,
    figsize: Optional[Tuple[float, float]] = None,
) -> Any:
    """
    Create sequence length scaling figure with 2 panels.
    
    Left: Throughput vs sequence length for both models (Original/Efficient)
    Right: Memory vs sequence length showing O(n^2) vs O(n) behavior
    
    Supports both GENALM (2 sizes) and NT (5 sizes) with automatic layout.
    
    Args:
        results: Benchmark results dictionary.
        save_path: Path to save figure.
        figsize: Figure size. If None, auto-calculated based on model count.
        
    Returns:
        Matplotlib figure.
    """
    check_matplotlib()
    setup_publication_style()
    
    comparison = results.get('baseline_comparison', {})
    comparisons = comparison.get('comparisons', {})
    num_models = len(comparisons)
    
    # Get dynamic efficient model name
    efficient_name = get_efficient_model_name(results)
    
    # Adaptive figure size for many models (need space for legend)
    if figsize is None:
        if num_models > 3:
            figsize = (16, 5)  # Wider for external legend
        else:
            figsize = (12, 5)
    
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    
    # Markers for different models
    model_markers = {
        'genalm-110m': 'o',
        'genalm-336m': 's',
        'nt-500m': 'p',
        'nt-2.5b': 'h',
    }
    
    # Model colors from centralized palette (same color for all variants)
    model_colors = MODEL_COLORS
    
    # Determine legend placement based on number of models
    external_legend = num_models > 3
    
    # Panel 1: Throughput vs Sequence Length
    ax1 = axes[0]
    
    for model_key, model_data in comparisons.items():
        seq_scaling = model_data.get('sequence_length_scaling', [])
        if not seq_scaling:
            continue
        
        seq_lengths = [d['seq_length'] for d in seq_scaling]
        orig_throughput = [d['original_throughput_seq_per_sec'] for d in seq_scaling]
        eff_throughput = [d['efficient_throughput_seq_per_sec'] for d in seq_scaling]
        speedups = [d['speedup_factor'] for d in seq_scaling]
        
        marker = model_markers.get(model_key, 'o')
        color = model_colors.get(model_key, COLORS['efficient'])
        
        # Original - dashed line
        ax1.plot(seq_lengths, orig_throughput, 
                 marker=marker, linestyle='--',
                 color=color, alpha=0.7,
                 label=f'{get_model_display_name(model_key)} Original')
        
        # Efficient - solid line
        ax1.plot(seq_lengths, eff_throughput,
                 marker=marker, linestyle='-',
                 color=color,
                 label=f'{get_model_display_name(model_key)} {efficient_name.replace("Efficient", "")}')
    
    ax1.set_xlabel('Sequence Length (bp)')
    ax1.set_ylabel('Throughput (seq/s)')
    ax1.set_title('Throughput vs Sequence Length')
    ax1.set_xscale('linear')
    
    # Panel 2: Memory vs Sequence Length
    ax2 = axes[1]
    
    for model_key, model_data in comparisons.items():
        seq_scaling = model_data.get('sequence_length_scaling', [])
        if not seq_scaling:
            continue
        
        seq_lengths = [d['seq_length'] for d in seq_scaling]
        orig_memory = [d['original_peak_memory_gb'] for d in seq_scaling]
        eff_memory = [d['efficient_peak_memory_gb'] for d in seq_scaling]
        mem_reductions = [d['memory_reduction_factor'] for d in seq_scaling]
        
        marker = model_markers.get(model_key, 'o')
        color = model_colors.get(model_key, COLORS['efficient'])
        
        # Original (O(n^2)) - dashed line
        ax2.plot(seq_lengths, orig_memory,
                 marker=marker, linestyle='--',
                 color=color, alpha=0.7,
                 label=f'{get_model_display_name(model_key)} Original')
        
        # Efficient (O(n)) - solid line
        ax2.plot(seq_lengths, eff_memory,
                 marker=marker, linestyle='-',
                 color=color,
                 label=f'{get_model_display_name(model_key)} {efficient_name.replace("Efficient", "")}')
    
    ax2.set_xlabel('Sequence Length (bp)')
    ax2.set_ylabel('Peak Memory (GB)')
    ax2.set_title('Memory vs Sequence Length')
    
    # Handle legend placement
    if external_legend:
        # Place legend outside plot area for many models
        ax1.legend(bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=7, framealpha=0.9)
        ax2.legend(bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=7, framealpha=0.9)
        plt.tight_layout(rect=[0, 0, 0.85, 1])
    else:
        ax1.legend(loc='upper right', framealpha=0.9, fontsize=8)
        ax2.legend(loc='upper left', framealpha=0.9, fontsize=8)
        plt.tight_layout()
    
    if save_path:
        save_figure(fig, save_path)
    
    return fig


# =============================================================================
# Figure 3: Batch Size Scaling (1x2 layout)
# =============================================================================
def plot_batch_size_scaling(
    results: Dict[str, Any],
    save_path: Optional[str] = None,
    figsize: Optional[Tuple[float, float]] = None,
) -> Any:
    """
    Create batch size scaling figure with 2 panels.
    
    Left: Throughput vs batch size
    Right: Speedup factor vs batch size (shows improvement increases with batch)
    
    Supports both GENALM (2 sizes) and NT (5 sizes) with automatic layout.
    
    Args:
        results: Benchmark results dictionary.
        save_path: Path to save figure.
        figsize: Figure size. If None, auto-calculated based on model count.
        
    Returns:
        Matplotlib figure.
    """
    check_matplotlib()
    setup_publication_style()
    
    comparison = results.get('baseline_comparison', {})
    comparisons = comparison.get('comparisons', {})
    num_models = len(comparisons)
    
    # Get dynamic efficient model name
    efficient_name = get_efficient_model_name(results)
    
    # Adaptive figure size for many models
    if figsize is None:
        if num_models > 3:
            figsize = (16, 5)  # Wider for external legend
        else:
            figsize = (12, 5)
    
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    
    # Model colors from centralized palette (same color for all variants)
    model_colors = MODEL_COLORS
    
    # Markers for different models
    model_markers = {
        'genalm-110m': 'o',
        'genalm-336m': 's',
        'nt-500m': 'p',
        'nt-2.5b': 'h',
    }
    
    # Determine legend placement
    external_legend = num_models > 3
    batch_sizes = None  # Will be set from first model data
    
    # Panel 1: Throughput vs Batch Size
    ax1 = axes[0]
    
    for model_key, model_data in comparisons.items():
        batch_scaling = model_data.get('batch_size_scaling', [])
        if not batch_scaling:
            continue
        
        batch_sizes = [d['batch_size'] for d in batch_scaling]
        orig_throughput = [d['original_throughput_seq_per_sec'] for d in batch_scaling]
        eff_throughput = [d['efficient_throughput_seq_per_sec'] for d in batch_scaling]
        
        marker = model_markers.get(model_key, 'o')
        color = model_colors.get(model_key, COLORS['efficient'])
        
        # Original - dashed line
        ax1.plot(batch_sizes, orig_throughput,
                 marker=marker, linestyle='--',
                 color=color, alpha=0.7,
                 label=f'{get_model_display_name(model_key)} Original')
        
        # Efficient - solid line
        ax1.plot(batch_sizes, eff_throughput,
                 marker=marker, linestyle='-',
                 color=color,
                 label=f'{get_model_display_name(model_key)} {efficient_name.replace("Efficient", "")}')
    
    ax1.set_xlabel('Batch Size')
    ax1.set_ylabel('Throughput (seq/s)')
    ax1.set_title('Throughput vs Batch Size')
    if batch_sizes:
        ax1.set_xscale('log', base=2)
        ax1.set_xticks(batch_sizes)
        ax1.set_xticklabels([str(b) for b in batch_sizes])
    
    # Panel 2: Memory vs Batch Size
    ax2 = axes[1]
    
    for model_key, model_data in comparisons.items():
        batch_scaling = model_data.get('batch_size_scaling', [])
        if not batch_scaling:
            continue
        
        batch_sizes = [d['batch_size'] for d in batch_scaling]
        orig_memory = [d['original_peak_memory_gb'] for d in batch_scaling]
        eff_memory = [d['efficient_peak_memory_gb'] for d in batch_scaling]
        
        marker = model_markers.get(model_key, 'o')
        color = model_colors.get(model_key, COLORS['neutral'])
        
        # Original - dashed line
        ax2.plot(batch_sizes, orig_memory,
                 marker=marker, linestyle='--',
                 color=color, alpha=0.7,
                 label=f'{get_model_display_name(model_key)} Original')
        
        # Efficient - solid line
        ax2.plot(batch_sizes, eff_memory,
                 marker=marker, linestyle='-',
                 color=color,
                 label=f'{get_model_display_name(model_key)} {efficient_name.replace("Efficient", "")}')
    
    ax2.set_xlabel('Batch Size')
    ax2.set_ylabel('Peak Memory (GB)')
    ax2.set_title('Memory vs Batch Size')
    if batch_sizes:
        ax2.set_xscale('log', base=2)
        ax2.set_xticks(batch_sizes)
        ax2.set_xticklabels([str(b) for b in batch_sizes])
    
    # Handle legend placement
    if external_legend:
        ax1.legend(bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=7, framealpha=0.9)
        ax2.legend(bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=7, framealpha=0.9)
        plt.tight_layout(rect=[0, 0, 0.85, 1])
    else:
        ax1.legend(loc='upper left', framealpha=0.9, fontsize=8)
        ax2.legend(loc='upper left', framealpha=0.9, fontsize=8)
        plt.tight_layout()
    
    if save_path:
        save_figure(fig, save_path)
    
    return fig


# =============================================================================
# Figure 4: Quantization Trade-offs (1x3 layout)
# =============================================================================
def plot_quantization_tradeoffs(
    results: Dict[str, Any],
    model_key: str = 'base',
    save_path: Optional[str] = None,
    figsize: Tuple[float, float] = (10, 4.5),
) -> Any:
    """
    Create quantization trade-offs figure with 2 panels.
    
    Panel 1: Memory usage (BF16/8bit/4bit)
    Panel 2: Embedding accuracy (cosine similarity)
    
    Args:
        results: Benchmark results dictionary.
        model_key: Which model to show ('base' or 'large').
        save_path: Path to save figure.
        figsize: Figure size.
        
    Returns:
        Matplotlib figure.
    """
    check_matplotlib()
    setup_publication_style()
    
    # Get quantization data from inference results
    inference = results.get('inference', {})
    
    # Handle both single-model and multi-model structures
    quant_data = None
    
    # First check if quantization data is in normalized results (top-level)
    if 'quantization' in results and isinstance(results['quantization'], dict):
        quant_data = results['quantization']
    # Check single-model structure: inference.quantization
    elif 'quantization' in inference and isinstance(inference['quantization'], dict):
        quant_data = inference['quantization']
    # Multi-model structure: inference.{model_key}.benchmarks.quantization
    elif model_key and model_key in inference:
        model_data = inference.get(model_key, {})
        if isinstance(model_data, dict):
            benchmarks = model_data.get('benchmarks', {})
            quant_data = benchmarks.get('quantization', {})
    
    if not quant_data:
        raise ValueError(f"No quantization data found for model '{model_key}'")
    
    # Try to get data from individual benchmark sections for all modes
    # This handles cases where 4bit/8bit failed but we still want to show the structure
    quant_benchmarks = quant_data.get('benchmarks', {})
    accuracy_data = quant_benchmarks.get('accuracy', {})
    speed_data = quant_benchmarks.get('speed', {})
    memory_data = quant_benchmarks.get('memory', {})
    
    # Also check summary for backward compatibility
    summary = quant_data.get('summary', [])
    
    # Standard order of quantization modes within efficient implementations:
    # 'none' = BF16 (efficient default, no quantization)
    # Note: Original baseline (FP32) is compared in baseline_comparison benchmarks
    mode_order = ['none', '8bit', '4bit']
    
    # Extract data for all modes
    quant_modes = []
    memory_values = []
    memory_reductions = []
    speed_changes = []
    accuracies = []
    throughputs = []
    valid_modes = []  # Track which modes have valid data
    
    for mode in mode_order:
        display_mode = mode.upper() if mode != 'none' else 'BF16'
        
        # Get memory data
        mem_info = memory_data.get(mode, {})
        peak_mem = mem_info.get('peak_memory_gb', 0)
        mem_reduction = mem_info.get('memory_reduction_vs_fp', 1)
        
        # Get speed data
        spd_info = speed_data.get(mode, {})
        throughput = spd_info.get('throughput_seq_per_sec', 0)
        speed_change = spd_info.get('speed_change_vs_fp_percent', 0)
        
        # Get accuracy data
        acc_info = accuracy_data.get(mode, {})
        cos_sim = acc_info.get('embedding_cosine_similarity', float('nan'))
        
        # Check if this mode has valid data (not all NaN/zero)
        import math
        has_valid_data = (peak_mem > 0 or throughput > 0) and not (math.isnan(cos_sim) if isinstance(cos_sim, float) else False)
        
        # Fall back to summary if individual benchmarks are missing
        if peak_mem == 0 and throughput == 0:
            for entry in summary:
                if (entry.get('quantization') or 'none') == mode:
                    peak_mem = entry.get('peak_memory_gb', 0)
                    mem_reduction = entry.get('memory_reduction_vs_fp', 1)
                    throughput = entry.get('throughput_seq_per_sec', 0)
                    speed_change = entry.get('speed_change_vs_fp_percent', 0)
                    cos_sim = entry.get('embedding_cosine_similarity', 1)
                    has_valid_data = True
                    break
        
        quant_modes.append(display_mode)
        memory_values.append(peak_mem if peak_mem > 0 else 0)
        memory_reductions.append(mem_reduction)
        speed_changes.append(speed_change)
        # Use 0 for NaN accuracies to avoid plotting issues
        accuracies.append(cos_sim if not (isinstance(cos_sim, float) and math.isnan(cos_sim)) else 0)
        throughputs.append(throughput)
        valid_modes.append(has_valid_data)
    
    # If no valid data at all, raise an error
    if not any(valid_modes):
        raise ValueError(f"No valid quantization data found for model '{model_key}'")
    
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    
    x = np.arange(len(quant_modes))
    
    # Bar colors - gray for modes with no data (order: none, 8bit, 4bit)
    bar_colors = []
    for i, mode in enumerate(['none', '8bit', '4bit']):
        if valid_modes[i]:
            bar_colors.append(COLORS['quantization'].get(mode, COLORS['neutral']))
        else:
            bar_colors.append('#CCCCCC')  # Gray for missing data
    
    # Panel 1: Memory
    ax1 = axes[0]
    bars1 = ax1.bar(x, memory_values, color=bar_colors, edgecolor='black', linewidth=1)
    
    # Add reduction annotations or "N/A" for missing data
    for i, (bar, reduction) in enumerate(zip(bars1, memory_reductions)):
        height = bar.get_height()
        if not valid_modes[i]:
            ax1.annotate(
                'N/A',
                xy=(bar.get_x() + bar.get_width()/2, 0.1),
                xytext=(0, 5), textcoords='offset points',
                ha='center', va='bottom',
                fontsize=10, fontweight='bold', color='gray',
            )
        elif reduction > 1:
            ax1.annotate(
                f'{reduction:.2f}x',
                xy=(bar.get_x() + bar.get_width()/2, height),
                xytext=(0, 5), textcoords='offset points',
                ha='center', va='bottom',
                fontsize=10, fontweight='bold', color=COLORS['accent'],
            )
    
    ax1.set_xlabel('Quantization Mode')
    ax1.set_ylabel('Peak Memory (GB)')
    ax1.set_title('Memory Usage')
    ax1.set_xticks(x)
    ax1.set_xticklabels(quant_modes)
    
    # Panel 2: Accuracy
    ax2 = axes[1]
    bars2 = ax2.bar(x, accuracies, color=bar_colors, edgecolor='black', linewidth=1)
    
    ax2.set_xlabel('Quantization Mode')
    ax2.set_ylabel('Cosine Similarity')
    ax2.set_title('Embedding Accuracy')
    ax2.set_xticks(x)
    ax2.set_xticklabels(quant_modes)
    ax2.set_ylim(0, 1.05)  # Adjusted to show 0 for N/A bars
    
    # Add value annotations or "N/A" for missing data
    for i, (bar, val) in enumerate(zip(bars2, accuracies)):
        if not valid_modes[i] or val == 0:
            ax2.annotate(
                'N/A',
                xy=(bar.get_x() + bar.get_width()/2, 0.05),
                xytext=(0, 5), textcoords='offset points',
                ha='center', va='bottom',
                fontsize=9, fontweight='bold', color='gray',
            )
        else:
            height = bar.get_height()
            ax2.annotate(
                f'{val:.4f}',
                xy=(bar.get_x() + bar.get_width()/2, height),
                xytext=(0, 3), textcoords='offset points',
                ha='center', va='bottom',
                fontsize=9,
            )
    
    # Add reference line for perfect accuracy
    ax2.axhline(y=1.0, color='gray', linestyle='--', alpha=0.5)
    
    fig.suptitle(f'Quantization Trade-offs ({get_model_display_name(model_key)} Model)', 
                 fontsize=14, fontweight='bold', y=1.02)
    
    plt.tight_layout()
    
    if save_path:
        save_figure(fig, save_path)
    
    return fig


# =============================================================================
# Figure 6: Downstream Task Results
# =============================================================================
def plot_downstream_results(
    results: Dict[str, Any],
    save_path: Optional[str] = None,
    figsize: Tuple[float, float] = (14, 10),
) -> Any:
    """
    Create downstream task performance figure with multiple panels.
    
    Panel 1: Classification tasks (Accuracy/F1)
    Panel 2: AU-ROC comparison
    Panel 3: AU-PRC comparison
    Panel 4: Regression metrics (correlation)
    
    Args:
        results: Benchmark results dictionary.
        save_path: Path to save figure.
        figsize: Figure size.
        
    Returns:
        Matplotlib figure.
    """
    check_matplotlib()
    setup_publication_style()
    
    downstream = results.get('downstream', {})
    if not downstream:
        raise ValueError("No downstream results found in results dictionary")
    
    # Extract metrics from each task
    task_data = {}
    
    # Define task categories
    classification_tasks = ['promoter', 'enhancer', 'classification']
    multilabel_tasks = ['tf_binding']
    regression_tasks = ['variant']
    
    for task_name, task_results in downstream.items():
        if not isinstance(task_results, dict):
            continue
            
        test_metrics = task_results.get('test_metrics', {})
        if not test_metrics:
            continue
            
        task_data[task_name] = {
            'config': task_results.get('config', {}),
            'test_metrics': test_metrics,
            'training_history': task_results.get('training_history', []),
            'training_time': task_results.get('training_time_seconds', 0),
        }
    
    if not task_data:
        raise ValueError("No valid downstream task data found")
    
    # Create figure with subplots
    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(2, 2, hspace=0.3, wspace=0.25)
    
    # Panel 1: Classification Accuracy/F1
    ax1 = fig.add_subplot(gs[0, 0])
    
    # Collect classification metrics
    clf_tasks = []
    clf_accuracy = []
    clf_f1 = []
    
    for task_name in classification_tasks + multilabel_tasks:
        if task_name in task_data:
            metrics = task_data[task_name]['test_metrics']
            display_name = task_name.replace('_', ' ').title()
            clf_tasks.append(display_name)
            clf_accuracy.append(metrics.get('accuracy', 0) * 100)  # Convert to %
            # Handle both regular F1 and micro/macro F1
            f1 = metrics.get('f1_score', metrics.get('micro_f1', 0))
            clf_f1.append(f1 * 100 if f1 else 0)
    
    if clf_tasks:
        x = np.arange(len(clf_tasks))
        width = 0.35
        
        bars1 = ax1.bar(x - width/2, clf_accuracy, width, label='Accuracy', 
                        color=COLORS['efficient'], edgecolor='black', linewidth=1)
        bars2 = ax1.bar(x + width/2, clf_f1, width, label='F1 Score',
                        color=COLORS['original'], edgecolor='black', linewidth=1)
        
        ax1.set_xlabel('Task')
        ax1.set_ylabel('Score (%)')
        ax1.set_title('Classification Performance')
        ax1.set_xticks(x)
        ax1.set_xticklabels(clf_tasks, rotation=45, ha='right')
        ax1.legend(loc='upper right', fontsize=9)
        ax1.set_ylim(0, 105)
        
        # Add value annotations
        for bar in bars1:
            height = bar.get_height()
            ax1.annotate(f'{height:.1f}',
                        xy=(bar.get_x() + bar.get_width()/2, height),
                        xytext=(0, 3), textcoords='offset points',
                        ha='center', va='bottom', fontsize=8)
        for bar in bars2:
            height = bar.get_height()
            ax1.annotate(f'{height:.1f}',
                        xy=(bar.get_x() + bar.get_width()/2, height),
                        xytext=(0, 3), textcoords='offset points',
                        ha='center', va='bottom', fontsize=8)
    else:
        ax1.text(0.5, 0.5, 'No classification tasks', 
                transform=ax1.transAxes, ha='center', va='center', fontsize=12)
    
    # Panel 2: AU-ROC
    ax2 = fig.add_subplot(gs[0, 1])
    
    auroc_tasks = []
    auroc_values = []
    
    for task_name, data in task_data.items():
        metrics = data['test_metrics']
        # Handle different AU-ROC key names
        auroc = metrics.get('auroc', metrics.get('micro_auroc', None))
        if auroc is not None and auroc > 0:
            display_name = task_name.replace('_', ' ').title()
            auroc_tasks.append(display_name)
            auroc_values.append(auroc)
    
    if auroc_tasks:
        x = np.arange(len(auroc_tasks))
        bars = ax2.bar(x, auroc_values, color=COLORS['efficient'], 
                      edgecolor='black', linewidth=1)
        
        ax2.set_xlabel('Task')
        ax2.set_ylabel('AU-ROC')
        ax2.set_title('Area Under ROC Curve')
        ax2.set_xticks(x)
        ax2.set_xticklabels(auroc_tasks, rotation=45, ha='right')
        ax2.set_ylim(0, 1.05)
        ax2.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5, label='Random')
        ax2.legend(loc='upper right', fontsize=9)
        
        # Add value annotations
        for bar in bars:
            height = bar.get_height()
            ax2.annotate(f'{height:.3f}',
                        xy=(bar.get_x() + bar.get_width()/2, height),
                        xytext=(0, 3), textcoords='offset points',
                        ha='center', va='bottom', fontsize=9, fontweight='bold')
    else:
        ax2.text(0.5, 0.5, 'No AU-ROC data', 
                transform=ax2.transAxes, ha='center', va='center', fontsize=12)
    
    # Panel 3: AU-PRC
    ax3 = fig.add_subplot(gs[1, 0])
    
    auprc_tasks = []
    auprc_values = []
    
    for task_name, data in task_data.items():
        metrics = data['test_metrics']
        auprc = metrics.get('auprc', metrics.get('micro_auprc', None))
        if auprc is not None and auprc > 0:
            display_name = task_name.replace('_', ' ').title()
            auprc_tasks.append(display_name)
            auprc_values.append(auprc)
    
    if auprc_tasks:
        x = np.arange(len(auprc_tasks))
        bars = ax3.bar(x, auprc_values, color=COLORS['accent'], 
                      edgecolor='black', linewidth=1)
        
        ax3.set_xlabel('Task')
        ax3.set_ylabel('AU-PRC')
        ax3.set_title('Area Under Precision-Recall Curve')
        ax3.set_xticks(x)
        ax3.set_xticklabels(auprc_tasks, rotation=45, ha='right')
        ax3.set_ylim(0, 1.05)
        
        # Add value annotations
        for bar in bars:
            height = bar.get_height()
            ax3.annotate(f'{height:.3f}',
                        xy=(bar.get_x() + bar.get_width()/2, height),
                        xytext=(0, 3), textcoords='offset points',
                        ha='center', va='bottom', fontsize=9, fontweight='bold')
    else:
        ax3.text(0.5, 0.5, 'No AU-PRC data', 
                transform=ax3.transAxes, ha='center', va='center', fontsize=12)
    
    # Panel 4: Regression metrics (Spearman/Pearson correlation)
    ax4 = fig.add_subplot(gs[1, 1])
    
    reg_tasks = []
    spearman_values = []
    pearson_values = []
    
    for task_name, data in task_data.items():
        metrics = data['test_metrics']
        spearman = metrics.get('spearman_correlation', None)
        pearson = metrics.get('pearson_correlation', None)
        
        if spearman is not None or pearson is not None:
            display_name = task_name.replace('_', ' ').title()
            reg_tasks.append(display_name)
            spearman_values.append(spearman if spearman is not None else 0)
            pearson_values.append(pearson if pearson is not None else 0)
    
    if reg_tasks:
        x = np.arange(len(reg_tasks))
        width = 0.35
        
        bars1 = ax4.bar(x - width/2, spearman_values, width, label='Spearman', 
                        color=COLORS['neutral'], edgecolor='black', linewidth=1)
        bars2 = ax4.bar(x + width/2, pearson_values, width, label='Pearson',
                        color=COLORS['base_model'], edgecolor='black', linewidth=1)
        
        ax4.set_xlabel('Task')
        ax4.set_ylabel('Correlation')
        ax4.set_title('Variant Effect Prediction (Correlation)')
        ax4.set_xticks(x)
        ax4.set_xticklabels(reg_tasks, rotation=45, ha='right')
        ax4.legend(loc='upper right', fontsize=9)
        ax4.set_ylim(-0.2, 1.05)
        ax4.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
        
        # Add value annotations
        for bar, val in zip(bars1, spearman_values):
            height = bar.get_height()
            ax4.annotate(f'{val:.3f}',
                        xy=(bar.get_x() + bar.get_width()/2, max(height, 0)),
                        xytext=(0, 3), textcoords='offset points',
                        ha='center', va='bottom', fontsize=8)
        for bar, val in zip(bars2, pearson_values):
            height = bar.get_height()
            ax4.annotate(f'{val:.3f}',
                        xy=(bar.get_x() + bar.get_width()/2, max(height, 0)),
                        xytext=(0, 3), textcoords='offset points',
                        ha='center', va='bottom', fontsize=8)
    else:
        ax4.text(0.5, 0.5, 'No regression tasks', 
                transform=ax4.transAxes, ha='center', va='center', fontsize=12)
    
    fig.suptitle('Downstream Task Performance', fontsize=14, fontweight='bold', y=1.02)
    
    plt.tight_layout()
    
    if save_path:
        save_figure(fig, save_path)
    
    return fig


def plot_training_curves(
    results: Dict[str, Any],
    save_path: Optional[str] = None,
    figsize: Tuple[float, float] = (14, 8),
) -> Any:
    """
    Create training curves figure showing loss and metrics over epochs.
    
    Args:
        results: Benchmark results dictionary.
        save_path: Path to save figure.
        figsize: Figure size.
        
    Returns:
        Matplotlib figure.
    """
    check_matplotlib()
    setup_publication_style()
    
    downstream = results.get('downstream', {})
    if not downstream:
        raise ValueError("No downstream results found in results dictionary")
    
    # Collect tasks with training history
    tasks_with_history = {}
    for task_name, task_results in downstream.items():
        if not isinstance(task_results, dict):
            continue
        history = task_results.get('training_history', [])
        if history:
            tasks_with_history[task_name] = history
    
    if not tasks_with_history:
        raise ValueError("No training history found in downstream results")
    
    num_tasks = len(tasks_with_history)
    cols = min(3, num_tasks)
    rows = (num_tasks + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(figsize[0], figsize[1] * rows / 2))
    if num_tasks == 1:
        axes = np.array([[axes]])
    elif rows == 1:
        axes = axes.reshape(1, -1)
    
    task_colors = {
        'promoter': COLORS['efficient'],
        'enhancer': COLORS['original'],
        'tf_binding': COLORS['accent'],
        'variant': COLORS['neutral'],
        'classification': COLORS['base_model'],
    }
    
    for idx, (task_name, history) in enumerate(tasks_with_history.items()):
        row, col = idx // cols, idx % cols
        ax = axes[row, col] if rows > 1 else axes[0, col]
        
        epochs = [h['epoch'] for h in history]
        train_loss = [h.get('train_loss', 0) for h in history]
        val_loss = [h.get('val_loss', 0) for h in history]
        
        color = task_colors.get(task_name, COLORS['neutral'])
        
        ax.plot(epochs, train_loss, '-o', color=color, label='Train Loss', 
                linewidth=2, markersize=6)
        ax.plot(epochs, val_loss, '--s', color=color, label='Val Loss', 
                linewidth=2, markersize=6, alpha=0.7)
        
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Loss')
        ax.set_title(task_name.replace('_', ' ').title())
        ax.legend(loc='upper right', fontsize=8)
        ax.grid(True, alpha=0.3)
    
    # Hide empty subplots
    for idx in range(num_tasks, rows * cols):
        row, col = idx // cols, idx % cols
        ax = axes[row, col] if rows > 1 else axes[0, col]
        ax.set_visible(False)
    
    fig.suptitle('Training Curves', fontsize=14, fontweight='bold', y=1.02)
    
    plt.tight_layout()
    
    if save_path:
        save_figure(fig, save_path)
    
    return fig


def plot_memory_ablation(
    results: Dict[str, Any],
    save_path: Optional[str] = None,
    figsize: Tuple[float, float] = (10, 6),
) -> Any:
    """
    Create memory ablation figure showing peak memory for all models.
    
    Shows peak memory at each optimization stage with models as different colors:
    - X-axis: Baseline, +FlashAttention, +Checkpointing, +DeepSpeed
    - Each model is a different color (line plot with markers)
    
    Args:
        results: Benchmark results dictionary.
        save_path: Path to save figure.
        figsize: Figure size.
        
    Returns:
        Matplotlib figure.
    """
    check_matplotlib()
    setup_publication_style()
    
    # Look for memory ablation data
    memory_ablation = results.get('memory_ablation', {})
    
    # Also check inference.memory_ablation
    if not memory_ablation:
        inference = results.get('inference', {})
        memory_ablation = inference.get('memory_ablation', {})
    
    if not memory_ablation:
        raise ValueError("No memory ablation data found in results")
    
    # Configuration order and display names
    config_order = ['baseline', 'flash_attn', 'checkpointing', 'zero_offload']
    config_to_display = {
        'baseline': 'Baseline',
        'flash_attn': '+ FlashAttention',
        'checkpointing': '+ Checkpointing',
        'zero_offload': '+ DeepSpeed',
    }
    
    # Use centralized MODEL_COLORS for consistent coloring across all figures
    # Same colors as latency_scaling, speed_scaling, memory_scaling
    model_colors = MODEL_COLORS
    
    # Markers for each model (same as other scaling figures)
    model_markers = {
        'genalm-110m': 'o',
        'genalm-336m': 's',
        'nt-500m': '^',
        'nt-2.5b': 'D',
    }
    
    # Group data by model and config
    # Structure: {model_alias: {config_name: peak_memory_gb}}
    model_data = {}
    
    if isinstance(memory_ablation, list):
        for entry in memory_ablation:
            model = entry.get('model_alias', 'unknown')
            config = entry.get('config_name', '')
            peak_mem = entry.get('peak_memory_gb', 0)
            
            if model not in model_data:
                model_data[model] = {}
            model_data[model][config] = peak_mem
    elif isinstance(memory_ablation, dict):
        # Handle dict format (single model case)
        for config in config_order:
            if config in memory_ablation:
                if 'single_model' not in model_data:
                    model_data['single_model'] = {}
                model_data['single_model'][config] = memory_ablation[config].get('peak_memory_gb', 0)
    
    if not model_data:
        raise ValueError("No memory ablation data found")
    
    # Get list of models in consistent order using MODEL_ORDER
    all_models = list(model_data.keys())
    models = [m for m in MODEL_ORDER if m in all_models] + \
             [m for m in all_models if m not in MODEL_ORDER]
    
    configs_present = []
    for config in config_order:
        if any(config in model_data[m] for m in models):
            configs_present.append(config)
    
    if not configs_present:
        raise ValueError("No valid configuration data found")
    
    # Create figure
    fig, ax = plt.subplots(figsize=figsize)
    
    n_configs = len(configs_present)
    x = np.arange(n_configs)
    
    # Plot lines for each model using centralized colors
    for i, model in enumerate(models):
        memories = [model_data[model].get(config, 0) for config in configs_present]
        # Use MODEL_COLORS (same as latency_scaling)
        color = model_colors.get(model, f'C{i}')
        marker = model_markers.get(model, 'o')
        
        ax.plot(x, memories, marker=marker, markersize=10, linewidth=2.5,
                label=get_model_display_name(model), color=color)
    
    # Y-axis label only
    ax.set_ylabel('Peak Memory (GB)', fontsize=12, fontweight='bold')
    
    # X-axis ticks (no title)
    stage_labels = [config_to_display.get(c, c) for c in configs_present]
    ax.set_xticks(x)
    ax.set_xticklabels(stage_labels, fontsize=11)
    
    # Legend
    ax.legend(loc='upper right', fontsize=10)
    
    # Grid for readability
    ax.yaxis.grid(True, linestyle='--', alpha=0.7)
    ax.set_axisbelow(True)
    
    plt.tight_layout()
    
    if save_path:
        save_figure(fig, save_path)
    
    return fig


def plot_training_time_comparison(
    results: Dict[str, Any],
    save_path: Optional[str] = None,
    figsize: Tuple[float, float] = (10, 6),
) -> Any:
    """
    Create training time comparison figure.
    
    Shows training time for different configurations:
    - Baseline vs Efficient
    - With/without checkpointing
    - With/without DeepSpeed
    
    Args:
        results: Benchmark results dictionary.
        save_path: Path to save figure.
        figsize: Figure size.
        
    Returns:
        Matplotlib figure.
    """
    check_matplotlib()
    setup_publication_style()
    
    # Look for training time data
    training_time = results.get('training_time', {})
    
    # Also check downstream.training_time
    if not training_time:
        downstream = results.get('downstream', {})
        training_time = downstream.get('training_time', {})
    
    if not training_time:
        # Extract from individual downstream tasks
        downstream = results.get('downstream', {})
        task_times = {}
        for task_name, task_results in downstream.items():
            if isinstance(task_results, dict):
                time_sec = task_results.get('training_time_seconds', 0)
                if time_sec > 0:
                    task_times[task_name] = time_sec
        
        if task_times:
            fig, ax = plt.subplots(figsize=figsize)
            
            tasks = list(task_times.keys())
            times = list(task_times.values())
            
            x = np.arange(len(tasks))
            bars = ax.bar(x, times, color=COLORS['efficient'], 
                         edgecolor='black', linewidth=1)
            
            ax.set_xlabel('Task')
            ax.set_ylabel('Training Time (seconds)')
            ax.set_title('Training Time by Task')
            ax.set_xticks(x)
            ax.set_xticklabels([t.replace('_', ' ').title() for t in tasks], 
                              rotation=45, ha='right')
            
            # Add value annotations
            for bar in bars:
                height = bar.get_height()
                ax.annotate(f'{height:.1f}s',
                           xy=(bar.get_x() + bar.get_width()/2, height),
                           xytext=(0, 3), textcoords='offset points',
                           ha='center', va='bottom', fontsize=9)
            
            plt.tight_layout()
            
            if save_path:
                save_figure(fig, save_path)
            
            return fig
    
    if not training_time:
        raise ValueError("No training time data found in results")
    
    # Handle list-based structure from training_time.py benchmark
    if isinstance(training_time, list):
        # Group by implementation (baseline vs efficient)
        baseline_times = []
        efficient_times = []
        labels = []
        
        seen = set()
        for entry in training_time:
            impl = entry.get('implementation', '')
            model = entry.get('model_alias', entry.get('model_name', ''))
            key = (model, impl)
            if key in seen:
                continue
            seen.add(key)
            
            time_s = entry.get('epoch_time_s', 0)
            if impl == 'baseline':
                baseline_times.append(time_s)
                if model not in labels:
                    labels.append(model)
            elif impl == 'efficient':
                efficient_times.append(time_s)
        
        if baseline_times or efficient_times:
            fig, ax = plt.subplots(figsize=figsize)
            
            x = np.arange(len(labels))
            width = 0.35
            
            if baseline_times:
                bars1 = ax.bar(x - width/2, baseline_times, width, 
                              label='Baseline (Full Fine-tuning)', 
                              color=COLORS['original'], edgecolor='black', linewidth=1)
            if efficient_times:
                bars2 = ax.bar(x + width/2, efficient_times, width, 
                              label='Efficient (LoRA + Checkpointing)',
                              color=COLORS['efficient'], edgecolor='black', linewidth=1)
            
            ax.set_xlabel('Model')
            ax.set_ylabel('Time per Epoch (seconds)')
            ax.set_title('Training Time Comparison\n(Note: Efficient trades speed for memory reduction)')
            ax.set_xticks(x)
            ax.set_xticklabels([get_model_display_name(l) for l in labels], rotation=45, ha='right')
            ax.legend(loc='upper left', fontsize=9)
            
            # Add speedup/slowdown annotations
            if baseline_times and efficient_times and len(baseline_times) == len(efficient_times):
                for i, (b, e) in enumerate(zip(baseline_times, efficient_times)):
                    if e > 0 and b > 0:
                        ratio = b / e
                        if ratio >= 1:
                            # Efficient is faster
                            text = f'{ratio:.1f}x faster'
                            color = COLORS['efficient']
                        else:
                            # Efficient is slower (trades speed for memory)
                            text = f'{1/ratio:.1f}x slower'
                            color = COLORS['original']
                        ax.annotate(text,
                                   xy=(x[i], max(b, e)),
                                   xytext=(0, 10), textcoords='offset points',
                                   ha='center', va='bottom', fontsize=8,
                                   fontweight='bold', color=color)
            
            plt.tight_layout()
            
            if save_path:
                save_figure(fig, save_path)
            
            return fig
    
    # Handle dict with configurations key
    configs = training_time.get('configurations', [])
    if not configs:
        raise ValueError("No training time configurations found")
    
    fig, ax = plt.subplots(figsize=figsize)
    
    config_names = [c.get('name', f'Config {i}') for i, c in enumerate(configs)]
    times = [c.get('epoch_time_seconds', c.get('time_seconds', c.get('epoch_time_s', 0))) for c in configs]
    
    x = np.arange(len(config_names))
    colors = [COLORS['original'] if 'baseline' in c.get('name', '').lower() 
              else COLORS['efficient'] for c in configs]
    
    bars = ax.bar(x, times, color=colors, edgecolor='black', linewidth=1)
    
    ax.set_xlabel('Configuration')
    ax.set_ylabel('Time per Epoch (seconds)')
    ax.set_title('Training Time Comparison')
    ax.set_xticks(x)
    ax.set_xticklabels(config_names, rotation=45, ha='right')
    
    # Add value annotations
    for bar in bars:
        height = bar.get_height()
        ax.annotate(f'{height:.1f}s',
                   xy=(bar.get_x() + bar.get_width()/2, height),
                   xytext=(0, 3), textcoords='offset points',
                   ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    
    if save_path:
        save_figure(fig, save_path)
    
    return fig


def plot_lora_ablation(
    results: Dict[str, Any],
    save_path: Optional[str] = None,
    figsize: Tuple[float, float] = (14, 10),
) -> Any:
    """
    Create LoRA ablation figure showing accuracy vs efficiency trade-offs.
    
    Args:
        results: Benchmark results dictionary.
        save_path: Path to save figure.
        figsize: Figure size.
        
    Returns:
        Matplotlib figure.
    """
    check_matplotlib()
    setup_publication_style()
    
    # Look for LoRA ablation data
    lora_ablation = results.get('lora_ablation', {})
    
    if not lora_ablation:
        # Check nested locations
        downstream = results.get('downstream', {})
        lora_ablation = downstream.get('lora_ablation', {})
    
    if not lora_ablation:
        raise ValueError("No LoRA ablation data found in results")
    
    ablation_results = lora_ablation.get('ablation_results', [])
    if not ablation_results:
        raise ValueError("No ablation results found")
    
    # Filter out errors
    valid_results = [r for r in ablation_results if 'error' not in r]
    if not valid_results:
        raise ValueError("All ablation results contain errors")
    
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    
    # Extract data
    ranks = [r['config']['rank'] for r in valid_results]
    alphas = [r['config']['alpha'] for r in valid_results]
    accuracies = [r.get('best_val_accuracy', 0) for r in valid_results]
    trainable_ratios = [r.get('trainable_ratio', 0) for r in valid_results]
    training_times = [r.get('training_time_seconds', 0) for r in valid_results]
    peak_memories = [r.get('peak_memory_gb', 0) for r in valid_results]
    
    # Panel 1: Accuracy by Rank
    ax1 = axes[0, 0]
    unique_ranks = sorted(set(ranks))
    rank_accs = {r: [] for r in unique_ranks}
    for rank, acc in zip(ranks, accuracies):
        rank_accs[rank].append(acc)
    
    means = [np.mean(rank_accs[r]) for r in unique_ranks]
    stds = [np.std(rank_accs[r]) for r in unique_ranks]
    
    x = np.arange(len(unique_ranks))
    bars = ax1.bar(x, means, yerr=stds, capsize=5, color=COLORS['efficient'],
                   edgecolor='black', linewidth=1)
    ax1.set_xlabel('LoRA Rank')
    ax1.set_ylabel('Accuracy')
    ax1.set_title('Accuracy by LoRA Rank')
    ax1.set_xticks(x)
    ax1.set_xticklabels(unique_ranks)
    
    # Panel 2: Accuracy by Alpha
    ax2 = axes[0, 1]
    unique_alphas = sorted(set(alphas))
    alpha_accs = {a: [] for a in unique_alphas}
    for alpha, acc in zip(alphas, accuracies):
        alpha_accs[alpha].append(acc)
    
    means = [np.mean(alpha_accs[a]) for a in unique_alphas]
    stds = [np.std(alpha_accs[a]) for a in unique_alphas]
    
    x = np.arange(len(unique_alphas))
    bars = ax2.bar(x, means, yerr=stds, capsize=5, color=COLORS['original'],
                   edgecolor='black', linewidth=1)
    ax2.set_xlabel('Alpha')
    ax2.set_ylabel('Accuracy')
    ax2.set_title('Accuracy by Alpha Value')
    ax2.set_xticks(x)
    ax2.set_xticklabels(unique_alphas)
    
    # Panel 3: Accuracy vs Trainable Parameters (Pareto)
    ax3 = axes[1, 0]
    scatter = ax3.scatter(trainable_ratios, accuracies, c=ranks, cmap='viridis',
                         s=100, edgecolors='black', linewidth=0.5)
    ax3.set_xlabel('Trainable Parameters (%)')
    ax3.set_ylabel('Accuracy')
    ax3.set_title('Efficiency vs Accuracy Trade-off')
    plt.colorbar(scatter, ax=ax3, label='Rank')
    
    # Panel 4: Training Time vs Peak Memory
    ax4 = axes[1, 1]
    scatter = ax4.scatter(training_times, peak_memories, c=ranks, cmap='viridis',
                         s=100, edgecolors='black', linewidth=0.5)
    ax4.set_xlabel('Training Time (s)')
    ax4.set_ylabel('Peak Memory (GB)')
    ax4.set_title('Resource Usage by Configuration')
    plt.colorbar(scatter, ax=ax4, label='Rank')
    
    fig.suptitle('LoRA Ablation Study', fontsize=14, fontweight='bold', y=1.02)
    
    plt.tight_layout()
    
    if save_path:
        save_figure(fig, save_path)
    
    return fig


def plot_perplexity_comparison(
    results: Dict[str, Any],
    save_path: Optional[str] = None,
    figsize: Tuple[float, float] = (12, 5),
) -> Any:
    """
    Create perplexity comparison figure.
    
    Shows pseudo-perplexity values for original vs efficient implementations
    to validate implementation correctness.
    
    Args:
        results: Benchmark results dictionary.
        save_path: Path to save figure.
        figsize: Figure size.
        
    Returns:
        Matplotlib figure.
    """
    check_matplotlib()
    setup_publication_style()
    
    # Look for perplexity data - handle multiple formats
    perplexity = results.get('perplexity', {})
    
    # Also check inference.perplexity
    if not perplexity:
        inference = results.get('inference', {})
        perplexity = inference.get('perplexity', {})
    
    # Handle flat format where 'original' and 'efficient' are at top level
    if not perplexity and 'original' in results and 'efficient' in results:
        perplexity = results
    
    if not perplexity:
        raise ValueError("No perplexity data found in results")
    
    original = perplexity.get('original', {})
    efficient = perplexity.get('efficient', {})
    comparison = perplexity.get('comparison', {})
    
    if not original or not efficient:
        raise ValueError("Missing original or efficient perplexity results")
    
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    
    # Panel 1: Box plot comparison of perplexity distributions
    ax1 = axes[0]
    
    orig_ppl = original.get('perplexities', [])
    eff_ppl = efficient.get('perplexities', [])
    
    if orig_ppl and eff_ppl:
        # Filter out infinities
        orig_ppl = [p for p in orig_ppl if np.isfinite(p)]
        eff_ppl = [p for p in eff_ppl if np.isfinite(p)]
        
        bp = ax1.boxplot([orig_ppl, eff_ppl], 
                        labels=['Original (FP32)', 'Efficient (BF16)'],
                        patch_artist=True)
        
        bp['boxes'][0].set_facecolor(COLORS['original'])
        bp['boxes'][1].set_facecolor(COLORS['efficient'])
        
        ax1.set_ylabel('Pseudo-Perplexity')
        ax1.set_title('Perplexity Distribution')
        
        # Add mean annotations
        for i, (data, label) in enumerate([(orig_ppl, 'Original (FP32)'), (eff_ppl, 'Efficient (BF16)')]):
            mean_val = np.mean(data)
            ax1.annotate(f'μ={mean_val:.2f}',
                        xy=(i + 1, mean_val),
                        xytext=(10, 0), textcoords='offset points',
                        ha='left', va='center', fontsize=9,
                        color=COLORS['accent'], fontweight='bold')
    
    # Panel 2: Scatter plot showing correlation
    ax2 = axes[1]
    
    if orig_ppl and eff_ppl and len(orig_ppl) == len(eff_ppl):
        ax2.scatter(orig_ppl, eff_ppl, alpha=0.6, c=COLORS['neutral'], 
                   edgecolors='black', linewidth=0.5)
        
        # Add diagonal line (perfect correlation)
        min_val = min(min(orig_ppl), min(eff_ppl))
        max_val = max(max(orig_ppl), max(eff_ppl))
        ax2.plot([min_val, max_val], [min_val, max_val], 'k--', alpha=0.5, label='y=x')
        
        ax2.set_xlabel('Original HF Perplexity')
        ax2.set_ylabel('Efficient Perplexity')
        ax2.set_title('Implementation Comparison')
        ax2.legend(loc='upper left', fontsize=9)
        
        # Add correlation annotation
        corr = comparison.get('correlation', 0)
        mse = comparison.get('mse', 0)
        ax2.annotate(f'r = {corr:.4f}\nMSE = {mse:.6f}',
                    xy=(0.98, 0.02), xycoords='axes fraction',
                    ha='right', va='bottom', fontsize=10,
                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    fig.suptitle('Pseudo-Perplexity Validation', fontsize=14, fontweight='bold', y=1.02)
    
    plt.tight_layout()
    
    if save_path:
        save_figure(fig, save_path)
    
    return fig


def plot_perplexity_multi_model_2x2(
    results: Dict[str, Any],
    save_path: Optional[str] = None,
    figsize: Tuple[float, float] = (12, 10),
) -> Any:
    """
    Create a 2x2 subplot showing perplexity comparison for 4 models.
    
    Each subplot shows efficient vs original perplexity scatter plot for one model.
    Only shows correlation coefficient (r), no MSE, no y=x line.
    Model name and size appear as subplot title.
    No overall figure title.
    
    Args:
        results: Benchmark results dictionary with multi-model perplexity data.
        save_path: Path to save figure.
        figsize: Figure size.
        
    Returns:
        Matplotlib figure.
    """
    check_matplotlib()
    setup_publication_style()
    
    # Get perplexity data
    perplexity = results.get('perplexity', {})
    
    if not perplexity:
        raise ValueError("No perplexity data found in results")
    
    # Get model names (filter out non-dict entries)
    model_names = [k for k, v in perplexity.items() if isinstance(v, dict) and 'original' in v]
    
    if len(model_names) < 1:
        raise ValueError("No valid model data found in perplexity results")
    
    # Sort models by size (extract number from name)
    def get_model_size(name):
        import re
        match = re.search(r'(\d+(?:\.\d+)?)[mb]', name.lower())
        if match:
            size = float(match.group(1))
            if 'b' in name.lower():
                size *= 1000  # Convert billions to millions for sorting
            return size
        return 0
    
    model_names = sorted(model_names, key=get_model_size)
    
    # Limit to 4 models for 2x2 layout
    if len(model_names) > 4:
        model_names = model_names[:4]
    
    # Create 2x2 subplot
    nrows = 2 if len(model_names) > 2 else 1
    ncols = 2 if len(model_names) > 1 else 1
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize)
    
    # Flatten axes for easy iteration
    if len(model_names) == 1:
        axes = np.array([[axes]])
    elif len(model_names) == 2:
        axes = np.array([axes])
    axes_flat = axes.flatten()
    
    # Model colors from centralized palette
    model_colors = MODEL_COLORS
    
    for idx, model_name in enumerate(model_names):
        ax = axes_flat[idx]
        model_data = perplexity[model_name]
        
        original = model_data.get('original', {})
        efficient = model_data.get('efficient', {})
        comparison = model_data.get('comparison', {})
        
        orig_ppl = original.get('perplexities', [])
        eff_ppl = efficient.get('perplexities', [])
        
        if orig_ppl and eff_ppl and len(orig_ppl) == len(eff_ppl):
            # Filter out infinities
            valid_pairs = [(o, e) for o, e in zip(orig_ppl, eff_ppl) 
                          if np.isfinite(o) and np.isfinite(e)]
            
            if valid_pairs:
                orig_valid = [p[0] for p in valid_pairs]
                eff_valid = [p[1] for p in valid_pairs]
                
                # Get model color
                color = model_colors.get(model_name, COLORS['neutral'])
                
                # Scatter plot
                ax.scatter(orig_valid, eff_valid, alpha=0.6, c=color, 
                          edgecolors='black', linewidth=0.5, s=50)
                
                ax.set_xlabel('Original Model Perplexity')
                ax.set_ylabel('Efficient Model Perplexity')
                
                # Model name and size as subplot title
                display_name = get_model_display_name(model_name)
                ax.set_title(display_name, fontsize=12, fontweight='bold')
                
                # Only show correlation coefficient
                corr = comparison.get('correlation', 0)
                
                text = f'r = {corr:.2f}'
                ax.annotate(text,
                           xy=(0.98, 0.02), xycoords='axes fraction',
                           ha='right', va='bottom', fontsize=11,
                           bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    # Hide unused axes if fewer than 4 models
    for idx in range(len(model_names), len(axes_flat)):
        axes_flat[idx].set_visible(False)
    
    plt.tight_layout()
    
    if save_path:
        save_figure(fig, save_path)
    
    return fig


# =============================================================================
# Figure 2A Style: Pseudo-Perplexity Scatter (Correctness Validation)
# =============================================================================
def plot_perplexity_scatter_fig2a(
    results: Dict[str, Any],
    save_path: Optional[str] = None,
    figsize: Tuple[float, float] = (8, 6),
) -> Any:
    """
    Create Fig 2A style scatter plot for pseudo-perplexity validation.
    
    Shows Original (FP32) vs Efficient (BF16) pseudo-perplexity correlation
    to validate that the efficient implementation maintains accuracy.
    
    This follows the ESM-Efficient paper Fig 2A methodology where higher
    precision (FP32) serves as the reference.
    
    Args:
        results: Benchmark results dictionary with perplexity data.
        save_path: Path to save figure.
        figsize: Figure size.
        
    Returns:
        Matplotlib figure.
    """
    check_matplotlib()
    setup_publication_style()
    
    # Look for perplexity data
    perplexity = results.get('perplexity', {})
    if not perplexity:
        inference = results.get('inference', {})
        perplexity = inference.get('perplexity', {})
    if not perplexity and 'original' in results and 'efficient' in results:
        perplexity = results
    
    if not perplexity:
        raise ValueError("No perplexity data found in results")
    
    original = perplexity.get('original', {})
    efficient = perplexity.get('efficient', {})
    comparison = perplexity.get('comparison', {})
    
    orig_ppl = original.get('perplexities', [])
    eff_ppl = efficient.get('perplexities', [])
    
    if not orig_ppl or not eff_ppl:
        raise ValueError("Missing perplexity values")
    
    # Filter out infinities
    valid_pairs = [(o, e) for o, e in zip(orig_ppl, eff_ppl) 
                  if np.isfinite(o) and np.isfinite(e)]
    
    if not valid_pairs:
        raise ValueError("No valid perplexity pairs after filtering")
    
    orig_valid = [p[0] for p in valid_pairs]
    eff_valid = [p[1] for p in valid_pairs]
    
    fig, ax = plt.subplots(1, 1, figsize=figsize)
    
    # Scatter plot
    ax.scatter(orig_valid, eff_valid, alpha=0.6, c=COLORS['neutral'], 
               edgecolors='black', linewidth=0.5, s=50)
    
    # Add diagonal line (perfect correlation)
    min_val = min(min(orig_valid), min(eff_valid))
    max_val = max(max(orig_valid), max(eff_valid))
    ax.plot([min_val, max_val], [min_val, max_val], 'k--', alpha=0.5, label='y=x (perfect)')
    
    # Labels with precision information (Correctness benchmark style)
    ax.set_xlabel('Original (FP32) Pseudo-Perplexity', fontsize=11)
    ax.set_ylabel('Efficient (BF16) Pseudo-Perplexity', fontsize=11)
    ax.set_title('Implementation Correctness: Pseudo-Perplexity Agreement', 
                fontsize=12, fontweight='bold')
    
    # Add correlation and MSE annotation
    corr = comparison.get('correlation', np.corrcoef(orig_valid, eff_valid)[0, 1])
    mse = comparison.get('mse', np.mean([(o - e)**2 for o, e in zip(orig_valid, eff_valid)]))
    
    ax.annotate(f'r = {corr:.4f}\nMSE = {mse:.6f}\nn = {len(valid_pairs)}',
                xy=(0.02, 0.98), xycoords='axes fraction',
                ha='left', va='top', fontsize=10,
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))
    
    ax.legend(loc='lower right', fontsize=9)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        save_figure(fig, save_path)
    
    return fig


# =============================================================================
# Figure 2B Style: Quantization Distribution (Accuracy vs Quantization)
# =============================================================================
def plot_quantization_distribution_fig2b(
    results: Dict[str, Any],
    save_path: Optional[str] = None,
    figsize: Tuple[float, float] = (12, 5),
) -> Any:
    """
    Create Fig 2B style distribution plot for quantization impact.
    
    Shows the distribution of metric changes (e.g., correlation, accuracy)
    across different quantization levels compared to the BF16 baseline.
    
    This follows the ESM-Efficient paper Fig 2B methodology showing
    that quantization maintains accuracy.
    
    Args:
        results: Benchmark results dictionary with quantization data.
        save_path: Path to save figure.
        figsize: Figure size.
        
    Returns:
        Matplotlib figure.
    """
    check_matplotlib()
    setup_publication_style()
    
    # Look for quantization data
    quant_results = results.get('quantization', {})
    if not quant_results:
        inference = results.get('inference', {})
        quant_results = inference.get('quantization', {})
    
    if not quant_results:
        # Try looking for downstream_comparison with quantization
        downstream = results.get('downstream_comparison', {})
        if downstream:
            quant_results = downstream
    
    if not quant_results:
        raise ValueError("No quantization data found in results")
    
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    
    # Panel 1: Memory vs Quantization
    ax1 = axes[0]
    
    quant_modes = ['bf16', '8bit', '4bit']
    quant_labels = ['BF16', '8-bit', '4-bit']
    quant_colors = [COLORS['quantization']['bf16'], 
                    COLORS['quantization']['8bit'],
                    COLORS['quantization']['4bit']]
    
    # Extract memory data
    memories = []
    for mode in quant_modes:
        mode_data = quant_results.get(mode, {})
        if isinstance(mode_data, dict):
            mem = mode_data.get('peak_memory_gb', mode_data.get('memory_gb', 0))
        else:
            mem = 0
        memories.append(mem)
    
    if any(m > 0 for m in memories):
        x = range(len(quant_modes))
        bars = ax1.bar(x, memories, color=quant_colors, 
                      edgecolor='black', linewidth=1, alpha=0.85)
        
        ax1.set_xticks(x)
        ax1.set_xticklabels(quant_labels)
        ax1.set_ylabel('Peak Memory (GB)')
        ax1.set_title('Memory vs Quantization Level', fontweight='bold')
        
        # Add reduction annotations
        if memories[0] > 0:
            for i, m in enumerate(memories[1:], 1):
                if m > 0:
                    reduction = (memories[0] - m) / memories[0] * 100
                    # Annotation removed: ax1.annotate(f'-{reduction:.0f}%', xy=(i, m),
                                # xytext=(0, 5), textcoords='offset points',
                                # ha='center', fontsize=9, fontweight='bold',
                                # color=COLORS['accent'])
    else:
        ax1.text(0.5, 0.5, 'No memory data', ha='center', va='center',
                transform=ax1.transAxes, fontsize=12)
    
    # Panel 2: Accuracy/Correlation Distribution
    ax2 = axes[1]
    
    # Extract accuracy or correlation data for each quantization level
    correlations = {mode: [] for mode in quant_modes}
    
    # Try to get per-sequence or per-protein correlations
    for mode in quant_modes:
        mode_data = quant_results.get(mode, {})
        if isinstance(mode_data, dict):
            # Check various possible keys
            corr = mode_data.get('correlation', mode_data.get('accuracy', 
                   mode_data.get('auroc', mode_data.get('spearman', None))))
            if corr is not None:
                if isinstance(corr, list):
                    correlations[mode] = corr
                else:
                    correlations[mode] = [corr]
    
    # If we have correlation data, plot distributions
    if any(len(c) > 0 for c in correlations.values()):
        positions = []
        data_to_plot = []
        colors_to_use = []
        labels = []
        
        for i, (mode, label, color) in enumerate(zip(quant_modes, quant_labels, quant_colors)):
            if len(correlations[mode]) > 0:
                positions.append(i)
                data_to_plot.append(correlations[mode])
                colors_to_use.append(color)
                labels.append(label)
        
        if data_to_plot:
            bp = ax2.boxplot(data_to_plot, positions=positions, patch_artist=True)
            
            for patch, color in zip(bp['boxes'], colors_to_use):
                patch.set_facecolor(color)
                patch.set_alpha(0.85)
            
            ax2.set_xticks(positions)
            ax2.set_xticklabels(labels)
            ax2.set_ylabel('Correlation / Accuracy')
            ax2.set_title('Accuracy vs Quantization Level', fontweight='bold')
            
            # Add mean annotations
            for pos, data in zip(positions, data_to_plot):
                mean_val = np.mean(data)
                ax2.annotate(f'μ={mean_val:.3f}', xy=(pos, mean_val),
                            xytext=(0, 5), textcoords='offset points',
                            ha='center', fontsize=8, fontweight='bold',
                            color=COLORS['accent'])
    else:
        # Show single values as bars instead
        accuracies = []
        for mode in quant_modes:
            mode_data = quant_results.get(mode, {})
            if isinstance(mode_data, dict):
                acc = mode_data.get('correlation', mode_data.get('accuracy',
                      mode_data.get('auroc', mode_data.get('spearman', 0))))
                accuracies.append(acc if acc else 0)
            else:
                accuracies.append(0)
        
        if any(a > 0 for a in accuracies):
            x = range(len(quant_modes))
            ax2.bar(x, accuracies, color=quant_colors,
                   edgecolor='black', linewidth=1, alpha=0.85)
            ax2.set_xticks(x)
            ax2.set_xticklabels(quant_labels)
            ax2.set_ylabel('Correlation / Accuracy')
            ax2.set_title('Accuracy vs Quantization Level', fontweight='bold')
        else:
            ax2.text(0.5, 0.5, 'No accuracy data', ha='center', va='center',
                    transform=ax2.transAxes, fontsize=12)
    
    fig.suptitle('Quantization Impact Analysis (Fig 2B Style)', 
                 fontsize=14, fontweight='bold', y=1.02)
    
    plt.tight_layout()
    
    if save_path:
        save_figure(fig, save_path)
    
    return fig


# =============================================================================
# Figure 5: Complete Benchmark Dashboard
# =============================================================================
def plot_benchmark_dashboard(
    results: Dict[str, Any],
    save_path: Optional[str] = None,
    figsize: Optional[Tuple[float, float]] = None,
) -> Any:
    """
    Create comprehensive benchmark dashboard combining all metrics.
    
    Layout (3x3):
    - Row 1: Main comparison (Throughput, Memory, Latency)
    - Row 2: Seq length scaling (Throughput, Memory, Speedup)
    - Row 3: Batch size scaling (Throughput, Speedup) + Model info
    
    Supports both GENALM (2 sizes) and NT (5 sizes) with automatic layout.
    
    Args:
        results: Benchmark results dictionary.
        save_path: Path to save figure.
        figsize: Figure size. If None, auto-calculated based on model count.
        
    Returns:
        Matplotlib figure.
    """
    check_matplotlib()
    setup_publication_style()
    
    comparison = results.get('baseline_comparison', {})
    comparisons = comparison.get('comparisons', {})
    model_names = list(comparisons.keys())
    num_models = len(model_names)
    
    # Get dynamic title and efficient model name
    dashboard_title = get_dashboard_title(results)
    
    # Adaptive figure size for many models
    if figsize is None:
        if num_models > 3:
            figsize = (18, 14)  # Larger for more models
        else:
            figsize = (16, 12)
    
    fig = plt.figure(figsize=figsize)
    
    # Create grid spec
    gs = fig.add_gridspec(3, 3, hspace=0.35, wspace=0.3,
                          height_ratios=[1, 1, 1])
    
    # Extract main comparison data
    data = {
        'models': [],
        'original_throughput': [],
        'efficient_throughput': [],
        'speedup': [],
        'original_memory': [],
        'efficient_memory': [],
        'memory_reduction': [],
        'original_latency': [],
        'efficient_latency': [],
        'latency_reduction': [],
    }
    
    for model_key in model_names:
        main_data = comparisons[model_key].get('main', {})
        data['models'].append(get_model_display_name(model_key))
        data['original_throughput'].append(main_data.get('original_throughput_seq_per_sec', 0))
        data['efficient_throughput'].append(main_data.get('efficient_throughput_seq_per_sec', 0))
        data['speedup'].append(main_data.get('speedup_factor', 1))
        data['original_memory'].append(main_data.get('original_peak_memory_gb', 0))
        data['efficient_memory'].append(main_data.get('efficient_peak_memory_gb', 0))
        data['memory_reduction'].append(main_data.get('memory_reduction_factor', 1))
        data['original_latency'].append(main_data.get('original_latency_ms_per_seq', 0))
        data['efficient_latency'].append(main_data.get('efficient_latency_ms_per_seq', 0))
        data['latency_reduction'].append(main_data.get('latency_reduction_percent', 0))
    
    x = np.arange(len(data['models']))
    
    # Adaptive bar width and font sizes
    width = min(0.35, 0.7 / max(2, num_models))
    rotate_labels = num_models > 3 or any(len(m) > 8 for m in data['models'])
    annotation_fontsize = 8 if num_models > 3 else 10
    legend_fontsize = 6 if num_models > 3 else 8
    
    # Model colors from centralized palette
    model_colors = MODEL_COLORS
    
    # Row 1: Main comparison panels
    # Panel 1: Throughput
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.bar(x - width/2, data['original_throughput'], width,
            label='Original (BF16)', color=COLORS['original'], edgecolor='black', linewidth=1)
    ax1.bar(x + width/2, data['efficient_throughput'], width,
            label='Efficient (BF16)', color=COLORS['efficient'], edgecolor='black', linewidth=1)
    
    # Speedup annotations removed for publication style
    
    ax1.set_xlabel('Model')
    ax1.set_ylabel('Throughput (seq/s)')
    ax1.set_title('Throughput')
    ax1.set_xticks(x)
    ax1.set_xticklabels(data['models'], rotation=45 if rotate_labels else 0,
                        ha='right' if rotate_labels else 'center')
    ax1.legend(loc='upper left', fontsize=legend_fontsize)
    
    # Panel 2: Memory
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.bar(x - width/2, data['original_memory'], width,
            label='Original (BF16)', color=COLORS['original'], edgecolor='black', linewidth=1)
    ax2.bar(x + width/2, data['efficient_memory'], width,
            label='Efficient (BF16)', color=COLORS['efficient'], edgecolor='black', linewidth=1)
    
    # Memory reduction annotations removed for publication style
    
    ax2.set_xlabel('Model')
    ax2.set_ylabel('Peak Memory (GB)')
    ax2.set_title('Memory')
    ax2.set_xticks(x)
    ax2.set_xticklabels(data['models'], rotation=45 if rotate_labels else 0,
                        ha='right' if rotate_labels else 'center')
    ax2.legend(loc='upper left', fontsize=legend_fontsize)
    
    # Panel 3: Latency
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.bar(x - width/2, data['original_latency'], width,
            label='Original (BF16)', color=COLORS['original'], edgecolor='black', linewidth=1)
    ax3.bar(x + width/2, data['efficient_latency'], width,
            label='Efficient (BF16)', color=COLORS['efficient'], edgecolor='black', linewidth=1)
    
    # Annotations removed for publication style
    
    ax3.set_xlabel('Model')
    ax3.set_ylabel('Latency (ms/seq)')
    ax3.set_title('Latency')
    ax3.set_xticks(x)
    ax3.set_xticklabels(data['models'], rotation=45 if rotate_labels else 0,
                        ha='right' if rotate_labels else 'center')
    ax3.legend(loc='upper left', fontsize=legend_fontsize)
    
    # Row 2: Sequence length scaling
    model_styles = {
        'genalm-110m': {'marker': 'o', 'linestyle': '-'},
        'genalm-336m': {'marker': 's', 'linestyle': '--'},
        # NT v1 models - distinct markers
        'nt-500m': {'marker': 'p', 'linestyle': '-'},
        'nt-2.5b': {'marker': 'h', 'linestyle': '-'},
    }
    
    # Panel 4: Throughput vs seq length
    ax4 = fig.add_subplot(gs[1, 0])
    for model_key, model_data in comparisons.items():
        seq_scaling = model_data.get('sequence_length_scaling', [])
        if not seq_scaling:
            continue
        seq_lengths = [d['seq_length'] for d in seq_scaling]
        eff_throughput = [d['efficient_throughput_seq_per_sec'] for d in seq_scaling]
        style = model_styles.get(model_key, {'marker': 'o', 'linestyle': '-'})
        color = model_colors.get(model_key, COLORS['neutral'])
        ax4.plot(seq_lengths, eff_throughput, marker=style['marker'],
                 linestyle=style['linestyle'], label=get_model_display_name(model_key),
                 linewidth=2, color=color)
    
    ax4.set_xlabel('Sequence Length (bp)')
    ax4.set_ylabel('Throughput (seq/s)')
    ax4.set_title('Efficient: Throughput Scaling')
    ax4.legend(loc='upper right', fontsize=legend_fontsize)
    
    # Panel 5: Memory vs seq length
    ax5 = fig.add_subplot(gs[1, 1])
    for model_key, model_data in comparisons.items():
        seq_scaling = model_data.get('sequence_length_scaling', [])
        if not seq_scaling:
            continue
        seq_lengths = [d['seq_length'] for d in seq_scaling]
        orig_memory = [d['original_peak_memory_gb'] for d in seq_scaling]
        eff_memory = [d['efficient_peak_memory_gb'] for d in seq_scaling]
        style = model_styles.get(model_key, {'marker': 'o', 'linestyle': '-'})
        ax5.plot(seq_lengths, orig_memory, marker=style['marker'],
                 linestyle=style['linestyle'], color=COLORS['original'],
                 alpha=0.5, label=f'{get_model_display_name(model_key)} Orig')
        ax5.plot(seq_lengths, eff_memory, marker=style['marker'],
                 linestyle=style['linestyle'], color=COLORS['efficient'],
                 label=f'{get_model_display_name(model_key)} Eff')
    
    ax5.set_xlabel('Sequence Length (bp)')
    ax5.set_ylabel('Peak Memory (GB)')
    ax5.set_title('Memory Scaling')
    ax5.legend(loc='upper left', fontsize=legend_fontsize - 1)
    
    # Panel 6: Speedup vs seq length
    ax6 = fig.add_subplot(gs[1, 2])
    for model_key, model_data in comparisons.items():
        seq_scaling = model_data.get('sequence_length_scaling', [])
        if not seq_scaling:
            continue
        seq_lengths = [d['seq_length'] for d in seq_scaling]
        speedups = [d['speedup_factor'] for d in seq_scaling]
        style = model_styles.get(model_key, {'marker': 'o', 'linestyle': '-'})
        color = model_colors.get(model_key, COLORS['neutral'])
        ax6.plot(seq_lengths, speedups, marker=style['marker'],
                 linestyle=style['linestyle'], label=get_model_display_name(model_key),
                 linewidth=2, color=color)
    
    ax6.axhline(y=1, color='gray', linestyle='--', alpha=0.5)
    ax6.set_xlabel('Sequence Length (bp)')
    ax6.set_ylabel('Speedup Factor')
    ax6.set_title('Speedup vs Sequence Length')
    ax6.legend(loc='upper left', fontsize=legend_fontsize)
    
    # Row 3: Batch size scaling and summary
    # Panel 7: Throughput vs batch size
    ax7 = fig.add_subplot(gs[2, 0])
    for model_key, model_data in comparisons.items():
        batch_scaling = model_data.get('batch_size_scaling', [])
        if not batch_scaling:
            continue
        batch_sizes = [d['batch_size'] for d in batch_scaling]
        eff_throughput = [d['efficient_throughput_seq_per_sec'] for d in batch_scaling]
        style = model_styles.get(model_key, {'marker': 'o', 'linestyle': '-'})
        color = model_colors.get(model_key, COLORS['neutral'])
        ax7.plot(batch_sizes, eff_throughput, marker=style['marker'],
                 linestyle=style['linestyle'], label=get_model_display_name(model_key),
                 linewidth=2, color=color)
    
    ax7.set_xlabel('Batch Size')
    ax7.set_ylabel('Throughput (seq/s)')
    ax7.set_title('Efficient: Batch Scaling')
    ax7.legend(loc='upper left', fontsize=legend_fontsize)
    ax7.set_xscale('log', base=2)
    
    # Panel 8: Speedup vs batch size
    ax8 = fig.add_subplot(gs[2, 1])
    for model_key, model_data in comparisons.items():
        batch_scaling = model_data.get('batch_size_scaling', [])
        if not batch_scaling:
            continue
        batch_sizes = [d['batch_size'] for d in batch_scaling]
        speedups = [d['speedup_factor'] for d in batch_scaling]
        style = model_styles.get(model_key, {'marker': 'o', 'linestyle': '-'})
        color = model_colors.get(model_key, COLORS['neutral'])
        ax8.plot(batch_sizes, speedups, marker=style['marker'],
                 linestyle=style['linestyle'], label=get_model_display_name(model_key),
                 linewidth=2, color=color)
    
    ax8.axhline(y=1, color='gray', linestyle='--', alpha=0.5)
    ax8.set_xlabel('Batch Size')
    ax8.set_ylabel('Speedup Factor')
    ax8.set_title('Speedup vs Batch Size')
    ax8.legend(loc='upper left', fontsize=legend_fontsize)
    ax8.set_xscale('log', base=2)
    
    # Panel 9: Summary table / info
    ax9 = fig.add_subplot(gs[2, 2])
    ax9.axis('off')
    
    # Create summary text - adjust font size based on number of models
    summary_fontsize = 7 if num_models > 3 else 9
    system_info = results.get('system_info', {})
    summary_text = (
        f"System Configuration\n"
        f"{'─' * 25}\n"
        f"GPU: {system_info.get('gpu_name', 'N/A')}\n"
        f"CUDA: {system_info.get('cuda_version', 'N/A')}\n"
        f"PyTorch: {system_info.get('pytorch_version', 'N/A')}\n"
        f"GPU Memory: {system_info.get('gpu_memory_gb', 0):.1f} GB\n\n"
        f"Key Results\n"
        f"{'─' * 25}\n"
    )
    
    for i, model in enumerate(data['models']):
        summary_text += (
            f"{model}:\n"
            f"  Speedup: {data['speedup'][i]:.2f}x\n"
            f"  Memory: {data['memory_reduction'][i]:.2f}x reduction\n"
            f"  Latency: -{data['latency_reduction'][i]:.1f}%\n"
        )
    
    ax9.text(0.05, 0.95, summary_text, transform=ax9.transAxes,
             fontsize=summary_fontsize, fontfamily='monospace', verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    fig.suptitle(dashboard_title, fontsize=16, fontweight='bold', y=0.98)
    
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    
    if save_path:
        save_figure(fig, save_path)
    
    return fig


# =============================================================================
# Helper function to detect and normalize results structure
# =============================================================================
def _is_single_model_results(results: Dict[str, Any]) -> bool:
    """Check if results are from a single-model run (has speed/memory/quantization keys)."""
    inference = results.get('inference', {})
    single_model_keys = {'speed', 'memory', 'quantization'}
    return any(k in single_model_keys for k in inference.keys())


def _normalize_results_for_plotting(results: Dict[str, Any]) -> Dict[str, Any]:
    """
    Normalize results structure for plotting functions.
    
    Single-model results have structure:
        inference.speed.benchmarks.baseline_comparison
        inference.memory.benchmarks.baseline_comparison
        
    Multi-model results have structure:
        baseline_comparison.comparisons.{model_name}.main
        
    This function extracts and normalizes the data for single-model results,
    creating a 'main' key with flattened metrics that plot_main_comparison expects.
    """
    if not _is_single_model_results(results):
        return results  # Already in multi-model format
    
    inference = results.get('inference', {})
    normalized = dict(results)  # Copy top-level
    
    # Extract model name
    speed_data = inference.get('speed', {})
    memory_data = inference.get('memory', {})
    model_name = speed_data.get('model_name', memory_data.get('model_name', 'model'))
    if '/' in model_name:
        model_name = model_name.split('/')[-1]
    
    # Initialize baseline_comparison structure
    normalized['baseline_comparison'] = {
        'comparisons': {
            model_name: {
                'main': {},  # This is what plot_main_comparison expects
            }
        }
    }
    
    # Extract speed benchmarks and create flattened 'main' metrics
    speedup_factor = 1.0
    latency_reduction = 0.0
    if isinstance(speed_data, dict) and 'benchmarks' in speed_data:
        speed_benchmarks = speed_data['benchmarks']
        
        if 'baseline_comparison' in speed_benchmarks:
            bc = speed_benchmarks['baseline_comparison']
            original = bc.get('original', {})
            efficient = bc.get('efficient', {})
            speedup_factor = bc.get('speedup', 1.0)
            latency_reduction = bc.get('latency_reduction_percent', 0.0)
            
            # Store original nested data
            normalized['baseline_comparison']['comparisons'][model_name]['original'] = original
            normalized['baseline_comparison']['comparisons'][model_name]['efficient'] = efficient
            normalized['baseline_comparison']['comparisons'][model_name]['speedup'] = speedup_factor
            
            # Create flattened 'main' metrics for plot_main_comparison
            main_metrics = normalized['baseline_comparison']['comparisons'][model_name]['main']
            main_metrics['original_throughput_seq_per_sec'] = original.get('throughput_seq_per_sec', 0)
            main_metrics['efficient_throughput_seq_per_sec'] = efficient.get('throughput_seq_per_sec', 0)
            main_metrics['original_latency_ms_per_seq'] = original.get('latency_ms_per_seq', 0)
            main_metrics['efficient_latency_ms_per_seq'] = efficient.get('latency_ms_per_seq', 0)
            main_metrics['speedup_factor'] = speedup_factor
            main_metrics['latency_reduction_percent'] = latency_reduction
            # Standard deviations for error bars
            main_metrics['original_std_latency_ms'] = original.get('std_latency_ms', 0)
            main_metrics['efficient_std_latency_ms'] = efficient.get('std_latency_ms', 0)
        
        # Copy sequence_lengths to top level and add to comparisons
        if 'sequence_lengths' in speed_benchmarks:
            normalized['sequence_lengths'] = speed_benchmarks['sequence_lengths']
            # Convert to sequence_length_scaling format for comparison plotting
            seq_scaling = []
            for entry in speed_benchmarks['sequence_lengths']:
                eff_throughput = entry.get('throughput_seq_per_sec', 0)
                seq_scaling.append({
                    'seq_length': entry.get('seq_length', 0),
                    'efficient_throughput_seq_per_sec': eff_throughput,
                    'original_throughput_seq_per_sec': eff_throughput / speedup_factor if speedup_factor > 0 else 0,
                    'speedup_factor': speedup_factor,
                })
            normalized['baseline_comparison']['comparisons'][model_name]['sequence_length_scaling'] = seq_scaling
        
        # Copy batch_sizes to top level
        if 'batch_sizes' in speed_benchmarks:
            normalized['batch_sizes'] = speed_benchmarks['batch_sizes']
            # Convert to batch_size_scaling format
            batch_scaling = []
            for entry in speed_benchmarks['batch_sizes']:
                eff_throughput = entry.get('throughput_seq_per_sec', 0)
                batch_scaling.append({
                    'batch_size': entry.get('batch_size', 0),
                    'efficient_throughput_seq_per_sec': eff_throughput,
                    'original_throughput_seq_per_sec': eff_throughput / speedup_factor if speedup_factor > 0 else 0,
                    'speedup_factor': speedup_factor,
                })
            normalized['baseline_comparison']['comparisons'][model_name]['batch_size_scaling'] = batch_scaling
    
    # Extract memory benchmarks and add to 'main' metrics
    mem_reduction = 1.0
    if isinstance(memory_data, dict) and 'benchmarks' in memory_data:
        memory_benchmarks = memory_data['benchmarks']
        if 'baseline_comparison' in memory_benchmarks:
            bc = memory_benchmarks['baseline_comparison']
            original = bc.get('original', {})
            efficient = bc.get('efficient', {})
            mem_reduction = bc.get('memory_reduction', 1.0)
            
            # Add memory data to comparisons
            normalized['baseline_comparison']['comparisons'][model_name]['memory'] = {
                'original': original,
                'efficient': efficient,
                'reduction': mem_reduction,
            }
            
            # Add memory metrics to 'main' for plot_main_comparison
            main_metrics = normalized['baseline_comparison']['comparisons'][model_name]['main']
            main_metrics['original_peak_memory_gb'] = original.get('peak_memory_gb', 0)
            main_metrics['efficient_peak_memory_gb'] = efficient.get('peak_memory_gb', 0)
            main_metrics['memory_reduction_factor'] = mem_reduction
        
        # Add memory data to sequence_length_scaling
        if 'sequence_lengths' in memory_benchmarks:
            mem_seq_data = {entry['seq_length']: entry for entry in memory_benchmarks['sequence_lengths']}
            model_comp = normalized['baseline_comparison']['comparisons'][model_name]
            if 'sequence_length_scaling' in model_comp:
                for entry in model_comp['sequence_length_scaling']:
                    seq_len = entry['seq_length']
                    if seq_len in mem_seq_data:
                        mem_entry = mem_seq_data[seq_len]
                        eff_mem = mem_entry.get('peak_memory_gb', 0)
                        entry['efficient_peak_memory_gb'] = eff_mem
                        entry['original_peak_memory_gb'] = eff_mem * mem_reduction if mem_reduction > 0 else 0
                        entry['memory_reduction_factor'] = mem_reduction
    
    # Extract quantization data and normalize for plotting
    quant_data = inference.get('quantization', {})
    if isinstance(quant_data, dict):
        # Store at inference level for single-model quantization plotting
        normalized['inference'] = dict(inference)
        if 'summary' in quant_data:
            normalized['quantization'] = quant_data
        # Also add to model comparisons for multi-model compatible format
        if 'benchmarks' in quant_data:
            normalized['baseline_comparison']['comparisons'][model_name]['quantization'] = quant_data['benchmarks']
    
    return normalized


# =============================================================================
# Main generation function
# =============================================================================
def generate_publication_figures(
    results: Dict[str, Any],
    output_dir: Union[str, Path],
    formats: List[str] = ['png', 'pdf'],
) -> List[str]:
    """
    Generate all publication-ready figures from benchmark results.
    
    Args:
        results: Benchmark results dictionary (from summary.json).
        output_dir: Directory to save figures.
        formats: Output formats (default: png and pdf at 300 DPI).
        
    Returns:
        List of saved figure paths.
    """
    check_matplotlib()
    setup_publication_style()
    
    output_path = Path(output_dir) / 'figures'
    output_path.mkdir(parents=True, exist_ok=True)
    
    saved_paths = []
    
    print("Generating publication-ready figures...")
    
    # Normalize results structure for plotting
    normalized_results = _normalize_results_for_plotting(results)
    
    # Check data availability for each figure type
    comparison = normalized_results.get('baseline_comparison', {})
    comparisons = comparison.get('comparisons', {})
    
    # Check if we have baseline comparison data (needed for main figures)
    has_baseline_comparison = bool(comparisons)
    
    # Check if we have sequence length scaling data
    has_seq_scaling = has_baseline_comparison and any(
        'sequence_length_scaling' in model_data and model_data['sequence_length_scaling']
        for model_data in comparisons.values()
    )
    
    # Check if we have batch size scaling data
    has_batch_scaling = has_baseline_comparison and any(
        'batch_size_scaling' in model_data and model_data['batch_size_scaling']
        for model_data in comparisons.values()
    )
    
    # Efficiency Summary (requires baseline_comparison data)
    # Figure naming: {category}_{description}.{ext}
    if has_baseline_comparison:
        try:
            print("  [1/5] Efficiency summary figure...")
            fig = plot_main_comparison(normalized_results, 
                                       save_path=str(output_path / 'summary_efficiency'))
            saved_paths.extend([str(output_path / f'summary_efficiency.{fmt}') for fmt in formats])
            plt.close(fig)
        except Exception as e:
            print(f"    Warning: Could not generate efficiency summary: {e}")
    else:
        print("  [1/5] Efficiency summary figure... SKIPPED (no baseline comparison data)")
    
    # Sequence Length Scaling (requires sequence_length_scaling data)
    if has_seq_scaling:
        try:
            print("  [2/5] Sequence length scaling figure...")
            fig = plot_sequence_length_scaling(normalized_results,
                                               save_path=str(output_path / 'scaling_sequence_length'))
            saved_paths.extend([str(output_path / f'scaling_sequence_length.{fmt}') for fmt in formats])
            plt.close(fig)
        except Exception as e:
            print(f"    Warning: Could not generate seq length scaling: {e}")
    else:
        print("  [2/5] Sequence length scaling figure... SKIPPED (no scaling data)")
    
    # Batch Size Scaling (requires batch_size_scaling data)
    if has_batch_scaling:
        try:
            print("  [3/5] Batch size scaling figure...")
            fig = plot_batch_size_scaling(normalized_results,
                                          save_path=str(output_path / 'scaling_batch_size'))
            saved_paths.extend([str(output_path / f'scaling_batch_size.{fmt}') for fmt in formats])
            plt.close(fig)
        except Exception as e:
            print(f"    Warning: Could not generate batch size scaling: {e}")
    else:
        print("  [3/5] Batch size scaling figure... SKIPPED (no scaling data)")
    
    # Quantization Trade-offs (requires quantization data)
    # Check if quantization data exists
    inference = results.get('inference', {})
    has_quantization = (
        'quantization' in results or
        'quantization' in inference or
        any(
            isinstance(v, dict) and 'benchmarks' in v and 'quantization' in v.get('benchmarks', {})
            for v in inference.values()
        )
    )
    
    if has_quantization:
        if _is_single_model_results(results):
            try:
                print("  [4/5] Quantization trade-offs figure...")
                fig = plot_quantization_tradeoffs(normalized_results, model_key=None,
                                                  save_path=str(output_path / 'inference_quantization_tradeoffs'))
                saved_paths.extend([str(output_path / f'inference_quantization_tradeoffs.{fmt}') for fmt in formats])
                plt.close(fig)
            except Exception as e:
                print(f"    Warning: Could not generate quantization figure: {e}")
        else:
            # Multi-model: generate per-model quantization figures
            for model_key in inference.keys():
                if isinstance(inference.get(model_key), dict):
                    try:
                        print(f"  [4/5] Quantization trade-offs figure ({model_key})...")
                        fig = plot_quantization_tradeoffs(results, model_key=model_key,
                                                          save_path=str(output_path / f'inference_quantization_tradeoffs_{model_key}'))
                        saved_paths.extend([str(output_path / f'inference_quantization_tradeoffs_{model_key}.{fmt}') for fmt in formats])
                        plt.close(fig)
                    except Exception as e:
                        print(f"    Warning: Could not generate quantization for {model_key}: {e}")
    else:
        print("  [4/5] Quantization trade-offs figure... SKIPPED (no quantization data)")
    
    # Benchmark Overview - SKIPPED (not needed)
    # Dashboard generation has been disabled per user request
    
    # Task Performance (Downstream Task Results)
    if 'downstream' in results and results['downstream']:
        try:
            print("  [6/9] Task performance figure...")
            fig = plot_downstream_results(results,
                                         save_path=str(output_path / 'finetuning_task_performance'))
            saved_paths.extend([str(output_path / f'finetuning_task_performance.{fmt}') for fmt in formats])
            plt.close(fig)
        except Exception as e:
            print(f"    Warning: Could not generate task performance: {e}")
        
        # Training Curves
        try:
            print("  [7/9] Training curves figure...")
            fig = plot_training_curves(results,
                                      save_path=str(output_path / 'finetuning_training_curves'))
            saved_paths.extend([str(output_path / f'finetuning_training_curves.{fmt}') for fmt in formats])
            plt.close(fig)
        except Exception as e:
            print(f"    Warning: Could not generate training curves: {e}")
    
    # Memory Ablation (if available)
    if 'memory_ablation' in results or ('inference' in results and 'memory_ablation' in results.get('inference', {})):
        try:
            print("  [8/9] Memory ablation figure...")
            fig = plot_memory_ablation(results,
                                      save_path=str(output_path / 'training_memory_ablation'))
            saved_paths.extend([str(output_path / f'training_memory_ablation.{fmt}') for fmt in formats])
            plt.close(fig)
        except Exception as e:
            print(f"    Warning: Could not generate memory ablation: {e}")
    
    # Training Time Comparison (requires training_time or downstream with training times)
    has_training_time = (
        'training_time' in results or
        ('downstream' in results and any(
            isinstance(v, dict) and v.get('training_time_seconds', 0) > 0
            for v in results.get('downstream', {}).values()
        ))
    )
    
    if has_training_time:
        try:
            print("  [9/9] Training time figure...")
            fig = plot_training_time_comparison(results,
                                               save_path=str(output_path / 'training_time_comparison'))
            saved_paths.extend([str(output_path / f'training_time_comparison.{fmt}') for fmt in formats])
            plt.close(fig)
        except Exception as e:
            print(f"    Warning: Could not generate training time: {e}")
    else:
        print("  [9/9] Training time figure... SKIPPED (no training time data)")
    
    print(f"\nGenerated {len(saved_paths)} figure files in {output_path}")
    
    return saved_paths


# =============================================================================
# Benchmark-specific figure generation functions
# =============================================================================

def generate_memory_ablation_figures(
    results: Dict[str, Any],
    output_dir: Union[str, Path],
    formats: List[str] = ['png', 'pdf'],
) -> List[str]:
    """Generate figures for memory ablation benchmark."""
    check_matplotlib()
    setup_publication_style()
    
    output_path = Path(output_dir) / 'figures'
    output_path.mkdir(parents=True, exist_ok=True)
    saved_paths = []
    
    # Get memory ablation data
    memory_ablation = results.get('memory_ablation', [])
    if not memory_ablation:
        print("  No memory ablation data found")
        return saved_paths
    
    try:
        fig = plot_memory_ablation(results, save_path=str(output_path / 'training_memory_ablation'))
        saved_paths.extend([str(output_path / f'training_memory_ablation.{fmt}') for fmt in formats])
        plt.close(fig)
        print(f"  Generated memory ablation figure")
    except Exception as e:
        print(f"  Warning: Could not generate memory ablation figure: {e}")
    
    return saved_paths


def generate_combined_memory_time_ablation_figures(
    mem_ablation_results: Dict[str, Any],
    training_memory_results: Dict[str, Any],
    output_dir: Union[str, Path],
    formats: List[str] = ['png', 'pdf'],
) -> List[str]:
    """
    Generate combined memory and time ablation figures.
    
    Creates two figures:
    1. Memory ablation: Peak memory vs optimization stage (Baseline -> +FlashAttn -> +Checkpointing -> +DeepSpeed)
    2. Time ablation: Time per batch vs optimization stage
    
    Args:
        mem_ablation_results: Results from memory_ablation benchmark.
        training_memory_results: Results from training_memory benchmark.
        output_dir: Directory to save figures.
        formats: Output formats.
        
    Returns:
        List of saved figure paths.
    """
    check_matplotlib()
    setup_publication_style()
    
    output_path = Path(output_dir) / 'figures'
    output_path.mkdir(parents=True, exist_ok=True)
    saved_paths = []
    
    # Configuration order and display names
    config_order = ['baseline', 'flash_attn', 'flashattn', 'checkpointing', 'zero_offload']
    config_to_display = {
        'baseline': 'Baseline',
        'flash_attn': '+ FlashAttention',
        'flashattn': '+ FlashAttention',
        'checkpointing': '+ Checkpointing',
        'zero_offload': '+ DeepSpeed',
    }
    
    # Model colors from centralized palette
    model_colors = MODEL_COLORS
    model_markers = {
        'genalm-110m': 'o',
        'genalm-336m': 's',
        'nt-500m': '^',
        'nt-2.5b': 'D',
    }
    
    # Extract and merge data
    # Structure: {model: {config: {'peak_memory_gb': x, 'time_per_batch_ms': y}}}
    merged_data = {}
    
    # Process mem_ablation results (has time_per_batch_ms)
    mem_ablation = mem_ablation_results.get('memory_ablation', [])
    if isinstance(mem_ablation, list):
        for entry in mem_ablation:
            model = entry.get('model_alias', 'unknown')
            config = entry.get('config_name', '')
            
            if model not in merged_data:
                merged_data[model] = {}
            if config not in merged_data[model]:
                merged_data[model][config] = {}
            
            merged_data[model][config]['peak_memory_gb'] = entry.get('peak_memory_gb', 0)
            merged_data[model][config]['time_per_batch_ms'] = entry.get('time_per_batch_ms', 0)
    
    # Process training_memory results (may have additional configs like lora)
    training_mem = training_memory_results.get('results', {})
    if isinstance(training_mem, dict):
        for model, batch_data in training_mem.items():
            if not isinstance(batch_data, dict):
                continue
            if model not in merged_data:
                merged_data[model] = {}
            
            # Usually keyed by batch size, e.g., {'16': [...]}
            for batch_size, entries in batch_data.items():
                if not isinstance(entries, list):
                    continue
                for entry in entries:
                    config = entry.get('config_name', '')
                    if config not in merged_data[model]:
                        merged_data[model][config] = {}
                    
                    # Use training_memory data if not already set from mem_ablation
                    if 'peak_memory_gb' not in merged_data[model][config] or merged_data[model][config]['peak_memory_gb'] == 0:
                        merged_data[model][config]['peak_memory_gb'] = entry.get('peak_memory_gb', 0)
    
    if not merged_data:
        print("  No data found for combined memory/time ablation")
        return saved_paths
    
    # Get models and determine which configs are present
    models = sorted(merged_data.keys())
    
    # Determine which configurations are present across all models
    configs_present = []
    for config in config_order:
        if any(config in merged_data.get(m, {}) for m in models):
            configs_present.append(config)
    
    # Standardize config names (flashattn -> flash_attn for display)
    display_configs = []
    for config in configs_present:
        display_name = config_to_display.get(config, config.title())
        # Avoid duplicates (flashattn and flash_attn both map to "+ FlashAttention")
        if display_name not in [config_to_display.get(c, c.title()) for c in display_configs]:
            display_configs.append(config)
    
    # Create figure with 2 panels: Memory and Time
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    x = np.arange(len(display_configs))
    
    # Panel 1: Peak Memory vs Configuration
    ax1 = axes[0]
    for model in models:
        memories = []
        for config in display_configs:
            # Check for both config names (flash_attn and flashattn)
            mem = merged_data.get(model, {}).get(config, {}).get('peak_memory_gb', 0)
            if mem == 0 and config == 'flash_attn':
                mem = merged_data.get(model, {}).get('flashattn', {}).get('peak_memory_gb', 0)
            elif mem == 0 and config == 'flashattn':
                mem = merged_data.get(model, {}).get('flash_attn', {}).get('peak_memory_gb', 0)
            memories.append(mem)
        
        color = model_colors.get(model, f'C{models.index(model)}')
        marker = model_markers.get(model, 'o')
        
        ax1.plot(x, memories, marker=marker, markersize=10, linewidth=2.5,
                 label=get_model_display_name(model), color=color)
    
    ax1.set_xlabel('Optimization Stage')
    ax1.set_ylabel('Peak Memory (GB)')
    ax1.set_title('Memory Reduction by Optimization Stage')
    ax1.set_xticks(x)
    ax1.set_xticklabels([config_to_display.get(c, c.title()) for c in display_configs], 
                        rotation=45, ha='right')
    ax1.legend(loc='upper right', fontsize=9)
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(bottom=0)
    
    # Panel 2: Time per Batch vs Configuration
    ax2 = axes[1]
    has_time_data = False
    for model in models:
        times = []
        for config in display_configs:
            time_ms = merged_data.get(model, {}).get(config, {}).get('time_per_batch_ms', 0)
            if time_ms == 0 and config == 'flash_attn':
                time_ms = merged_data.get(model, {}).get('flashattn', {}).get('time_per_batch_ms', 0)
            elif time_ms == 0 and config == 'flashattn':
                time_ms = merged_data.get(model, {}).get('flash_attn', {}).get('time_per_batch_ms', 0)
            times.append(time_ms)
            if time_ms > 0:
                has_time_data = True
        
        color = model_colors.get(model, f'C{models.index(model)}')
        marker = model_markers.get(model, 'o')
        
        ax2.plot(x, times, marker=marker, markersize=10, linewidth=2.5,
                 label=get_model_display_name(model), color=color)
    
    ax2.set_xlabel('Optimization Stage')
    ax2.set_ylabel('Time per Batch (ms)')
    ax2.set_title('Training Time by Optimization Stage')
    ax2.set_xticks(x)
    ax2.set_xticklabels([config_to_display.get(c, c.title()) for c in display_configs], 
                        rotation=45, ha='right')
    ax2.legend(loc='upper right', fontsize=9)
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(bottom=0)
    
    if not has_time_data:
        ax2.text(0.5, 0.5, 'Time data not available', transform=ax2.transAxes,
                ha='center', va='center', fontsize=12, color='gray')
    
    fig.suptitle('Training Memory and Time Ablation Study\n(batch_size=16, seq_length=1000)', 
                 fontsize=12, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    save_figure(fig, str(output_path / 'combined_memory_time_ablation'))
    saved_paths.extend([str(output_path / f'combined_memory_time_ablation.{fmt}') for fmt in formats])
    print(f"  Generated combined memory/time ablation figure")
    
    plt.close(fig)
    return saved_paths


def generate_perplexity_figures(
    results: Dict[str, Any],
    output_dir: Union[str, Path],
    formats: List[str] = ['png', 'pdf'],
) -> List[str]:
    """Generate figures for perplexity benchmark."""
    check_matplotlib()
    setup_publication_style()
    
    output_path = Path(output_dir) / 'figures'
    output_path.mkdir(parents=True, exist_ok=True)
    saved_paths = []
    
    # Get perplexity data - handle both nested and flat formats
    perplexity = results.get('perplexity', {})
    
    # Handle flat format where 'original' and 'efficient' are at top level
    if not perplexity and 'original' in results and 'efficient' in results:
        perplexity = results  # Use the whole results as perplexity data
    
    if not perplexity:
        print("  No perplexity data found")
        return saved_paths
    
    # Check if this is multi-model results (keys are model names) or single-model (has 'original'/'efficient' directly)
    is_multi_model = 'original' not in perplexity and 'efficient' not in perplexity
    
    if is_multi_model:
        # Multi-model results: generate combined 2x2 plot
        try:
            fig = plot_perplexity_multi_model_2x2(results, save_path=str(output_path / 'perplexity_combined'))
            saved_paths.extend([str(output_path / f'perplexity_combined.{fmt}') for fmt in formats])
            plt.close(fig)
            print(f"  Generated combined perplexity comparison figure (2x2)")
        except Exception as e:
            print(f"  Warning: Could not generate combined perplexity figure: {e}")
        
        # Also generate individual model figures
        for model_name, model_data in perplexity.items():
            # Skip non-dict entries (like metadata)
            if not isinstance(model_data, dict):
                continue
            # Check if this model has the required data
            if 'original' not in model_data and 'efficient' not in model_data:
                continue
            
            try:
                # Wrap model data in the format expected by plot_perplexity_comparison
                wrapped_results = {'perplexity': model_data}
                safe_model_name = model_name.replace('/', '_').replace(' ', '_')
                fig = plot_perplexity_comparison(wrapped_results, save_path=str(output_path / f'perplexity_comparison_{safe_model_name}'))
                saved_paths.extend([str(output_path / f'perplexity_comparison_{safe_model_name}.{fmt}') for fmt in formats])
                plt.close(fig)
                print(f"  Generated perplexity comparison figure for {model_name}")
            except Exception as e:
                print(f"  Warning: Could not generate perplexity figure for {model_name}: {e}")
    else:
        # Single-model results: use existing logic
        try:
            fig = plot_perplexity_comparison(results, save_path=str(output_path / 'perplexity_comparison'))
            saved_paths.extend([str(output_path / f'perplexity_comparison.{fmt}') for fmt in formats])
            plt.close(fig)
            print(f"  Generated perplexity comparison figure")
        except Exception as e:
            print(f"  Warning: Could not generate perplexity figure: {e}")
    
    return saved_paths


def generate_training_time_figures(
    results: Dict[str, Any],
    output_dir: Union[str, Path],
    formats: List[str] = ['png', 'pdf'],
) -> List[str]:
    """Generate figures for training time benchmark."""
    check_matplotlib()
    setup_publication_style()
    
    output_path = Path(output_dir) / 'figures'
    output_path.mkdir(parents=True, exist_ok=True)
    saved_paths = []
    
    # Get training time data
    training_time = results.get('training_time', [])
    if not training_time:
        print("  No training time data found")
        return saved_paths
    
    # Parse string representations if needed
    if isinstance(training_time, list) and training_time and isinstance(training_time[0], str):
        training_time = parse_dataclass_list(training_time)
        # Update results with parsed data
        results = dict(results)
        results['training_time'] = training_time
    
    try:
        fig = plot_training_time_comparison(results, save_path=str(output_path / 'training_time'))
        saved_paths.extend([str(output_path / f'training_time.{fmt}') for fmt in formats])
        plt.close(fig)
        print(f"  Generated training time figure")
    except Exception as e:
        print(f"  Warning: Could not generate training time figure: {e}")
    
    return saved_paths


def generate_training_memory_figures(
    results: Dict[str, Any],
    output_dir: Union[str, Path],
    formats: List[str] = ['png', 'pdf'],
) -> List[str]:
    """Generate figures for training memory benchmark."""
    check_matplotlib()
    setup_publication_style()
    
    output_path = Path(output_dir) / 'figures'
    output_path.mkdir(parents=True, exist_ok=True)
    saved_paths = []
    
    # Get training memory data
    training_memory = results.get('training_memory', {})
    if not training_memory:
        print("  No training memory data found")
        return saved_paths
    
    try:
        # Create training memory comparison figure
        fig = _plot_training_memory_comparison(training_memory, output_path, formats)
        if fig:
            saved_paths.extend([str(output_path / f'training_memory.{fmt}') for fmt in formats])
            plt.close(fig)
            print(f"  Generated training memory figure")
    except Exception as e:
        print(f"  Warning: Could not generate training memory figure: {e}")
    
    return saved_paths


def _plot_training_memory_comparison(
    training_memory: Dict[str, Any],
    output_path: Path,
    formats: List[str] = ['png', 'pdf'],
) -> Any:
    """Plot training memory comparison across configurations."""
    check_matplotlib()
    
    # Extract data from training_memory structure
    results_data = training_memory.get('results', {})
    if not results_data:
        return None
    
    # Full configuration order and display names
    full_config_order = ['baseline', 'flashattn', 'checkpointing', 'zero_offload']
    config_display = {
        'baseline': 'Baseline',
        'flashattn': '+ FlashAttn',
        'checkpointing': '+ Checkpointing',
        'zero_offload': '+ DeepSpeed',
    }
    
    # Model colors
    model_colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']
    markers = ['o', 's', '^', 'D', 'v', 'p']
    
    # Collect data
    model_data = {}
    all_configs_found = set()
    for model_alias, batch_data in results_data.items():
        # Get first batch size
        first_batch = list(batch_data.keys())[0] if batch_data else None
        if first_batch:
            configs = batch_data[first_batch]
            model_data[model_alias] = {
                entry['config_name']: entry['peak_memory_gb']
                for entry in configs
                if not entry.get('oom_error', False)
            }
            all_configs_found.update(model_data[model_alias].keys())
    
    if not model_data:
        return None
    
    # Filter config_order to only include configs that exist in the data
    config_order = [c for c in full_config_order if c in all_configs_found]
    
    if not config_order:
        return None
    
    # Create figure
    fig, ax = plt.subplots(figsize=(10, 6))
    
    models = list(model_data.keys())
    x = np.arange(len(config_order))
    
    for i, model in enumerate(models):
        memories = []
        for config in config_order:
            mem = model_data[model].get(config, 0)
            memories.append(mem if mem > 0 else np.nan)
        
        color = model_colors[i % len(model_colors)]
        marker = markers[i % len(markers)]
        
        ax.plot(x, memories, marker=marker, markersize=10, linewidth=2.5,
                label=get_model_display_name(model), color=color)
    
    ax.set_ylabel('Peak Memory (GB)', fontsize=12, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([config_display.get(c, c) for c in config_order], fontsize=11)
    ax.legend(loc='upper right', fontsize=10)
    ax.yaxis.grid(True, linestyle='--', alpha=0.7)
    ax.set_axisbelow(True)
    ax.set_title('Training Memory with Progressive Optimizations', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    
    # Save figure
    save_figure(fig, str(output_path / 'training_memory'))
    
    return fig


def generate_lora_ablation_figures(
    results: Dict[str, Any],
    output_dir: Union[str, Path],
    formats: List[str] = ['png', 'pdf'],
) -> List[str]:
    """Generate figures for LoRA ablation benchmark."""
    check_matplotlib()
    setup_publication_style()
    
    output_path = Path(output_dir) / 'figures'
    output_path.mkdir(parents=True, exist_ok=True)
    saved_paths = []
    
    # Get LoRA ablation data
    lora_ablation = results.get('lora_ablation', {})
    if not lora_ablation:
        print("  No LoRA ablation data found")
        return saved_paths
    
    # Check if this is multi-model structure (keys are model names) or single-model (has 'ablation_results' directly)
    is_multi_model = 'ablation_results' not in lora_ablation
    
    if is_multi_model:
        # Multi-model results: iterate over each model
        for model_name, model_data in lora_ablation.items():
            if not isinstance(model_data, dict):
                continue
            if 'ablation_results' not in model_data:
                continue
            
            try:
                # Wrap model data in the format expected by plot_lora_ablation
                wrapped_results = {'lora_ablation': model_data}
                safe_model_name = model_name.replace('/', '_').replace(' ', '_')
                fig = plot_lora_ablation(wrapped_results, save_path=str(output_path / f'lora_ablation_{safe_model_name}'))
                saved_paths.extend([str(output_path / f'lora_ablation_{safe_model_name}.{fmt}') for fmt in formats])
                plt.close(fig)
                print(f"  Generated LoRA ablation figure for {model_name}")
            except Exception as e:
                print(f"  Warning: Could not generate LoRA ablation figure for {model_name}: {e}")
    else:
        # Single-model results: use existing logic
        try:
            fig = plot_lora_ablation(results, save_path=str(output_path / 'lora_ablation'))
            saved_paths.extend([str(output_path / f'lora_ablation.{fmt}') for fmt in formats])
            plt.close(fig)
            print(f"  Generated LoRA ablation figure")
        except Exception as e:
            print(f"  Warning: Could not generate LoRA ablation figure: {e}")
    
    return saved_paths


def generate_quantization_metrics_figures(
    results: Union[Dict[str, Any], List[Dict[str, Any]]],
    output_dir: Union[str, Path],
    formats: List[str] = ['png', 'pdf'],
) -> List[str]:
    """Generate figures for quantization metrics benchmark."""
    check_matplotlib()
    setup_publication_style()
    
    output_path = Path(output_dir) / 'figures'
    output_path.mkdir(parents=True, exist_ok=True)
    saved_paths = []
    
    # Get quantization metrics data - handle both nested and flat formats
    if isinstance(results, list):
        # Flat format: results is already the list of metrics
        quant_metrics = results
    else:
        # Nested format: results['quantization_metrics'] or results['quantization'] is the list
        quant_metrics = results.get('quantization_metrics', []) or results.get('quantization', [])
    
    if not quant_metrics:
        print("  No quantization metrics data found")
        return saved_paths
    
    # Parse string representations if needed
    if quant_metrics and isinstance(quant_metrics[0], str):
        quant_metrics = parse_dataclass_list(quant_metrics)
        # Filter out parsing failures
        quant_metrics = [m for m in quant_metrics if '_class' in m or 'model_alias' in m]
    
    if not quant_metrics:
        print("  No valid quantization metrics data after parsing")
        return saved_paths
    
    try:
        figures = _plot_quantization_metrics_per_task(quant_metrics, output_path)
        for fig_name, fig in figures.items():
            saved_paths.extend([str(output_path / f'{fig_name}.{fmt}') for fmt in formats])
            plt.close(fig)
            print(f"  Generated quantization metrics figure: {fig_name}")
    except Exception as e:
        print(f"  Warning: Could not generate quantization metrics figures: {e}")
    
    return saved_paths


def _plot_quantization_metrics_per_task(
    quant_metrics: List[Dict[str, Any]],
    output_path: Path,
) -> Dict[str, Any]:
    """Plot quantization impact per task and per metric with 2x2 model subplots."""
    check_matplotlib()

    if not quant_metrics:
        return {}

    tasks = sorted(set(entry.get('task', 'unknown') for entry in quant_metrics))
    models = ['genalm-110m', 'genalm-336m', 'nt-500m', 'nt-2.5b']
    # Quantization modes within efficient implementations ('none' = BF16 efficient default)
    # Note: FP32 original baseline is compared separately in baseline_comparison benchmarks
    quant_modes = ['none', '8bit', '4bit']
    quant_display = {'none': 'BF16', '8bit': '8-bit', '4bit': '4-bit'}  # BF16 = efficient, not original FP32

    metric_candidates = [
        'accuracy', 'f1', 'auroc', 'auprc',
        'training_time_s', 'inference_time_s', 'peak_memory_gb'
    ]

    # Determine metrics that exist in data
    metrics = []
    for metric in metric_candidates:
        if any(e.get(metric) is not None for e in quant_metrics):
            metrics.append(metric)

    def _metric_label(metric: str) -> str:
        if metric in ['accuracy', 'f1', 'auroc', 'auprc']:
            return f"{metric.upper()} (%)"
        if metric == 'peak_memory_gb':
            return "Peak Memory (GB)"
        if metric == 'training_time_s':
            return "Training Time (s)"
        if metric == 'inference_time_s':
            return "Inference Time (s)"
        return metric

    figures = {}

    for task in tasks:
        for metric in metrics:
            # Skip if no data for task+metric
            if not any(e.get('task') == task and e.get(metric) is not None for e in quant_metrics):
                continue

            fig, axes = plt.subplots(2, 2, figsize=(12, 8))
            axes_flat = axes.flatten()

            for idx, model in enumerate(models):
                ax = axes_flat[idx]
                values = []
                for quant in quant_modes:
                    matching = [
                        e for e in quant_metrics
                        if e.get('task') == task
                        and e.get('model_alias') == model
                        and (e.get('quantization') or 'none') == quant
                    ]
                    if matching:
                        val = matching[0].get(metric, 0) or 0
                    else:
                        val = 0
                    if metric in ['accuracy', 'f1', 'auroc', 'auprc'] and val <= 1:
                        val *= 100
                    values.append(val)

                ax.bar(range(len(quant_modes)), values,
                       color=[COLORS['quantization'].get(q, COLORS['neutral']) for q in quant_modes],
                       edgecolor='black', linewidth=0.8)
                ax.set_title(get_model_display_name(model))
                ax.set_xticks(range(len(quant_modes)))
                ax.set_xticklabels([quant_display[q] for q in quant_modes])
                ax.set_ylabel(_metric_label(metric))
                ax.grid(True, alpha=0.3, axis='y')

            fig.suptitle(
                f"Quantization: {task.replace('_', ' ').title()} ({_metric_label(metric)})",
                fontsize=12, fontweight='bold', y=1.02
            )
            plt.tight_layout()

            fig_name = f"quantization_{task}_{metric}"
            save_figure(fig, str(output_path / fig_name))
            figures[fig_name] = fig

    return figures


def generate_downstream_baseline_figures(
    results: Dict[str, Any],
    output_dir: Union[str, Path],
    formats: List[str] = ['png', 'pdf'],
) -> List[str]:
    """Generate figures for downstream baseline comparison benchmark."""
    check_matplotlib()
    setup_publication_style()
    
    output_path = Path(output_dir) / 'figures'
    output_path.mkdir(parents=True, exist_ok=True)
    saved_paths = []
    
    # Get downstream baseline data - support both key names
    downstream_baseline = results.get('downstream_baseline', {}) or results.get('efficiency_comparison', {})
    if not downstream_baseline:
        print("  No downstream baseline data found")
        return saved_paths
    
    try:
        entries, models, tasks = _extract_downstream_baseline_entries(downstream_baseline)
        for task in tasks:
            fig = _plot_downstream_baseline_task(task, entries, models, output_path)
            if fig:
                safe_task = task.replace(' ', '_')
                saved_paths.extend([str(output_path / f'downstream_baseline_{safe_task}.{fmt}') for fmt in formats])
                plt.close(fig)
                print(f"  Generated downstream baseline figure for task: {task}")
    except Exception as e:
        print(f"  Warning: Could not generate downstream baseline figures: {e}")
    
    return saved_paths


def _extract_downstream_baseline_entries(
    downstream_baseline: Dict[str, Any],
) -> Tuple[List[Dict[str, Any]], List[str], List[str]]:
    """Extract baseline/efficient entries and model/task lists."""
    results_data = downstream_baseline.get('results', downstream_baseline)

    if 'results' not in downstream_baseline and not any(
        isinstance(v, dict) and any(
            isinstance(vv, dict) and ('baseline' in vv or 'efficient' in vv)
            for vv in v.values() if isinstance(vv, dict)
        ) for v in downstream_baseline.values() if isinstance(v, dict)
    ):
        raise ValueError("Data structure not recognized for downstream baseline")

    entries = []
    for model_key, model_data in results_data.items():
        if not isinstance(model_data, dict):
            continue
        if model_key in ['config', 'summaries', 'system_info']:
            continue
        for task_key, task_data in model_data.items():
            if isinstance(task_data, dict) and ('baseline' in task_data or 'efficient' in task_data):
                entries.append({
                    'model': model_key,
                    'task': task_key,
                    'baseline': task_data.get('baseline', {}),
                    'efficient': task_data.get('efficient', {}),
                })

    if not entries:
        raise ValueError("No entries found in downstream baseline data")

    models = sorted(set(e['model'] for e in entries))
    tasks = sorted(set(e['task'] for e in entries))
    return entries, models, tasks


def _plot_downstream_baseline_task(
    task: str,
    entries: List[Dict[str, Any]],
    models: List[str],
    output_path: Path,
) -> Any:
    """Plot baseline vs efficient comparison for a single downstream task.
    
    Creates a 1x3 figure with:
    - Panel 1: Accuracy
    - Panel 2: Peak GPU Memory
    - Panel 3: Total Training Time
    
    Uses model colors with hatch patterns to distinguish baseline vs efficient:
    - Baseline (Attention + LoRA): No hatch
    - Efficient (FlashAttention + LoRA): Diagonal hatch (//)
    """
    check_matplotlib()
    from matplotlib.patches import Patch

    model_order = ['genalm-110m', 'genalm-336m', 'nt-500m', 'nt-2.5b']
    models = [m for m in model_order if m in models] + [m for m in models if m not in model_order]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    x = np.arange(len(models))
    width = 0.35

    # Hatch patterns for implementation variants
    baseline_hatch = ''      # No hatch for baseline
    efficient_hatch = '//'   # Diagonal hatch for efficient

    def _get_entry(model_key: str):
        for e in entries:
            if e['model'] == model_key and e['task'] == task:
                return e
        return None

    # Panel 1: Accuracy
    ax1 = axes[0]
    baseline_accs = []
    efficient_accs = []
    for model in models:
        entry = _get_entry(model)
        b_acc = entry['baseline'].get('accuracy', 0) if entry else 0
        e_acc = entry['efficient'].get('accuracy', 0) if entry else 0
        baseline_accs.append(b_acc * 100 if b_acc <= 1 else b_acc)
        efficient_accs.append(e_acc * 100 if e_acc <= 1 else e_acc)

    # Plot bars with model colors and hatch patterns
    for i, model in enumerate(models):
        color = MODEL_COLORS.get(model, f'C{i}')
        ax1.bar(x[i] - width/2, baseline_accs[i], width, color=color, 
                edgecolor='black', linewidth=1, hatch=baseline_hatch)
        ax1.bar(x[i] + width/2, efficient_accs[i], width, color=color,
                edgecolor='black', linewidth=1, hatch=efficient_hatch)

    ax1.set_xlabel('Model')
    ax1.set_ylabel('Accuracy (%)')
    ax1.set_title('Accuracy')
    ax1.set_xticks(x)
    ax1.set_xticklabels([get_model_display_name(m) for m in models], rotation=15, ha='right')
    ax1.set_ylim(0, 105)
    ax1.grid(True, alpha=0.3, axis='y')

    # Create legend for implementation variants (only on first subplot)
    legend_elements = [
        Patch(facecolor='gray', edgecolor='black', hatch='', label='Baseline'),
        Patch(facecolor='gray', edgecolor='black', hatch='//', label='Efficient'),
    ]
    ax1.legend(handles=legend_elements, loc='upper left', fontsize=9)

    # Panel 2: Peak Memory
    ax2 = axes[1]
    baseline_mem = []
    efficient_mem = []
    for model in models:
        entry = _get_entry(model)
        baseline_mem.append(entry['baseline'].get('peak_memory_gb', 0) if entry else 0)
        efficient_mem.append(entry['efficient'].get('peak_memory_gb', 0) if entry else 0)

    for i, model in enumerate(models):
        color = MODEL_COLORS.get(model, f'C{i}')
        ax2.bar(x[i] - width/2, baseline_mem[i], width, color=color,
                edgecolor='black', linewidth=1, hatch=baseline_hatch)
        ax2.bar(x[i] + width/2, efficient_mem[i], width, color=color,
                edgecolor='black', linewidth=1, hatch=efficient_hatch)

    ax2.set_xlabel('Model')
    ax2.set_ylabel('Peak Memory (GB)')
    ax2.set_title('Peak GPU Memory')
    ax2.set_xticks(x)
    ax2.set_xticklabels([get_model_display_name(m) for m in models], rotation=15, ha='right')
    ax2.grid(True, alpha=0.3, axis='y')

    # Panel 3: Training Time
    ax3 = axes[2]
    baseline_times = []
    efficient_times = []
    for model in models:
        entry = _get_entry(model)
        baseline_times.append(entry['baseline'].get('training_time_s', 0) if entry else 0)
        efficient_times.append(entry['efficient'].get('training_time_s', 0) if entry else 0)

    for i, model in enumerate(models):
        color = MODEL_COLORS.get(model, f'C{i}')
        ax3.bar(x[i] - width/2, baseline_times[i], width, color=color,
                edgecolor='black', linewidth=1, hatch=baseline_hatch)
        ax3.bar(x[i] + width/2, efficient_times[i], width, color=color,
                edgecolor='black', linewidth=1, hatch=efficient_hatch)

    ax3.set_xlabel('Model')
    ax3.set_ylabel('Training Time (s)')
    ax3.set_title('Total Training Time (5 epochs)')
    ax3.set_xticks(x)
    ax3.set_xticklabels([get_model_display_name(m) for m in models], rotation=15, ha='right')
    ax3.grid(True, alpha=0.3, axis='y')

    fig.suptitle(f'Downstream Task: {task} (Baseline vs Efficient)',
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    save_figure(fig, str(output_path / f'downstream_baseline_{task.replace(" ", "_")}'))
    return fig


def _plot_downstream_baseline_comparison(
    downstream_baseline: Dict[str, Any],
    output_path: Path,
) -> Any:
    """Plot downstream baseline vs efficient comparison.
    
    Handles the nested data structure:
    {
        "config": {...},
        "results": {
            "model_name": {
                "task_name": {
                    "baseline": {...},
                    "efficient": {...}
                }
            }
        },
        "summaries": [...]
    }
    """
    check_matplotlib()
    
    # Extract results from nested structure
    # The data comes in as downstream_baseline which has 'results' key
    results_data = downstream_baseline.get('results', downstream_baseline)
    
    # Also check if we got the full results dict with 'downstream_baseline' key
    if 'results' not in downstream_baseline and not any(
        isinstance(v, dict) and any(
            isinstance(vv, dict) and ('baseline' in vv or 'efficient' in vv) 
            for vv in v.values() if isinstance(vv, dict)
        ) for v in downstream_baseline.values() if isinstance(v, dict)
    ):
        print("  Data structure not recognized for downstream baseline")
        return None
    
    # Parse the nested structure: results -> model -> task -> baseline/efficient
    entries = []
    for model_key, model_data in results_data.items():
        if not isinstance(model_data, dict):
            continue
        # Skip non-model keys like 'config', 'summaries'
        if model_key in ['config', 'summaries', 'system_info']:
            continue
        for task_key, task_data in model_data.items():
            if isinstance(task_data, dict) and ('baseline' in task_data or 'efficient' in task_data):
                entry = {
                    'model': model_key,
                    'task': task_key,
                    'baseline': task_data.get('baseline', {}),
                    'efficient': task_data.get('efficient', {}),
                }
                entries.append(entry)
    
    if not entries:
        print("  No entries found in downstream baseline data")
        return None
    
    # Get unique models and tasks
    models = sorted(set(e['model'] for e in entries))
    tasks = sorted(set(e['task'] for e in entries))
    
    if not tasks or not models:
        print("  No tasks or models found")
        return None
    
    # Create a more comprehensive figure with 2x2 layout
    # Top row: Accuracy and F1 by model
    # Bottom row: Memory reduction and Training speedup
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Define model order for x-axis
    model_order = ['genalm-110m', 'genalm-336m', 'nt-500m', 'nt-2.5b']
    models = [m for m in model_order if m in models] + [m for m in models if m not in model_order]
    
    x = np.arange(len(models))
    width = 0.35
    
    # Panel 1: Accuracy by model (averaged across tasks)
    ax1 = axes[0, 0]
    baseline_accs = []
    efficient_accs = []
    
    for model in models:
        model_entries = [e for e in entries if e['model'] == model]
        if model_entries:
            b_acc = np.mean([e['baseline'].get('accuracy', 0) for e in model_entries]) * 100
            e_acc = np.mean([e['efficient'].get('accuracy', 0) for e in model_entries]) * 100
            baseline_accs.append(b_acc)
            efficient_accs.append(e_acc)
        else:
            baseline_accs.append(0)
            efficient_accs.append(0)
    
    bars1 = ax1.bar(x - width/2, baseline_accs, width, label='Original (BF16)', 
                    color=COLORS['original'], edgecolor='black', linewidth=1)
    bars2 = ax1.bar(x + width/2, efficient_accs, width, label='Efficient (BF16)',
                    color=COLORS['efficient'], edgecolor='black', linewidth=1)
    
    ax1.set_xlabel('Model')
    ax1.set_ylabel('Accuracy (%)')
    ax1.set_title('Task Accuracy (avg across tasks)')
    ax1.set_xticks(x)
    ax1.set_xticklabels(models, rotation=45, ha='right')
    ax1.legend(loc='lower right')
    ax1.set_ylim(0, 105)
    
    # Add value labels
    for bar in bars1:
        height = bar.get_height()
        if height > 0:
            ax1.annotate(f'{height:.1f}',
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3), textcoords="offset points",
                        ha='center', va='bottom', fontsize=8)
    for bar in bars2:
        height = bar.get_height()
        if height > 0:
            ax1.annotate(f'{height:.1f}',
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3), textcoords="offset points",
                        ha='center', va='bottom', fontsize=8)
    
    # Panel 2: AUROC by model (averaged across tasks)
    ax2 = axes[0, 1]
    baseline_aurocs = []
    efficient_aurocs = []
    
    for model in models:
        model_entries = [e for e in entries if e['model'] == model]
        if model_entries:
            b_auroc = np.mean([e['baseline'].get('auroc', 0) for e in model_entries]) * 100
            e_auroc = np.mean([e['efficient'].get('auroc', 0) for e in model_entries]) * 100
            baseline_aurocs.append(b_auroc)
            efficient_aurocs.append(e_auroc)
        else:
            baseline_aurocs.append(0)
            efficient_aurocs.append(0)
    
    bars1 = ax2.bar(x - width/2, baseline_aurocs, width, label='Original (BF16)',
                    color=COLORS['original'], edgecolor='black', linewidth=1)
    bars2 = ax2.bar(x + width/2, efficient_aurocs, width, label='Efficient (BF16)',
                    color=COLORS['efficient'], edgecolor='black', linewidth=1)
    
    ax2.set_xlabel('Model')
    ax2.set_ylabel('AUROC (%)')
    ax2.set_title('AUROC (avg across tasks)')
    ax2.set_xticks(x)
    ax2.set_xticklabels(models, rotation=45, ha='right')
    ax2.legend(loc='lower right')
    ax2.set_ylim(0, 105)
    
    # Panel 3: Peak Memory comparison
    ax3 = axes[1, 0]
    baseline_mem = []
    efficient_mem = []
    
    for model in models:
        model_entries = [e for e in entries if e['model'] == model]
        if model_entries:
            b_mem = np.mean([e['baseline'].get('peak_memory_gb', 0) for e in model_entries])
            e_mem = np.mean([e['efficient'].get('peak_memory_gb', 0) for e in model_entries])
            baseline_mem.append(b_mem)
            efficient_mem.append(e_mem)
        else:
            baseline_mem.append(0)
            efficient_mem.append(0)
    
    bars1 = ax3.bar(x - width/2, baseline_mem, width, label='Original (BF16)',
                    color=COLORS['original'], edgecolor='black', linewidth=1)
    bars2 = ax3.bar(x + width/2, efficient_mem, width, label='Efficient (BF16)',
                    color=COLORS['efficient'], edgecolor='black', linewidth=1)
    
    ax3.set_xlabel('Model')
    ax3.set_ylabel('Peak Memory (GB)')
    ax3.set_title('Peak GPU Memory')
    ax3.set_xticks(x)
    ax3.set_xticklabels(models, rotation=45, ha='right')
    ax3.legend(loc='upper left')
    
    # Add memory reduction labels
    for i, (b, e) in enumerate(zip(baseline_mem, efficient_mem)):
        if b > 0 and e > 0:
            reduction = b / e
            # Annotation removed: ax3.annotate(f'{reduction:.1f}x',
                        # xy=(x[i], max(b, e)),
                        # xytext=(0, 5), textcoords="offset points",
                        # ha='center', va='bottom', fontsize=9, fontweight='bold',
                        # color=COLORS['efficient'])
    
    # Panel 4: Training Time comparison
    ax4 = axes[1, 1]
    baseline_times = []
    efficient_times = []
    
    for model in models:
        model_entries = [e for e in entries if e['model'] == model]
        if model_entries:
            b_time = np.mean([e['baseline'].get('training_time_s', 0) for e in model_entries])
            e_time = np.mean([e['efficient'].get('training_time_s', 0) for e in model_entries])
            baseline_times.append(b_time)
            efficient_times.append(e_time)
        else:
            baseline_times.append(0)
            efficient_times.append(0)
    
    bars1 = ax4.bar(x - width/2, baseline_times, width, label='Original (BF16)',
                    color=COLORS['original'], edgecolor='black', linewidth=1)
    bars2 = ax4.bar(x + width/2, efficient_times, width, label='Efficient (BF16)',
                    color=COLORS['efficient'], edgecolor='black', linewidth=1)
    
    ax4.set_xlabel('Model')
    ax4.set_ylabel('Training Time (s)')
    ax4.set_title('Total Training Time (5 epochs)')
    ax4.set_xticks(x)
    ax4.set_xticklabels(models, rotation=45, ha='right')
    ax4.legend(loc='upper left')
    
    fig.suptitle('Downstream Task: Baseline vs Efficient Implementation', 
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    save_figure(fig, str(output_path / 'downstream_baseline'))
    
    return fig


def generate_downstream_lora_figures(
    results: Dict[str, Any],
    output_dir: Union[str, Path],
    formats: List[str] = ['png', 'pdf'],
) -> List[str]:
    """
    Generate figures for downstream task results with LoRA fine-tuning.
    
    Handles the nested structure: downstream.{model}.{task}.{results}
    
    Args:
        results: Benchmark results dictionary with 'downstream' key.
        output_dir: Directory to save figures.
        formats: Output formats (default: png and pdf).
        
    Returns:
        List of saved figure paths.
    """
    check_matplotlib()
    setup_publication_style()
    
    output_path = Path(output_dir) / 'figures'
    output_path.mkdir(parents=True, exist_ok=True)
    saved_paths = []
    
    # Get downstream data
    downstream = results.get('downstream', {})
    if not downstream:
        print("  No downstream data found")
        return saved_paths
    
    # Collect all data
    all_data = []
    for model_name, tasks in downstream.items():
        if not isinstance(tasks, dict):
            continue
        for task_name, task_data in tasks.items():
            if not isinstance(task_data, dict):
                continue
            test_metrics = task_data.get('test_metrics', {})
            if test_metrics:
                all_data.append({
                    'model': model_name,
                    'task': task_name,
                    'accuracy': test_metrics.get('accuracy', 0),
                    'f1_score': test_metrics.get('f1_score', 0),
                    'auroc': test_metrics.get('auroc', 0),
                    'auprc': test_metrics.get('auprc', 0),
                    'training_time': task_data.get('training_time_seconds', 0),
                })
    
    if not all_data:
        print("  No valid downstream task data found")
        return saved_paths
    
    # Create figure
    try:
        fig = _plot_downstream_lora_results(all_data, output_path)
        if fig:
            saved_paths.extend([str(output_path / f'downstream_lora.{fmt}') for fmt in formats])
            plt.close(fig)
            print(f"  Generated downstream LoRA figure")
    except Exception as e:
        print(f"  Warning: Could not generate downstream LoRA figure: {e}")
    
    return saved_paths


def _plot_downstream_lora_results(
    data: List[Dict[str, Any]],
    output_path: Path,
) -> Any:
    """Plot downstream task results with LoRA fine-tuning."""
    check_matplotlib()
    
    if not data:
        return None
    
    # Get unique models and tasks
    models = sorted(set(d['model'] for d in data))
    tasks = sorted(set(d['task'] for d in data))
    
    # Create 2x2 subplot
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Model colors from centralized palette
    model_colors = MODEL_COLORS
    
    x = np.arange(len(tasks))
    width = 0.8 / len(models)
    
    # Panel 1: Accuracy by model and task
    ax1 = axes[0, 0]
    for i, model in enumerate(models):
        accs = []
        for task in tasks:
            matching = [d for d in data if d['model'] == model and d['task'] == task]
            acc = matching[0]['accuracy'] * 100 if matching else 0
            accs.append(acc)
        
        color = model_colors.get(model, f'C{i}')
        ax1.bar(x + (i - len(models)/2 + 0.5) * width, accs, width,
                label=get_model_display_name(model), color=color,
                edgecolor='black', linewidth=0.5)
    
    ax1.set_xlabel('Task')
    ax1.set_ylabel('Accuracy (%)')
    ax1.set_title('Accuracy by Task and Model')
    ax1.set_xticks(x)
    ax1.set_xticklabels([t.replace('_', ' ').title() for t in tasks], rotation=45, ha='right')
    ax1.legend(loc='upper right', fontsize=8)
    ax1.set_ylim(0, 105)
    
    # Panel 2: F1 Score
    ax2 = axes[0, 1]
    for i, model in enumerate(models):
        f1s = []
        for task in tasks:
            matching = [d for d in data if d['model'] == model and d['task'] == task]
            f1 = matching[0]['f1_score'] * 100 if matching else 0
            f1s.append(f1)
        
        color = model_colors.get(model, f'C{i}')
        ax2.bar(x + (i - len(models)/2 + 0.5) * width, f1s, width,
                label=get_model_display_name(model), color=color,
                edgecolor='black', linewidth=0.5)
    
    ax2.set_xlabel('Task')
    ax2.set_ylabel('F1 Score (%)')
    ax2.set_title('F1 Score by Task and Model')
    ax2.set_xticks(x)
    ax2.set_xticklabels([t.replace('_', ' ').title() for t in tasks], rotation=45, ha='right')
    ax2.legend(loc='upper right', fontsize=8)
    ax2.set_ylim(0, 105)
    
    # Panel 3: AUROC
    ax3 = axes[1, 0]
    for i, model in enumerate(models):
        aurocs = []
        for task in tasks:
            matching = [d for d in data if d['model'] == model and d['task'] == task]
            auroc = (matching[0]['auroc'] or 0) * 100 if matching else 0
            aurocs.append(auroc)
        
        color = model_colors.get(model, f'C{i}')
        ax3.bar(x + (i - len(models)/2 + 0.5) * width, aurocs, width,
                label=get_model_display_name(model), color=color,
                edgecolor='black', linewidth=0.5)
    
    ax3.set_xlabel('Task')
    ax3.set_ylabel('AUROC (%)')
    ax3.set_title('AUROC by Task and Model')
    ax3.set_xticks(x)
    ax3.set_xticklabels([t.replace('_', ' ').title() for t in tasks], rotation=45, ha='right')
    ax3.legend(loc='upper right', fontsize=8)
    ax3.set_ylim(0, 105)
    
    # Panel 4: Training Time
    ax4 = axes[1, 1]
    for i, model in enumerate(models):
        times = []
        for task in tasks:
            matching = [d for d in data if d['model'] == model and d['task'] == task]
            time_s = matching[0]['training_time'] if matching else 0
            times.append(time_s)
        
        color = model_colors.get(model, f'C{i}')
        ax4.bar(x + (i - len(models)/2 + 0.5) * width, times, width,
                label=get_model_display_name(model), color=color,
                edgecolor='black', linewidth=0.5)
    
    ax4.set_xlabel('Task')
    ax4.set_ylabel('Training Time (s)')
    ax4.set_title('Training Time by Task and Model')
    ax4.set_xticks(x)
    ax4.set_xticklabels([t.replace('_', ' ').title() for t in tasks], rotation=45, ha='right')
    ax4.legend(loc='upper right', fontsize=8)
    
    fig.suptitle('Downstream Task Performance with LoRA Fine-tuning', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    save_figure(fig, str(output_path / 'downstream_lora'))
    
    return fig


def generate_inference_scaling_figures(
    results_dir: Union[str, Path],
    output_dir: Union[str, Path],
    formats: List[str] = ['png', 'pdf'],
) -> List[str]:
    """
    Generate memory, speed, and latency scaling figures from per-model inference benchmark results.
    
    Reads data from {model}/inference/memory.json and 
    {model}/inference/speed.json files (also supports legacy _benchmark_results.json names).
    
    Generates:
        - memory_scaling.{png,pdf}: Peak memory vs sequence length and batch size
        - speed_scaling.{png,pdf}: Throughput vs sequence length and batch size
        - latency_scaling.{png,pdf}: Latency vs sequence length and batch size
    
    Args:
        results_dir: Directory containing per-model inference results.
        output_dir: Directory to save figures.
        formats: Output formats (default: png and pdf).
        
    Returns:
        List of saved figure paths.
    """
    check_matplotlib()
    setup_publication_style()
    
    results_path = Path(results_dir)
    output_path = Path(output_dir) / 'figures'
    output_path.mkdir(parents=True, exist_ok=True)
    saved_paths = []
    
    # Collect data from all models
    memory_data = {}  # model -> {seq_lengths: [...], batch_sizes: [...]}
    speed_data = {}   # model -> {seq_lengths: [...], batch_sizes: [...]}
    
    # Find all model directories
    model_dirs = [d for d in results_path.iterdir() 
                  if d.is_dir() and (d / 'inference').exists()]
    
    for model_dir in model_dirs:
        model_name = model_dir.name
        inference_dir = model_dir / 'inference'
        
        # Load memory benchmark
        # Try standardized name first, then legacy
        memory_file = inference_dir / 'memory.json'
        if not memory_file.exists():
            memory_file = inference_dir / 'memory_benchmark_results.json'
        if memory_file.exists():
            try:
                with open(memory_file) as f:
                    mem_results = json.load(f)
                benchmarks = mem_results.get('benchmarks', {})
                seq_lengths = benchmarks.get('sequence_lengths', [])
                batch_sizes = benchmarks.get('batch_sizes', [])
                memory_data[model_name] = {
                    'seq_lengths': seq_lengths,
                    'batch_sizes': batch_sizes,
                }
            except Exception as e:
                print(f"  Warning: Could not load memory benchmark for {model_name}: {e}")
        
        # Load speed benchmark
        # Try standardized name first, then legacy
        speed_file = inference_dir / 'speed.json'
        if not speed_file.exists():
            speed_file = inference_dir / 'speed_benchmark_results.json'
        if speed_file.exists():
            try:
                with open(speed_file) as f:
                    spd_results = json.load(f)
                benchmarks = spd_results.get('benchmarks', {})
                seq_lengths = benchmarks.get('sequence_lengths', [])
                batch_sizes = benchmarks.get('batch_sizes', [])
                speed_data[model_name] = {
                    'seq_lengths': seq_lengths,
                    'batch_sizes': batch_sizes,
                }
            except Exception as e:
                print(f"  Warning: Could not load speed benchmark for {model_name}: {e}")
    
    if not memory_data and not speed_data:
        print("  No inference benchmark data found")
        return saved_paths
    
    # Generate memory scaling figures
    if memory_data:
        try:
            # Pass speed_data to filter entries where speed benchmark had OOM
            fig = _plot_memory_scaling(memory_data, output_path, speed_data=speed_data)
            if fig:
                saved_paths.extend([str(output_path / f'memory_scaling.{fmt}') for fmt in formats])
                plt.close(fig)
                print(f"  Generated memory scaling figures")
        except Exception as e:
            print(f"  Warning: Could not generate memory scaling figures: {e}")
    
    # Generate speed scaling figures
    if speed_data:
        try:
            fig = _plot_speed_scaling(speed_data, output_path)
            if fig:
                saved_paths.extend([str(output_path / f'speed_scaling.{fmt}') for fmt in formats])
                plt.close(fig)
                print(f"  Generated speed scaling figures")
        except Exception as e:
            print(f"  Warning: Could not generate speed scaling figures: {e}")
    
    # Generate latency scaling figures
    if speed_data:
        try:
            fig = _plot_latency_scaling(speed_data, output_path)
            if fig:
                saved_paths.extend([str(output_path / f'latency_scaling.{fmt}') for fmt in formats])
                plt.close(fig)
                print(f"  Generated latency scaling figures")
        except Exception as e:
            print(f"  Warning: Could not generate latency scaling figures: {e}")
    
    return saved_paths


def generate_quantization_embedding_figures(
    results_dir: Union[str, Path],
    output_dir: Union[str, Path],
    formats: List[str] = ['png', 'pdf'],
) -> List[str]:
    """
    Generate quantization figures from per-model inference results.
    
    Reads data from {model}/inference/quantization.json or summary.json
    and creates figures showing:
    - quantization_embedding.{png,pdf}: 2x2 figure with embedding cosine similarity,
      log probability correlation, memory usage, and trade-off scatter plot
    - quantization_multi_model.{png,pdf}: 3-panel figure showing memory, throughput,
      and embedding similarity with models on x-axis, bars colored by quantization level
    
    Args:
        results_dir: Directory containing per-model inference results.
        output_dir: Directory to save figures.
        formats: Output formats (default: png and pdf).
        
    Returns:
        List of saved figure paths.
    """
    check_matplotlib()
    setup_publication_style()
    
    results_path = Path(results_dir)
    output_path = Path(output_dir) / 'figures'
    output_path.mkdir(parents=True, exist_ok=True)
    saved_paths = []
    
    # Collect quantization data from all models
    quant_data = {}  # model -> {mode: {cosine_sim, log_prob_corr, memory, ...}}
    
    # Try loading from summary.json first (standardized), then benchmark_summary.json (legacy)
    summary_file = results_path / 'summary.json'
    if not summary_file.exists():
        summary_file = results_path / 'benchmark_summary.json'
    if summary_file.exists():
        try:
            with open(summary_file) as f:
                summary = json.load(f)
            
            # Extract from inference.{model}.benchmarks.quantization structure
            inference = summary.get('inference', {})
            for model_name, model_data in inference.items():
                if not isinstance(model_data, dict):
                    continue
                benchmarks = model_data.get('benchmarks', {})
                quant = benchmarks.get('quantization', {})
                if quant:
                    quant_data[model_name] = quant
        except Exception as e:
            print(f"  Warning: Could not load summary.json: {e}")
    
    # Also try per-model directories
    model_dirs = [d for d in results_path.iterdir() 
                  if d.is_dir() and (d / 'inference').exists()]
    
    for model_dir in model_dirs:
        model_name = model_dir.name
        if model_name in quant_data:
            continue  # Already loaded from summary
        
        inference_dir = model_dir / 'inference'
        
        # Try quantization_benchmark.json
        quant_file = inference_dir / 'quantization_benchmark.json'
        if quant_file.exists():
            try:
                with open(quant_file) as f:
                    quant_results = json.load(f)
                quant_data[model_name] = quant_results
            except Exception as e:
                print(f"  Warning: Could not load quantization benchmark for {model_name}: {e}")
    
    if not quant_data:
        print("  No quantization embedding data found")
        return saved_paths
    
    # Generate figures
    try:
        fig = _plot_quantization_embedding_comparison(quant_data, output_path)
        if fig:
            saved_paths.extend([str(output_path / f'quantization_embedding.{fmt}') for fmt in formats])
            plt.close(fig)
            print(f"  Generated quantization embedding comparison figure")
    except Exception as e:
        print(f"  Warning: Could not generate quantization embedding figure: {e}")
    
    # Generate multi-model quantization comparison (3 panels: memory, throughput, embedding similarity)
    try:
        fig = plot_quantization_multi_model_comparison(quant_data, output_path)
        if fig:
            saved_paths.extend([str(output_path / f'quantization_multi_model.{fmt}') for fmt in formats])
            plt.close(fig)
            print(f"  Generated quantization multi-model comparison figure")
    except Exception as e:
        print(f"  Warning: Could not generate quantization multi-model comparison figure: {e}")
    
    # Generate quantization embedding v2 (2 panels with hatched bars: cosine similarity, memory)
    try:
        fig = plot_quantization_embedding_v2(quant_data, output_path)
        if fig:
            saved_paths.extend([str(output_path / f'quantization_embedding_v2.{fmt}') for fmt in formats])
            plt.close(fig)
            print(f"  Generated quantization embedding v2 figure")
    except Exception as e:
        print(f"  Warning: Could not generate quantization embedding v2 figure: {e}")
    
    return saved_paths


def _plot_quantization_embedding_comparison(
    quant_data: Dict[str, Any],
    output_path: Path,
) -> Any:
    """
    Plot embedding cosine similarity and memory usage across quantization levels.
    
    Creates a 1x2 figure:
    - Left: Embedding cosine similarity per model
    - Right: Memory usage per quantization level
    """
    check_matplotlib()
    
    if not quant_data:
        return None
    
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    
    # Model colors from centralized palette
    model_colors = MODEL_COLORS
    
    # Quantization modes within efficient implementations
    # 'none' = BF16 (efficient default, no quantization)
    # Note: FP32 original baseline is compared in baseline_comparison benchmarks
    quant_modes = ['none', '8bit', '4bit']
    quant_labels = ['BF16', '8-bit', '4-bit']  # BF16 = efficient, not original FP32
    
    # Sort models
    model_order = ['genalm-110m', 'genalm-336m', 'nt-500m', 'nt-2.5b']
    sorted_models = [m for m in model_order if m in quant_data] + \
                    [m for m in quant_data if m not in model_order]
    
    # Extract data
    x = np.arange(len(quant_modes))
    width = 0.2
    
    # Panel 1: Embedding Cosine Similarity
    ax1 = axes[0]
    for i, model_name in enumerate(sorted_models):
        model_quant = quant_data[model_name]
        benchmarks = model_quant.get('benchmarks', model_quant)
        accuracy_data = benchmarks.get('accuracy', {})
        
        cos_sims = []
        for mode in quant_modes:
            mode_data = accuracy_data.get(mode, {})
            cos_sim = mode_data.get('embedding_cosine_similarity', 1.0 if mode == 'none' else float('nan'))
            cos_sims.append(cos_sim)
        
        color = model_colors.get(model_name, f'C{i}')
        ax1.bar(x + i * width, cos_sims, width, label=get_model_display_name(model_name), color=color)
    
    ax1.set_xlabel('Quantization')
    ax1.set_ylabel('Cosine Similarity')
    ax1.set_title('Embedding Cosine Similarity')
    ax1.set_xticks(x + width * (len(sorted_models) - 1) / 2)
    ax1.set_xticklabels(quant_labels)
    ax1.set_ylim(0, 1)
    ax1.grid(True, alpha=0.3, axis='y')
    
    # Panel 2: Memory Usage
    ax2 = axes[1]
    for i, model_name in enumerate(sorted_models):
        model_quant = quant_data[model_name]
        benchmarks = model_quant.get('benchmarks', model_quant)
        memory_data = benchmarks.get('memory', {})
        
        memories = []
        for mode in quant_modes:
            mode_data = memory_data.get(mode, {})
            mem = mode_data.get('peak_memory_gb', float('nan'))
            memories.append(mem)
        
        color = model_colors.get(model_name, f'C{i}')
        ax2.bar(x + i * width, memories, width, label=get_model_display_name(model_name), color=color)
    
    ax2.set_xlabel('Quantization')
    ax2.set_ylabel('Peak Memory (GB)')
    ax2.set_title('Memory Usage')
    ax2.set_xticks(x + width * (len(sorted_models) - 1) / 2)
    ax2.set_xticklabels(quant_labels)
    ax2.legend(loc='upper right', fontsize=8)
    ax2.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    
    save_figure(fig, str(output_path / 'quantization_embedding'))
    
    return fig


def plot_quantization_multi_model_comparison(
    quant_data: Dict[str, Any],
    output_path: Path,
) -> Any:
    """
    Plot quantization impact across all models with 3 panels.
    
    Creates a 3-panel figure showing how quantization affects different metrics:
    - Panel 1: Memory (Peak Memory in GB)
    - Panel 2: Throughput (sequences per second)
    - Panel 3: Embedding Cosine Similarity
    
    X-axis shows models, bars are grouped and colored by quantization level.
    
    Args:
        quant_data: Dictionary mapping model names to quantization benchmark results.
                   Structure: {model_name: {'benchmarks': {'accuracy': {...}, 'memory': {...}, 'speed': {...}}}}
        output_path: Path to save the output figure.
        
    Returns:
        Matplotlib figure.
    """
    check_matplotlib()
    
    if not quant_data:
        return None
    
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    
    # Quantization colors
    quant_colors = {
        'none': '#3498db',   # Blue for BF16
        '8bit': '#2ecc71',   # Green for 8-bit
        '4bit': '#e74c3c',   # Red for 4-bit
    }
    quant_modes = ['none', '8bit', '4bit']
    quant_labels = ['BF16', '8-bit', '4-bit']
    
    # Sort models by size for consistent ordering
    model_order = ['genalm-110m', 'genalm-336m', 'nt-500m', 'nt-2.5b']
    sorted_models = [m for m in model_order if m in quant_data] + \
                    [m for m in quant_data if m not in model_order]
    
    if not sorted_models:
        return None
    
    x = np.arange(len(sorted_models))
    width = 0.25
    
    # Panel 1: Memory
    ax1 = axes[0]
    for i, mode in enumerate(quant_modes):
        memories = []
        for model_name in sorted_models:
            model_quant = quant_data[model_name]
            benchmarks = model_quant.get('benchmarks', model_quant)
            memory_data = benchmarks.get('memory', {})
            mode_data = memory_data.get(mode, {})
            mem = mode_data.get('peak_memory_gb', float('nan'))
            memories.append(mem)
        
        color = quant_colors.get(mode, f'C{i}')
        ax1.bar(x + i * width, memories, width, label=quant_labels[i], color=color, edgecolor='black', linewidth=0.5)
    
    ax1.set_xlabel('Model')
    ax1.set_ylabel('Peak Memory (GB)')
    ax1.set_title('Memory Usage by Quantization')
    ax1.set_xticks(x + width)
    ax1.set_xticklabels([get_model_display_name(m) for m in sorted_models], rotation=15, ha='right')
    ax1.legend(loc='upper left', fontsize=9)
    ax1.grid(True, alpha=0.3, axis='y')
    
    # Panel 2: Throughput
    ax2 = axes[1]
    for i, mode in enumerate(quant_modes):
        throughputs = []
        for model_name in sorted_models:
            model_quant = quant_data[model_name]
            benchmarks = model_quant.get('benchmarks', model_quant)
            speed_data = benchmarks.get('speed', {})
            mode_data = speed_data.get(mode, {})
            throughput = mode_data.get('throughput_seq_per_sec', float('nan'))
            throughputs.append(throughput)
        
        color = quant_colors.get(mode, f'C{i}')
        ax2.bar(x + i * width, throughputs, width, label=quant_labels[i], color=color, edgecolor='black', linewidth=0.5)
    
    ax2.set_xlabel('Model')
    ax2.set_ylabel('Throughput (seq/s)')
    ax2.set_title('Throughput by Quantization')
    ax2.set_xticks(x + width)
    ax2.set_xticklabels([get_model_display_name(m) for m in sorted_models], rotation=15, ha='right')
    ax2.legend(loc='upper right', fontsize=9)
    ax2.grid(True, alpha=0.3, axis='y')
    
    # Panel 3: Embedding Cosine Similarity
    ax3 = axes[2]
    for i, mode in enumerate(quant_modes):
        similarities = []
        for model_name in sorted_models:
            model_quant = quant_data[model_name]
            benchmarks = model_quant.get('benchmarks', model_quant)
            accuracy_data = benchmarks.get('accuracy', {})
            mode_data = accuracy_data.get(mode, {})
            # BF16 (none) is the baseline, so similarity is 1.0
            cos_sim = mode_data.get('embedding_cosine_similarity', 1.0 if mode == 'none' else float('nan'))
            similarities.append(cos_sim)
        
        color = quant_colors.get(mode, f'C{i}')
        ax3.bar(x + i * width, similarities, width, label=quant_labels[i], color=color, edgecolor='black', linewidth=0.5)
    
    ax3.set_xlabel('Model')
    ax3.set_ylabel('Cosine Similarity')
    ax3.set_title('Embedding Similarity by Quantization')
    ax3.set_xticks(x + width)
    ax3.set_xticklabels([get_model_display_name(m) for m in sorted_models], rotation=15, ha='right')
    ax3.set_ylim(0.9, 1.02)
    ax3.axhline(y=1.0, color='gray', linestyle='--', alpha=0.5, label='Perfect')
    ax3.legend(loc='lower left', fontsize=9)
    ax3.grid(True, alpha=0.3, axis='y')
    
    plt.suptitle('Quantization Impact Across Models', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    save_figure(fig, str(output_path / 'quantization_multi_model'))
    
    return fig


def plot_quantization_embedding_v2(
    quant_data: Dict[str, Any],
    output_path: Path,
) -> Any:
    """
    Plot quantization embedding comparison with models on x-axis and hatched bars.
    
    Creates a 2-panel figure:
    - Panel 1: Cosine Similarity (models on x-axis, bars by quantization with hatching)
    - Panel 2: Memory Usage (models on x-axis, bars by quantization with hatching)
    
    Uses model colors (same as quantization_embedding.png) with different hatch patterns
    for quantization levels:
    - BF16: no hatch (solid fill)
    - 8-bit: diagonal lines (//)
    - 4-bit: cross-hatch (xx)
    
    Args:
        quant_data: Dictionary mapping model names to quantization benchmark results.
                   Structure: {model_name: {'benchmarks': {'accuracy': {...}, 'memory': {...}, 'speed': {...}}}}
        output_path: Path to save the output figure.
        
    Returns:
        Matplotlib figure.
    """
    check_matplotlib()
    
    if not quant_data:
        return None
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Quantization settings with hatches
    quant_modes = ['none', '8bit', '4bit']
    quant_labels = ['BF16', '8-bit', '4-bit']
    quant_hatches = {
        'none': '',          # No hatch for BF16
        '8bit': '//',        # Diagonal lines for 8-bit
        '4bit': 'xx',        # Cross-hatch for 4-bit
    }
    
    # Sort models by size for consistent ordering
    model_order = ['genalm-110m', 'genalm-336m', 'nt-500m', 'nt-2.5b']
    sorted_models = [m for m in model_order if m in quant_data] + \
                    [m for m in quant_data if m not in model_order]
    
    if not sorted_models:
        return None
    
    x = np.arange(len(sorted_models))
    width = 0.25
    
    # Panel 1: Cosine Similarity
    ax1 = axes[0]
    for i, mode in enumerate(quant_modes):
        similarities = []
        colors = []
        for model_name in sorted_models:
            model_quant = quant_data[model_name]
            benchmarks = model_quant.get('benchmarks', model_quant)
            accuracy_data = benchmarks.get('accuracy', {})
            mode_data = accuracy_data.get(mode, {})
            # BF16 (none) is the baseline, so similarity is 1.0
            cos_sim = mode_data.get('embedding_cosine_similarity', 1.0 if mode == 'none' else float('nan'))
            similarities.append(cos_sim)
            colors.append(MODEL_COLORS.get(model_name, f'C{sorted_models.index(model_name)}'))
        
        hatch = quant_hatches.get(mode, '')
        # Plot each bar with its model color
        for j, (sim, color) in enumerate(zip(similarities, colors)):
            ax1.bar(x[j] + i * width, sim, width, 
                   color=color, edgecolor='black', linewidth=0.8, hatch=hatch)
    
    # Create legend for quantization levels (using hatches)
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='gray', edgecolor='black', hatch='', label='BF16'),
        Patch(facecolor='gray', edgecolor='black', hatch='//', label='8-bit'),
        Patch(facecolor='gray', edgecolor='black', hatch='xx', label='4-bit'),
    ]
    
    ax1.set_xlabel('Model')
    ax1.set_ylabel('Cosine Similarity')
    ax1.set_title('Embedding Cosine Similarity')
    ax1.set_xticks(x + width)
    ax1.set_xticklabels([get_model_display_name(m) for m in sorted_models], rotation=15, ha='right')
    ax1.set_ylim(0, 1.05)
    ax1.axhline(y=1.0, color='gray', linestyle='--', alpha=0.5)
    ax1.grid(True, alpha=0.3, axis='y')
    
    # Panel 2: Memory Usage
    ax2 = axes[1]
    for i, mode in enumerate(quant_modes):
        memories = []
        colors = []
        for model_name in sorted_models:
            model_quant = quant_data[model_name]
            benchmarks = model_quant.get('benchmarks', model_quant)
            memory_data = benchmarks.get('memory', {})
            mode_data = memory_data.get(mode, {})
            mem = mode_data.get('peak_memory_gb', float('nan'))
            memories.append(mem)
            colors.append(MODEL_COLORS.get(model_name, f'C{sorted_models.index(model_name)}'))
        
        hatch = quant_hatches.get(mode, '')
        # Plot each bar with its model color
        for j, (mem, color) in enumerate(zip(memories, colors)):
            ax2.bar(x[j] + i * width, mem, width,
                   color=color, edgecolor='black', linewidth=0.8, hatch=hatch)
    
    ax2.set_xlabel('Model')
    ax2.set_ylabel('Peak Memory (GB)')
    ax2.set_title('Memory Usage')
    ax2.set_xticks(x + width)
    ax2.set_xticklabels([get_model_display_name(m) for m in sorted_models], rotation=15, ha='right')
    ax2.legend(handles=legend_elements, loc='upper left', fontsize=9)
    ax2.grid(True, alpha=0.3, axis='y')
    
    plt.suptitle('Quantization Impact: Embedding Quality vs Memory', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    save_figure(fig, str(output_path / 'quantization_embedding_v2'))
    
    return fig


def _plot_memory_scaling(
    memory_data: Dict[str, Dict[str, List]],
    output_path: Path,
    speed_data: Optional[Dict[str, Dict[str, List]]] = None,
) -> Any:
    """
    Plot memory vs sequence length and memory vs batch size.
    
    Shows both original (dashed lines) and efficient (solid lines) implementations.
    OOM entries are filtered out (lines are cropped at OOM points).
    
    If speed_data is provided, entries that had OOM in speed benchmarks are also
    filtered from the memory plot for consistency.
    
    Creates a 2-panel figure:
    - Left: Memory vs Sequence Length
    - Right: Memory vs Batch Size
    """
    check_matplotlib()
    
    if not memory_data:
        return None
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Model colors from centralized palette
    model_colors = MODEL_COLORS
    
    # Sort models by size for consistent ordering using MODEL_ORDER
    sorted_models = [m for m in MODEL_ORDER if m in memory_data] + \
                    [m for m in memory_data if m not in MODEL_ORDER]
    
    def _split_scaling(data_list):
        if isinstance(data_list, dict):
            return data_list.get('efficient', []), data_list.get('original', [])
        return data_list, []
    
    def _filter_oom(data_list):
        """Filter out OOM entries from data list."""
        return [d for d in data_list if not d.get('oom_error', False)]
    
    def _get_speed_oom_seq_lengths(model_name: str, variant: str) -> set:
        """Get sequence lengths that had OOM in speed benchmarks."""
        if not speed_data or model_name not in speed_data:
            return set()
        data = speed_data[model_name]
        eff_seq, orig_seq = _split_scaling(data.get('seq_lengths', []))
        seq_list = eff_seq if variant == 'efficient' else orig_seq
        return {d.get('seq_length', 0) for d in seq_list if d.get('oom_error', False)}

    # Panel 1: Memory vs Sequence Length
    ax1 = axes[0]
    batch_ticks = None
    for model_name in sorted_models:
        data = memory_data[model_name]
        eff_seq, orig_seq = _split_scaling(data.get('seq_lengths', []))
        if not eff_seq and not orig_seq:
            continue

        color = model_colors.get(model_name, f'C{sorted_models.index(model_name)}')

        # Filter OOM entries and also exclude entries that had OOM in speed data
        eff_oom_seqs = _get_speed_oom_seq_lengths(model_name, 'efficient')
        eff_seq_valid = [d for d in _filter_oom(eff_seq) 
                         if d.get('seq_length', 0) not in eff_oom_seqs]
        if eff_seq_valid:
            seq_lengths = [d.get('seq_length', 0) for d in eff_seq_valid]
            peak_memory = [d.get('peak_memory_gb', 0) for d in eff_seq_valid]
            ax1.plot(seq_lengths, peak_memory, linewidth=2.5,
                     linestyle='-', color=color)
        
        orig_oom_seqs = _get_speed_oom_seq_lengths(model_name, 'original')
        orig_seq_valid = [d for d in _filter_oom(orig_seq) 
                          if d.get('seq_length', 0) not in orig_oom_seqs]
        if orig_seq_valid:
            seq_lengths = [d.get('seq_length', 0) for d in orig_seq_valid]
            peak_memory = [d.get('peak_memory_gb', 0) for d in orig_seq_valid]
            ax1.plot(seq_lengths, peak_memory, linewidth=2.5,
                     linestyle='--', color=color, alpha=0.8)

    ax1.set_xlabel('Sequence Length')
    ax1.set_ylabel('Peak Memory (GB)')
    ax1.set_title('Memory vs Sequence Length')
    ax1.grid(True, alpha=0.3)

    # Panel 2: Memory vs Batch Size
    ax2 = axes[1]
    for model_name in sorted_models:
        data = memory_data[model_name]
        eff_batch, orig_batch = _split_scaling(data.get('batch_sizes', []))
        if not eff_batch and not orig_batch:
            continue

        color = model_colors.get(model_name, f'C{sorted_models.index(model_name)}')

        # Filter OOM entries and plot efficient variant
        eff_batch_valid = _filter_oom(eff_batch)
        if eff_batch_valid:
            batch_sizes = [d.get('batch_size', 0) for d in eff_batch_valid]
            peak_memory = [d.get('peak_memory_gb', 0) for d in eff_batch_valid]
            ax2.plot(batch_sizes, peak_memory, linewidth=2.5,
                     linestyle='-', color=color)
            batch_ticks = batch_sizes
        
        # Filter OOM entries and plot original variant
        orig_batch_valid = _filter_oom(orig_batch)
        if orig_batch_valid:
            batch_sizes = [d.get('batch_size', 0) for d in orig_batch_valid]
            peak_memory = [d.get('peak_memory_gb', 0) for d in orig_batch_valid]
            ax2.plot(batch_sizes, peak_memory, linewidth=2.5,
                     linestyle='--', color=color, alpha=0.8)
            if not batch_ticks:
                batch_ticks = batch_sizes

    ax2.set_xlabel('Batch Size')
    ax2.set_ylabel('Peak Memory (GB)')
    ax2.set_title('Memory vs Batch Size')
    ax2.set_xscale('log', base=2)
    if batch_ticks:
        ax2.set_xticks(batch_ticks)
        ax2.set_xticklabels([str(b) for b in batch_ticks])
    ax2.grid(True, alpha=0.3)
    
    # Create combined legend: models by color, variants by line style
    # Model handles (colored lines)
    model_handles = [Line2D([0], [0], color=model_colors.get(m, 'gray'), linewidth=2.5, 
                            label=get_model_display_name(m)) 
                     for m in sorted_models if m in model_colors]
    # Variant handles (solid vs dashed in gray)
    variant_handles = [
        Line2D([0], [0], color='gray', linestyle='-', linewidth=2.5, label='Efficient'),
        Line2D([0], [0], color='gray', linestyle='--', linewidth=2.5, label='Original'),
    ]
    
    # Add legend to first panel
    ax1.legend(handles=model_handles + variant_handles, loc='upper right', fontsize=8)
    
    plt.tight_layout()
    
    save_figure(fig, str(output_path / 'memory_scaling'))
    
    return fig


def _plot_speed_scaling(
    speed_data: Dict[str, Dict[str, List]],
    output_path: Path,
) -> Any:
    """
    Plot throughput vs sequence length and original vs efficient speedup.
    
    Shows both original and efficient implementations.
    OOM entries are filtered out (lines are cropped at OOM points).
    
    Creates a 2-panel figure:
    - Left: Throughput vs Sequence Length
    - Right: Throughput vs Batch Size
    """
    check_matplotlib()
    
    if not speed_data:
        return None
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Model colors from centralized palette
    model_colors = MODEL_COLORS
    
    # Sort models by size for consistent ordering using MODEL_ORDER
    sorted_models = [m for m in MODEL_ORDER if m in speed_data] + \
                    [m for m in speed_data if m not in MODEL_ORDER]
    
    def _split_scaling(data_list):
        if isinstance(data_list, dict):
            return data_list.get('efficient', []), data_list.get('original', [])
        return data_list, []
    
    def _filter_oom(data_list):
        """Filter out OOM entries from data list."""
        return [d for d in data_list if not d.get('oom_error', False)]

    # Panel 1: Throughput vs Sequence Length
    ax1 = axes[0]
    for model_name in sorted_models:
        data = speed_data[model_name]
        eff_seq, orig_seq = _split_scaling(data.get('seq_lengths', []))
        if not eff_seq and not orig_seq:
            continue

        color = model_colors.get(model_name, f'C{sorted_models.index(model_name)}')

        # Filter OOM entries and plot efficient variant
        eff_seq_valid = _filter_oom(eff_seq)
        if eff_seq_valid:
            seq_lengths = [d.get('seq_length', 0) for d in eff_seq_valid]
            throughput = [d.get('throughput_seq_per_sec', 0) for d in eff_seq_valid]
            ax1.plot(seq_lengths, throughput, linewidth=2.5,
                     linestyle='-', color=color)
        
        # Filter OOM entries and plot original variant
        orig_seq_valid = _filter_oom(orig_seq)
        if orig_seq_valid:
            seq_lengths = [d.get('seq_length', 0) for d in orig_seq_valid]
            throughput = [d.get('throughput_seq_per_sec', 0) for d in orig_seq_valid]
            ax1.plot(seq_lengths, throughput, linewidth=2.5,
                     linestyle='--', color=color, alpha=0.8)

    ax1.set_xlabel('Sequence Length')
    ax1.set_ylabel('Throughput (seq/s)')
    ax1.set_title('Throughput vs Sequence Length')
    ax1.grid(True, alpha=0.3)

    # Panel 2: Throughput vs Batch Size
    ax2 = axes[1]
    batch_ticks = []
    for model_name in sorted_models:
        data = speed_data[model_name]
        eff_batch, orig_batch = _split_scaling(data.get('batch_sizes', []))
        if not eff_batch and not orig_batch:
            continue

        color = model_colors.get(model_name, f'C{sorted_models.index(model_name)}')

        # Filter OOM entries and plot efficient variant
        eff_batch_valid = _filter_oom(eff_batch)
        if eff_batch_valid:
            batch_sizes = [d.get('batch_size', 0) for d in eff_batch_valid]
            throughput = [d.get('throughput_seq_per_sec', 0) for d in eff_batch_valid]
            ax2.plot(batch_sizes, throughput, linewidth=2.5,
                     linestyle='-', color=color)
            batch_ticks = batch_sizes
        
        # Filter OOM entries and plot original variant
        orig_batch_valid = _filter_oom(orig_batch)
        if orig_batch_valid:
            batch_sizes = [d.get('batch_size', 0) for d in orig_batch_valid]
            throughput = [d.get('throughput_seq_per_sec', 0) for d in orig_batch_valid]
            ax2.plot(batch_sizes, throughput, linewidth=2.5,
                     linestyle='--', color=color, alpha=0.8)
            if not batch_ticks:
                batch_ticks = batch_sizes

    ax2.set_xlabel('Batch Size')
    ax2.set_ylabel('Throughput (seq/s)')
    ax2.set_title('Throughput vs Batch Size')
    ax2.set_xscale('log', base=2)
    if batch_ticks:
        ax2.set_xticks(batch_ticks)
        ax2.set_xticklabels([str(b) for b in batch_ticks])
    ax2.grid(True, alpha=0.3)
    
    # Create combined legend: models by color, variants by line style
    # Model handles (colored lines)
    model_handles = [Line2D([0], [0], color=model_colors.get(m, 'gray'), linewidth=2.5, 
                            label=get_model_display_name(m)) 
                     for m in sorted_models if m in model_colors]
    # Variant handles (solid vs dashed in gray)
    variant_handles = [
        Line2D([0], [0], color='gray', linestyle='-', linewidth=2.5, label='Efficient'),
        Line2D([0], [0], color='gray', linestyle='--', linewidth=2.5, label='Original'),
    ]
    
    # Add legend to first panel
    ax1.legend(handles=model_handles + variant_handles, loc='upper right', fontsize=8)
    
    plt.tight_layout()
    
    save_figure(fig, str(output_path / 'speed_scaling'))
    
    return fig


def _plot_latency_scaling(
    speed_data: Dict[str, Dict[str, List]],
    output_path: Path,
) -> Any:
    """
    Plot latency vs sequence length and batch size.
    
    Shows both original and efficient implementations.
    OOM entries are filtered out (lines are cropped at OOM points).
    
    Creates a 2-panel figure:
    - Left: Latency vs Sequence Length
    - Right: Latency vs Batch Size
    """
    check_matplotlib()
    
    if not speed_data:
        return None
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Model colors from centralized palette
    model_colors = MODEL_COLORS
    
    # Sort models by size for consistent ordering using MODEL_ORDER
    sorted_models = [m for m in MODEL_ORDER if m in speed_data] + \
                    [m for m in speed_data if m not in MODEL_ORDER]
    
    def _split_scaling(data_list):
        if isinstance(data_list, dict):
            return data_list.get('efficient', []), data_list.get('original', [])
        return data_list, []
    
    def _filter_oom(data_list):
        """Filter out OOM entries from data list."""
        return [d for d in data_list if not d.get('oom_error', False)]

    # Panel 1: Latency vs Sequence Length
    ax1 = axes[0]
    for model_name in sorted_models:
        data = speed_data[model_name]
        eff_seq, orig_seq = _split_scaling(data.get('seq_lengths', []))
        if not eff_seq and not orig_seq:
            continue

        color = model_colors.get(model_name, f'C{sorted_models.index(model_name)}')

        # Filter OOM entries and plot efficient variant
        eff_seq_valid = _filter_oom(eff_seq)
        if eff_seq_valid:
            seq_lengths = [d.get('seq_length', 0) for d in eff_seq_valid]
            latency = [d.get('latency_ms_per_seq', 0) for d in eff_seq_valid]
            ax1.plot(seq_lengths, latency, linewidth=2.5,
                     linestyle='-', color=color)
        
        # Filter OOM entries and plot original variant
        orig_seq_valid = _filter_oom(orig_seq)
        if orig_seq_valid:
            seq_lengths = [d.get('seq_length', 0) for d in orig_seq_valid]
            latency = [d.get('latency_ms_per_seq', 0) for d in orig_seq_valid]
            ax1.plot(seq_lengths, latency, linewidth=2.5,
                     linestyle='--', color=color, alpha=0.8)

    ax1.set_xlabel('Sequence Length')
    ax1.set_ylabel('Latency (ms/seq)')
    ax1.set_title('Latency vs Sequence Length')
    ax1.grid(True, alpha=0.3)

    # Panel 2: Latency vs Batch Size
    ax2 = axes[1]
    batch_ticks = []
    for model_name in sorted_models:
        data = speed_data[model_name]
        eff_batch, orig_batch = _split_scaling(data.get('batch_sizes', []))
        if not eff_batch and not orig_batch:
            continue

        color = model_colors.get(model_name, f'C{sorted_models.index(model_name)}')

        # Filter OOM entries and plot efficient variant
        eff_batch_valid = _filter_oom(eff_batch)
        if eff_batch_valid:
            batch_sizes = [d.get('batch_size', 0) for d in eff_batch_valid]
            latency = [d.get('latency_ms_per_seq', 0) for d in eff_batch_valid]
            ax2.plot(batch_sizes, latency, linewidth=2.5,
                     linestyle='-', color=color)
            batch_ticks = batch_sizes
        
        # Filter OOM entries and plot original variant
        orig_batch_valid = _filter_oom(orig_batch)
        if orig_batch_valid:
            batch_sizes = [d.get('batch_size', 0) for d in orig_batch_valid]
            latency = [d.get('latency_ms_per_seq', 0) for d in orig_batch_valid]
            ax2.plot(batch_sizes, latency, linewidth=2.5,
                     linestyle='--', color=color, alpha=0.8)
            if not batch_ticks:
                batch_ticks = batch_sizes

    ax2.set_xlabel('Batch Size')
    ax2.set_ylabel('Latency (ms/seq)')
    ax2.set_title('Latency vs Batch Size')
    ax2.set_xscale('log', base=2)
    if batch_ticks:
        ax2.set_xticks(batch_ticks)
        ax2.set_xticklabels([str(b) for b in batch_ticks])
    ax2.grid(True, alpha=0.3)
    
    # Create combined legend: models by color, variants by line style
    # Model handles (colored lines)
    model_handles = [Line2D([0], [0], color=model_colors.get(m, 'gray'), linewidth=2.5, 
                            label=get_model_display_name(m)) 
                     for m in sorted_models if m in model_colors]
    # Variant handles (solid vs dashed in gray)
    variant_handles = [
        Line2D([0], [0], color='gray', linestyle='-', linewidth=2.5, label='Efficient'),
        Line2D([0], [0], color='gray', linestyle='--', linewidth=2.5, label='Original'),
    ]
    
    # Add legend to first panel
    ax1.legend(handles=model_handles + variant_handles, loc='upper left', fontsize=8)
    
    plt.tight_layout()
    
    save_figure(fig, str(output_path / 'latency_scaling'))
    
    return fig


def generate_benchmark_specific_figures(
    benchmark_name: str,
    results: Dict[str, Any],
    output_dir: Union[str, Path],
    formats: List[str] = ['png', 'pdf'],
) -> List[str]:
    """
    Generate figures specific to a benchmark type.
    
    This function is the main dispatcher that calls the appropriate
    figure generation function based on the benchmark name.
    
    Args:
        benchmark_name: Name of the benchmark (e.g., 'memory_ablation', 'perplexity').
        results: Benchmark results dictionary.
        output_dir: Directory to save figures.
        formats: Output formats (default: png and pdf).
        
    Returns:
        List of saved figure paths.
    """
    print(f"\nGenerating figures for benchmark: {benchmark_name}")
    
    # Dispatch to appropriate figure generation function
    generators = {
        'memory_ablation': generate_memory_ablation_figures,
        'perplexity': generate_perplexity_figures,
        'training_time': generate_training_time_figures,
        'training_memory': generate_training_memory_figures,
        'lora_ablation': generate_lora_ablation_figures,
        'lora_sweep': generate_lora_ablation_figures,  # Alias for lora_ablation
        'quantization_metrics': generate_quantization_metrics_figures,
        'quantization': generate_quantization_metrics_figures,  # Alias for quantization_metrics
        'downstream_baseline': generate_downstream_baseline_figures,
        'efficiency_comparison': generate_downstream_baseline_figures,  # Alias for downstream_baseline
        'downstream_lora': generate_downstream_lora_figures,
        'downstream': generate_downstream_lora_figures,  # Alias for downstream with LoRA
        # Note: inference_scaling uses generate_inference_scaling_figures which takes results_dir, not results dict
    }
    
    generator = generators.get(benchmark_name)
    if generator:
        return generator(results, output_dir, formats)
    else:
        print(f"  No specific figure generator for benchmark: {benchmark_name}")
        return []


# =============================================================================
# Paper-Style Figures: ROC Curves, PR Curves, Runtime vs Sequence Length
# =============================================================================

def plot_roc_curves(
    fpr_tpr_data: Dict[str, Dict[str, List[float]]],
    save_path: Optional[str] = None,
    title: str = "ROC Curves",
    figsize: Tuple[float, float] = (8, 6),
) -> Any:
    """
    Plot ROC curves for multiple methods/models.
    
    Creates publication-quality ROC curves with AUROC values in the legend,
    matching the style from the ESME paper (Figure 5A).
    
    Args:
        fpr_tpr_data: Dictionary mapping method names to {'fpr': [...], 'tpr': [...], 'auroc': float}.
        save_path: Path to save figure (without extension).
        title: Plot title.
        figsize: Figure size.
        
    Returns:
        Matplotlib figure.
        
    Example:
        >>> data = {
        ...     'Baseline': {'fpr': [0, 0.1, 1], 'tpr': [0, 0.8, 1], 'auroc': 0.85},
        ...     'Head-Only': {'fpr': [0, 0.1, 1], 'tpr': [0, 0.85, 1], 'auroc': 0.88},
        ...     'LoRA': {'fpr': [0, 0.1, 1], 'tpr': [0, 0.9, 1], 'auroc': 0.92},
        ... }
        >>> plot_roc_curves(data, 'results/roc_curves')
    """
    check_matplotlib()
    setup_publication_style()
    
    fig, ax = plt.subplots(figsize=figsize)
    
    # Color scheme for different methods
    method_colors = {
        'baseline': COLORS['original'],
        'head-only': COLORS['accent'],
        'head_only': COLORS['accent'],
        'lora': COLORS['efficient'],
        'efficient': COLORS['efficient'],
    }
    
    # Line styles
    method_styles = {
        'baseline': '--',
        'head-only': '-.',
        'head_only': '-.',
        'lora': '-',
        'efficient': '-',
    }
    
    for method_name, data in fpr_tpr_data.items():
        fpr = data.get('fpr', [])
        tpr = data.get('tpr', [])
        auroc = data.get('auroc', 0)
        
        if not fpr or not tpr:
            continue
        
        # Get color and style
        method_key = method_name.lower().replace(' ', '_').replace('-', '_')
        color = method_colors.get(method_key, COLORS['neutral'])
        style = method_styles.get(method_key, '-')
        
        label = f"{method_name} (AUROC = {auroc:.3f})"
        ax.plot(fpr, tpr, color=color, linestyle=style, linewidth=2, label=label)
    
    # Diagonal reference line
    ax.plot([0, 1], [0, 1], 'k--', linewidth=1, alpha=0.5, label='Random')
    
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title(title)
    ax.legend(loc='lower right', frameon=True, framealpha=0.9)
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.02])
    ax.set_aspect('equal')
    
    plt.tight_layout()
    
    if save_path:
        save_figure(fig, save_path)
    
    return fig


def plot_pr_curves(
    precision_recall_data: Dict[str, Dict[str, List[float]]],
    save_path: Optional[str] = None,
    title: str = "Precision-Recall Curves",
    figsize: Tuple[float, float] = (8, 6),
) -> Any:
    """
    Plot Precision-Recall curves for multiple methods/models.
    
    Creates publication-quality PR curves with AUPRC values in the legend,
    matching the style from the ESME paper (Figure 5C).
    
    Args:
        precision_recall_data: Dictionary mapping method names to 
            {'precision': [...], 'recall': [...], 'auprc': float}.
        save_path: Path to save figure (without extension).
        title: Plot title.
        figsize: Figure size.
        
    Returns:
        Matplotlib figure.
        
    Example:
        >>> data = {
        ...     'Baseline': {'precision': [1, 0.8, 0.5], 'recall': [0, 0.5, 1], 'auprc': 0.75},
        ...     'LoRA': {'precision': [1, 0.9, 0.6], 'recall': [0, 0.5, 1], 'auprc': 0.82},
        ... }
        >>> plot_pr_curves(data, 'results/pr_curves')
    """
    check_matplotlib()
    setup_publication_style()
    
    fig, ax = plt.subplots(figsize=figsize)
    
    method_colors = {
        'baseline': COLORS['original'],
        'head-only': COLORS['accent'],
        'head_only': COLORS['accent'],
        'lora': COLORS['efficient'],
        'efficient': COLORS['efficient'],
    }
    
    method_styles = {
        'baseline': '--',
        'head-only': '-.',
        'head_only': '-.',
        'lora': '-',
        'efficient': '-',
    }
    
    for method_name, data in precision_recall_data.items():
        precision = data.get('precision', [])
        recall = data.get('recall', [])
        auprc = data.get('auprc', 0)
        
        if not precision or not recall:
            continue
        
        method_key = method_name.lower().replace(' ', '_').replace('-', '_')
        color = method_colors.get(method_key, COLORS['neutral'])
        style = method_styles.get(method_key, '-')
        
        label = f"{method_name} (AUPRC = {auprc:.3f})"
        ax.plot(recall, precision, color=color, linestyle=style, linewidth=2, label=label)
    
    ax.set_xlabel('Recall')
    ax.set_ylabel('Precision')
    ax.set_title(title)
    ax.legend(loc='lower left', frameon=True, framealpha=0.9)
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.02])
    
    plt.tight_layout()
    
    if save_path:
        save_figure(fig, save_path)
    
    return fig


def plot_runtime_vs_sequence_length(
    runtime_data: Dict[str, Dict[str, List]],
    save_path: Optional[str] = None,
    title: str = "Inference Runtime vs Sequence Length",
    figsize: Tuple[float, float] = (10, 6),
    log_scale: bool = True,
    show_oom: bool = True,
) -> Any:
    """
    Plot inference runtime vs sequence length for multiple implementations.
    
    Creates publication-quality line plots showing runtime scaling behavior,
    matching the style from the ESME paper (Figure 1A).
    
    Args:
        runtime_data: Dictionary mapping model/method names to 
            {'seq_lengths': [...], 'runtimes': [...], 'oom_at': optional_int}.
            runtimes are in seconds.
        save_path: Path to save figure (without extension).
        title: Plot title.
        figsize: Figure size.
        log_scale: Use log scale for y-axis.
        show_oom: Show OOM markers.
        
    Returns:
        Matplotlib figure.
        
    Example:
        >>> data = {
        ...     'Original': {
        ...         'seq_lengths': [128, 256, 512, 1024],
        ...         'runtimes': [0.1, 0.25, 0.8, 3.2],
        ...         'oom_at': 2048
        ...     },
        ...     'Efficient': {
        ...         'seq_lengths': [128, 256, 512, 1024, 2048, 4096],
        ...         'runtimes': [0.08, 0.15, 0.35, 0.7, 1.4, 2.8]
        ...     }
        ... }
        >>> plot_runtime_vs_sequence_length(data, 'results/runtime_scaling')
    """
    check_matplotlib()
    setup_publication_style()
    
    fig, ax = plt.subplots(figsize=figsize)
    
    # Define consistent colors and styles
    impl_colors = {
        'original': COLORS['original'],
        'baseline': COLORS['original'],
        'efficient': COLORS['efficient'],
        'flashattn': COLORS['efficient'],
    }
    
    impl_styles = {
        'original': '--',
        'baseline': '--',
        'efficient': '-',
        'flashattn': '-',
    }
    
    markers = {
        'original': 's',
        'baseline': 's',
        'efficient': 'o',
        'flashattn': 'o',
    }
    
    for impl_name, data in runtime_data.items():
        seq_lengths = data.get('seq_lengths', [])
        runtimes = data.get('runtimes', [])
        oom_at = data.get('oom_at', None)
        
        if not seq_lengths or not runtimes:
            continue
        
        impl_key = impl_name.lower().replace(' ', '_').replace('-', '_')
        color = impl_colors.get(impl_key, COLORS['neutral'])
        style = impl_styles.get(impl_key, '-')
        marker = markers.get(impl_key, 'o')
        
        ax.plot(
            seq_lengths, runtimes,
            color=color, linestyle=style, marker=marker,
            linewidth=2, markersize=8, label=impl_name
        )
        
        # Add OOM marker if specified
        if show_oom and oom_at is not None:
            # Find y-value to place OOM marker (extrapolate or use last point)
            if len(seq_lengths) > 0:
                last_runtime = runtimes[-1]
                ax.scatter(
                    [oom_at], [last_runtime * 1.5],
                    marker='x', s=150, c=color, linewidths=3,
                    label=f'{impl_name} OOM' if impl_name == list(runtime_data.keys())[0] else None
                )
                ax.annotate(
                    'OOM', (oom_at, last_runtime * 1.5),
                    textcoords='offset points', xytext=(5, 5),
                    fontsize=9, color=color
                )
    
    ax.set_xlabel('Sequence Length (tokens)')
    ax.set_ylabel('Runtime (seconds)')
    ax.set_title(title)
    
    if log_scale:
        ax.set_yscale('log')
        ax.set_xscale('log')
    
    ax.legend(loc='upper left', frameon=True, framealpha=0.9)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        save_figure(fig, save_path)
    
    return fig


def plot_memory_vs_sequence_length(
    memory_data: Dict[str, Dict[str, List]],
    save_path: Optional[str] = None,
    title: str = "GPU Memory vs Sequence Length",
    figsize: Tuple[float, float] = (10, 6),
    log_scale: bool = True,
) -> Any:
    """
    Plot GPU memory usage vs sequence length for multiple implementations.
    
    Creates publication-quality line plots showing memory scaling behavior,
    matching the style from the ESME paper (Figure 1B).
    
    Args:
        memory_data: Dictionary mapping model/method names to 
            {'seq_lengths': [...], 'memory_gb': [...], 'oom_at': optional_int}.
        save_path: Path to save figure (without extension).
        title: Plot title.
        figsize: Figure size.
        log_scale: Use log scale for y-axis.
        
    Returns:
        Matplotlib figure.
    """
    check_matplotlib()
    setup_publication_style()
    
    fig, ax = plt.subplots(figsize=figsize)
    
    impl_colors = {
        'original': COLORS['original'],
        'baseline': COLORS['original'],
        'efficient': COLORS['efficient'],
        'flashattn': COLORS['efficient'],
    }
    
    impl_styles = {
        'original': '--',
        'baseline': '--',
        'efficient': '-',
        'flashattn': '-',
    }
    
    markers = {
        'original': 's',
        'baseline': 's',
        'efficient': 'o',
        'flashattn': 'o',
    }
    
    for impl_name, data in memory_data.items():
        seq_lengths = data.get('seq_lengths', [])
        memory_gb = data.get('memory_gb', [])
        oom_at = data.get('oom_at', None)
        
        if not seq_lengths or not memory_gb:
            continue
        
        impl_key = impl_name.lower().replace(' ', '_').replace('-', '_')
        color = impl_colors.get(impl_key, COLORS['neutral'])
        style = impl_styles.get(impl_key, '-')
        marker = markers.get(impl_key, 'o')
        
        ax.plot(
            seq_lengths, memory_gb,
            color=color, linestyle=style, marker=marker,
            linewidth=2, markersize=8, label=impl_name
        )
        
        if oom_at is not None and len(memory_gb) > 0:
            last_memory = memory_gb[-1]
            ax.axvline(x=oom_at, color=color, linestyle=':', alpha=0.5)
            ax.annotate(
                f'{impl_name}\nOOM', (oom_at, last_memory),
                textcoords='offset points', xytext=(5, 5),
                fontsize=8, color=color
            )
    
    ax.set_xlabel('Sequence Length (tokens)')
    ax.set_ylabel('Peak GPU Memory (GB)')
    ax.set_title(title)
    
    if log_scale:
        ax.set_xscale('log')
    
    ax.legend(loc='upper left', frameon=True, framealpha=0.9)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        save_figure(fig, save_path)
    
    return fig


def plot_classification_curves(
    y_true: List[int],
    y_scores: Dict[str, List[float]],
    save_path: Optional[str] = None,
    figsize: Tuple[float, float] = (14, 5),
) -> Tuple[Any, Dict[str, Any]]:
    """
    Generate both ROC and PR curves from predictions.
    
    Convenience function that computes ROC/PR curves from ground truth
    and prediction scores, then generates publication-quality figures.
    
    Args:
        y_true: Ground truth binary labels.
        y_scores: Dictionary mapping method names to prediction scores.
        save_path: Base path to save figures (will create _roc and _pr suffixes).
        figsize: Figure size for combined plot.
        
    Returns:
        Tuple of (figure, metrics_dict) where metrics_dict contains
        AUROC and AUPRC for each method.
        
    Example:
        >>> y_true = [0, 1, 1, 0, 1, 0, 1]
        >>> y_scores = {
        ...     'Baseline': [0.2, 0.8, 0.6, 0.3, 0.9, 0.4, 0.7],
        ...     'LoRA': [0.1, 0.9, 0.7, 0.2, 0.95, 0.3, 0.8],
        ... }
        >>> fig, metrics = plot_classification_curves(y_true, y_scores, 'results/curves')
    """
    check_matplotlib()
    setup_publication_style()
    
    try:
        from sklearn.metrics import roc_curve, precision_recall_curve, auc
    except ImportError:
        raise ImportError(
            "scikit-learn is required for computing ROC/PR curves. "
            "Install with: pip install scikit-learn"
        )
    
    # Compute curves for each method
    roc_data = {}
    pr_data = {}
    metrics = {}
    
    for method_name, scores in y_scores.items():
        # ROC curve
        fpr, tpr, _ = roc_curve(y_true, scores)
        roc_auc = auc(fpr, tpr)
        roc_data[method_name] = {
            'fpr': fpr.tolist(),
            'tpr': tpr.tolist(),
            'auroc': roc_auc,
        }
        
        # PR curve
        precision, recall, _ = precision_recall_curve(y_true, scores)
        pr_auc = auc(recall, precision)
        pr_data[method_name] = {
            'precision': precision.tolist(),
            'recall': recall.tolist(),
            'auprc': pr_auc,
        }
        
        metrics[method_name] = {
            'auroc': roc_auc,
            'auprc': pr_auc,
        }
    
    # Create combined figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
    
    method_colors = {
        'baseline': COLORS['original'],
        'head-only': COLORS['accent'],
        'head_only': COLORS['accent'],
        'lora': COLORS['efficient'],
        'efficient': COLORS['efficient'],
    }
    
    method_styles = {
        'baseline': '--',
        'head-only': '-.',
        'head_only': '-.',
        'lora': '-',
        'efficient': '-',
    }
    
    # ROC curves
    for method_name, data in roc_data.items():
        method_key = method_name.lower().replace(' ', '_').replace('-', '_')
        color = method_colors.get(method_key, COLORS['neutral'])
        style = method_styles.get(method_key, '-')
        
        label = f"{method_name} (AUROC = {data['auroc']:.3f})"
        ax1.plot(data['fpr'], data['tpr'], color=color, linestyle=style, linewidth=2, label=label)
    
    ax1.plot([0, 1], [0, 1], 'k--', linewidth=1, alpha=0.5, label='Random')
    ax1.set_xlabel('False Positive Rate')
    ax1.set_ylabel('True Positive Rate')
    ax1.set_title('ROC Curves')
    ax1.legend(loc='lower right', frameon=True, framealpha=0.9)
    ax1.set_xlim([-0.02, 1.02])
    ax1.set_ylim([-0.02, 1.02])
    ax1.set_aspect('equal')
    
    # PR curves
    for method_name, data in pr_data.items():
        method_key = method_name.lower().replace(' ', '_').replace('-', '_')
        color = method_colors.get(method_key, COLORS['neutral'])
        style = method_styles.get(method_key, '-')
        
        label = f"{method_name} (AUPRC = {data['auprc']:.3f})"
        ax2.plot(data['recall'], data['precision'], color=color, linestyle=style, linewidth=2, label=label)
    
    ax2.set_xlabel('Recall')
    ax2.set_ylabel('Precision')
    ax2.set_title('Precision-Recall Curves')
    ax2.legend(loc='lower left', frameon=True, framealpha=0.9)
    ax2.set_xlim([-0.02, 1.02])
    ax2.set_ylim([-0.02, 1.02])
    
    plt.tight_layout()
    
    if save_path:
        save_figure(fig, save_path)
    
    return fig, metrics


# =============================================================================
# Finetuning Comparison Figures
# =============================================================================

def plot_finetuning_performance_comparison(
    results: Dict[str, Any],
    save_path: Optional[str] = None,
    figsize: Optional[Tuple[float, float]] = None,
) -> Any:
    """
    Create 2x2 grid comparing classification metrics between baseline and efficient.
    
    Panels:
    - Top-left: Accuracy comparison
    - Top-right: F1 Score comparison
    - Bottom-left: AUROC comparison
    - Bottom-right: AUPRC comparison
    
    Args:
        results: Finetuning comparison results dict with 'summaries' key.
        save_path: Path to save figure (without extension).
        figsize: Figure size tuple. If None, uses (14, 10).
        
    Returns:
        Matplotlib figure object.
    """
    check_matplotlib()
    setup_publication_style()
    
    # Extract summaries from various possible locations
    summaries = None
    if 'summaries' in results:
        summaries = results['summaries']
    elif 'efficiency_comparison' in results and 'summaries' in results['efficiency_comparison']:
        summaries = results['efficiency_comparison']['summaries']
    
    if not summaries:
        print("      No finetuning comparison summaries available")
        return None
    
    if figsize is None:
        figsize = (14, 10)
    
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    
    # Extract data
    labels = []
    baseline_accuracy = []
    efficient_accuracy = []
    baseline_f1 = []
    efficient_f1 = []
    baseline_auroc = []
    efficient_auroc = []
    baseline_auprc = []
    efficient_auprc = []
    
    for s in summaries:
        model = s.get('model_alias', '')
        task = s.get('task', '')
        display_model = get_model_display_name(model) if model else model
        label = f"{display_model}\n{task}"
        labels.append(label)
        
        baseline_accuracy.append(s.get('baseline_accuracy', 0) or 0)
        efficient_accuracy.append(s.get('efficient_accuracy', 0) or 0)
        baseline_f1.append(s.get('baseline_f1', 0) or 0)
        efficient_f1.append(s.get('efficient_f1', 0) or 0)
        baseline_auroc.append(s.get('baseline_auroc', 0) or 0)
        efficient_auroc.append(s.get('efficient_auroc', 0) or 0)
        # AUPRC may not be in summaries, estimate from detailed results
        baseline_auprc.append(s.get('baseline_auprc', s.get('baseline_auroc', 0)) or 0)
        efficient_auprc.append(s.get('efficient_auprc', s.get('efficient_auroc', 0)) or 0)
    
    num_items = len(labels)
    x = np.arange(num_items)
    width = 0.35
    fontsize_labels = 8 if num_items > 4 else 9
    fontsize_annotations = 8 if num_items > 4 else 9
    
    # Define metrics and their data
    metrics_data = [
        ('Accuracy', baseline_accuracy, efficient_accuracy, axes[0, 0]),
        ('F1 Score', baseline_f1, efficient_f1, axes[0, 1]),
        ('AUROC', baseline_auroc, efficient_auroc, axes[1, 0]),
        ('AUPRC', baseline_auprc, efficient_auprc, axes[1, 1]),
    ]
    
    for metric_name, baseline_vals, efficient_vals, ax in metrics_data:
        # Create grouped bars
        bars1 = ax.bar(x - width/2, baseline_vals, width, 
                       label='Baseline (HF)', color=COLORS['original'],
                       edgecolor=BAR_STYLE['edgecolor'], linewidth=BAR_STYLE['linewidth'],
                       alpha=BAR_STYLE['alpha'])
        bars2 = ax.bar(x + width/2, efficient_vals, width,
                       label='Efficient', color=COLORS['efficient'],
                       edgecolor=BAR_STYLE['edgecolor'], linewidth=BAR_STYLE['linewidth'],
                       alpha=BAR_STYLE['alpha'])
        
        ax.set_ylabel(metric_name)
        ax.set_title(f'{metric_name} Comparison', fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=fontsize_labels)
        ax.legend(loc='upper right', framealpha=0.9, fontsize=8)
        ax.set_ylim(0, 1.15)
        
        # Add difference annotations
        for i, (bv, ev) in enumerate(zip(baseline_vals, efficient_vals)):
            if bv > 0 or ev > 0:
                diff = ev - bv
                sign = '+' if diff >= 0 else ''
                color = COLORS['accent'] if diff >= 0 else COLORS['original']
                max_val = max(bv, ev)
                # Annotation removed: ax.annotate(f'{sign}{diff:.3f}', xy=(i, max_val + 0.02),
                           # ha='center', fontsize=fontsize_annotations, fontweight='bold',
                           # color=color)
    
    fig.suptitle('Finetuning Performance: Baseline vs Efficient', 
                 fontsize=14, fontweight='bold', y=1.02)
    
    plt.tight_layout()
    
    if save_path:
        save_figure(fig, save_path)
    
    return fig


def plot_finetuning_efficiency_summary(
    results: Dict[str, Any],
    save_path: Optional[str] = None,
    figsize: Optional[Tuple[float, float]] = None,
) -> Any:
    """
    Create 1x2 panel showing Training Speedup and Memory Reduction.
    
    Args:
        results: Finetuning comparison results dict with 'summaries' key.
        save_path: Path to save figure (without extension).
        figsize: Figure size tuple. If None, uses (12, 5).
        
    Returns:
        Matplotlib figure object.
    """
    check_matplotlib()
    setup_publication_style()
    
    # Extract summaries
    summaries = None
    if 'summaries' in results:
        summaries = results['summaries']
    elif 'efficiency_comparison' in results and 'summaries' in results['efficiency_comparison']:
        summaries = results['efficiency_comparison']['summaries']
    
    if not summaries:
        print("      No finetuning comparison summaries available")
        return None
    
    if figsize is None:
        figsize = (12, 5)
    
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    
    # Extract data
    labels = []
    speedups = []
    mem_reductions = []
    
    for s in summaries:
        model = s.get('model_alias', '')
        task = s.get('task', '')
        display_model = get_model_display_name(model) if model else model
        label = f"{display_model}\n{task}"
        labels.append(label)
        speedups.append(s.get('training_speedup', 1) or 1)
        mem_reductions.append(s.get('memory_reduction', 1) or 1)
    
    num_items = len(labels)
    x = np.arange(num_items)
    fontsize_labels = 8 if num_items > 4 else 9
    fontsize_annotations = 9 if num_items > 4 else 10
    
    # Panel 1: Training Speedup
    ax = axes[0]
    colors = [COLORS.get(s.get('model_alias', ''), COLORS['accent']) for s in summaries]
    bars = ax.bar(x, speedups, color=COLORS['accent'],
                  edgecolor=BAR_STYLE['edgecolor'], linewidth=BAR_STYLE['linewidth'],
                  alpha=BAR_STYLE['alpha'])
    ax.axhline(y=1, color='gray', linestyle=LINE_STYLES['baseline_ref'], alpha=0.5,
               label='No improvement (1x)')
    ax.set_ylabel('Training Speedup (x)')
    ax.set_title('Training Speedup', fontweight='bold', fontsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=fontsize_labels)
    
    # Add value labels
    for i, (bar, v) in enumerate(zip(bars, speedups)):
        # Annotation removed: ax.annotate(f'{v:.1f}x', xy=(i, v), xytext=(0, 5), textcoords='offset points',
        #            ha='center', fontsize=fontsize_annotations, fontweight='bold',
        #            color=COLORS['accent'])
        pass
    
    max_speedup = max(speedups) if speedups else 2
    ax.set_ylim(0, max_speedup * 1.25)
    
    # Panel 2: Memory Reduction
    ax = axes[1]
    bars = ax.bar(x, mem_reductions, color=COLORS['neutral'],
                  edgecolor=BAR_STYLE['edgecolor'], linewidth=BAR_STYLE['linewidth'],
                  alpha=BAR_STYLE['alpha'])
    ax.axhline(y=1, color='gray', linestyle=LINE_STYLES['baseline_ref'], alpha=0.5,
               label='No reduction (1x)')
    ax.set_ylabel('Memory Reduction (x)')
    ax.set_title('Peak Memory Reduction', fontweight='bold', fontsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=fontsize_labels)
    
    # Add value labels
    for i, (bar, v) in enumerate(zip(bars, mem_reductions)):
        # Annotation removed: ax.annotate(f'{v:.1f}x', xy=(i, v), xytext=(0, 5), textcoords='offset points',
        #            ha='center', fontsize=fontsize_annotations, fontweight='bold',
        #            color=COLORS['neutral'])
        pass
    
    max_mem = max(mem_reductions) if mem_reductions else 2
    ax.set_ylim(0, max_mem * 1.25)
    
    fig.suptitle('Finetuning Efficiency Gains', fontsize=14, fontweight='bold', y=1.02)
    
    plt.tight_layout()
    
    if save_path:
        save_figure(fig, save_path)
    
    return fig


def plot_finetuning_tradeoff_scatter(
    results: Dict[str, Any],
    save_path: Optional[str] = None,
    figsize: Optional[Tuple[float, float]] = None,
) -> Any:
    """
    Create scatter plot showing efficiency vs performance trade-off.
    
    X-axis: Training Speedup
    Y-axis: AUROC Difference (efficient - baseline)
    Points colored by model, shaped by task.
    
    Args:
        results: Finetuning comparison results dict with 'summaries' key.
        save_path: Path to save figure (without extension).
        figsize: Figure size tuple. If None, uses (10, 8).
        
    Returns:
        Matplotlib figure object.
    """
    check_matplotlib()
    setup_publication_style()
    
    # Extract summaries
    summaries = None
    if 'summaries' in results:
        summaries = results['summaries']
    elif 'efficiency_comparison' in results and 'summaries' in results['efficiency_comparison']:
        summaries = results['efficiency_comparison']['summaries']
    
    if not summaries:
        print("      No finetuning comparison summaries available")
        return None
    
    if figsize is None:
        figsize = (10, 8)
    
    fig, ax = plt.subplots(1, 1, figsize=figsize)
    
    # Define markers for tasks
    task_markers = {
        'promoter': 'o',
        'enhancer': 's',
    }
    
    # Collect data and plot
    for s in summaries:
        model = s.get('model_alias', '')
        task = s.get('task', '')
        speedup = s.get('training_speedup', 1) or 1
        auroc_diff = s.get('auroc_diff', 0) or 0
        
        color = COLORS.get(model, COLORS['neutral'])
        marker = task_markers.get(task, 'o')
        display_model = get_model_display_name(model)
        
        ax.scatter(speedup, auroc_diff, c=color, marker=marker, s=200, 
                  edgecolors='black', linewidths=1.5, alpha=0.85,
                  label=f'{display_model} ({task})')
        
        # Add model label near point
        ax.annotate(f'{display_model}\n{task}', xy=(speedup, auroc_diff),
                   xytext=(8, 8), textcoords='offset points',
                   fontsize=8, alpha=0.8)
    
    # Add reference line at y=0 (no performance loss)
    ax.axhline(y=0, color='gray', linestyle=LINE_STYLES['baseline_ref'], linewidth=2,
               label='No performance loss')
    
    # Add quadrant annotations
    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    
    # Upper-right quadrant: ideal (faster + better)
    ax.fill_between([1, xlim[1]*1.1], [0, 0], [ylim[1]*1.1, ylim[1]*1.1], 
                    color=COLORS['accent'], alpha=0.1)
    # Add text annotations for quadrants
    ax.text(xlim[1]*0.9, ylim[1]*0.8, 'Ideal:\nFaster + Better', 
            ha='right', va='top', fontsize=9, fontstyle='italic', alpha=0.7)
    ax.text(xlim[1]*0.9, ylim[0]*0.8, 'Trade-off:\nFaster but Worse', 
            ha='right', va='bottom', fontsize=9, fontstyle='italic', alpha=0.7)
    
    ax.set_xlabel('Training Speedup (x)', fontsize=11)
    ax.set_ylabel('AUROC Difference (Efficient - Baseline)', fontsize=11)
    ax.set_title('Efficiency vs Performance Trade-off', fontsize=14, fontweight='bold')
    
    # Create legend with unique entries
    handles, labels_legend = ax.get_legend_handles_labels()
    by_label = dict(zip(labels_legend, handles))
    ax.legend(by_label.values(), by_label.keys(), loc='best', framealpha=0.9, fontsize=9)
    
    # Ensure x starts from 0 or 1
    ax.set_xlim(left=0)
    
    plt.tight_layout()
    
    if save_path:
        save_figure(fig, save_path)
    
    return fig


def plot_finetuning_comprehensive_dashboard(
    results: Dict[str, Any],
    save_path: Optional[str] = None,
    figsize: Optional[Tuple[float, float]] = None,
) -> Any:
    """
    Create comprehensive 2x3 dashboard for finetuning comparison.
    
    Panels:
    - (0,0): AUROC comparison (grouped bars)
    - (0,1): Training Speedup (bars with annotations)
    - (0,2): Memory Reduction (bars with annotations)
    - (1,0): Training Time comparison (seconds)
    - (1,1): Peak Memory comparison (GB)
    - (1,2): Model scaling - speedup vs model size
    
    Args:
        results: Finetuning comparison results dict.
        save_path: Path to save figure (without extension).
        figsize: Figure size tuple. If None, uses (16, 10).
        
    Returns:
        Matplotlib figure object.
    """
    check_matplotlib()
    setup_publication_style()
    
    # Extract summaries
    summaries = None
    if 'summaries' in results:
        summaries = results['summaries']
    elif 'efficiency_comparison' in results and 'summaries' in results['efficiency_comparison']:
        summaries = results['efficiency_comparison']['summaries']
    
    if not summaries:
        print("      No finetuning comparison summaries available")
        return None
    
    if figsize is None:
        figsize = (16, 10)
    
    fig, axes = plt.subplots(2, 3, figsize=figsize)
    
    # Extract data
    labels = []
    baseline_auroc = []
    efficient_auroc = []
    speedups = []
    mem_reductions = []
    baseline_time = []
    efficient_time = []
    baseline_memory = []
    efficient_memory = []
    model_params = []
    
    for s in summaries:
        model = s.get('model_alias', '')
        task = s.get('task', '')
        display_model = get_model_display_name(model) if model else model
        labels.append(f"{display_model}\n{task}")
        
        baseline_auroc.append(s.get('baseline_auroc', 0) or 0)
        efficient_auroc.append(s.get('efficient_auroc', 0) or 0)
        speedups.append(s.get('training_speedup', 1) or 1)
        mem_reductions.append(s.get('memory_reduction', 1) or 1)
        baseline_time.append(s.get('baseline_training_time_s', 0) or 0)
        efficient_time.append(s.get('efficient_training_time_s', 0) or 0)
        baseline_memory.append(s.get('baseline_peak_memory_gb', 0) or 0)
        efficient_memory.append(s.get('efficient_peak_memory_gb', 0) or 0)
        
        # Extract model size from alias
        params = 0
        if '110m' in model:
            params = 110
        elif '336m' in model:
            params = 336
        elif '500m' in model:
            params = 500
        elif '2.5b' in model:
            params = 2500
        model_params.append(params)
    
    num_items = len(labels)
    x = np.arange(num_items)
    width = 0.35
    fontsize_labels = 7 if num_items > 4 else 8
    fontsize_annotations = 7 if num_items > 4 else 8
    
    # Panel (0,0): AUROC Comparison
    ax = axes[0, 0]
    bars1 = ax.bar(x - width/2, baseline_auroc, width,
                   label='Baseline (HF)', color=COLORS['original'],
                   edgecolor=BAR_STYLE['edgecolor'], linewidth=BAR_STYLE['linewidth'],
                   alpha=BAR_STYLE['alpha'])
    bars2 = ax.bar(x + width/2, efficient_auroc, width,
                   label='Efficient', color=COLORS['efficient'],
                   edgecolor=BAR_STYLE['edgecolor'], linewidth=BAR_STYLE['linewidth'],
                   alpha=BAR_STYLE['alpha'])
    ax.set_ylabel('AUROC')
    ax.set_title('AUROC Comparison', fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=fontsize_labels)
    ax.legend(loc='upper right', fontsize=7)
    ax.set_ylim(0, 1.15)
    
    # Panel (0,1): Training Speedup
    ax = axes[0, 1]
    bars = ax.bar(x, speedups, color=COLORS['accent'],
                  edgecolor=BAR_STYLE['edgecolor'], linewidth=BAR_STYLE['linewidth'],
                  alpha=BAR_STYLE['alpha'])
    ax.axhline(y=1, color='gray', linestyle=LINE_STYLES['baseline_ref'], alpha=0.5)
    ax.set_ylabel('Speedup (x)')
    ax.set_title('Training Speedup', fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=fontsize_labels)
    for i, v in enumerate(speedups):
        # Annotation removed: ax.annotate(f'{v:.1f}x', xy=(i, v), xytext=(0, 3), textcoords='offset points',
        #            ha='center', fontsize=fontsize_annotations, fontweight='bold', color=COLORS['accent'])
        pass
    ax.set_ylim(0, max(speedups) * 1.25 if speedups else 2)
    
    # Panel (0,2): Memory Reduction
    ax = axes[0, 2]
    bars = ax.bar(x, mem_reductions, color=COLORS['neutral'],
                  edgecolor=BAR_STYLE['edgecolor'], linewidth=BAR_STYLE['linewidth'],
                  alpha=BAR_STYLE['alpha'])
    ax.axhline(y=1, color='gray', linestyle=LINE_STYLES['baseline_ref'], alpha=0.5)
    ax.set_ylabel('Reduction (x)')
    ax.set_title('Memory Reduction', fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=fontsize_labels)
    for i, v in enumerate(mem_reductions):
        # Annotation removed: ax.annotate(f'{v:.1f}x', xy=(i, v), xytext=(0, 3), textcoords='offset points',
        #            ha='center', fontsize=fontsize_annotations, fontweight='bold', color=COLORS['neutral'])
        pass
    ax.set_ylim(0, max(mem_reductions) * 1.25 if mem_reductions else 2)
    
    # Panel (1,0): Training Time
    ax = axes[1, 0]
    bars1 = ax.bar(x - width/2, baseline_time, width,
                   label='Baseline', color=COLORS['original'],
                   edgecolor=BAR_STYLE['edgecolor'], linewidth=BAR_STYLE['linewidth'],
                   alpha=BAR_STYLE['alpha'])
    bars2 = ax.bar(x + width/2, efficient_time, width,
                   label='Efficient', color=COLORS['efficient'],
                   edgecolor=BAR_STYLE['edgecolor'], linewidth=BAR_STYLE['linewidth'],
                   alpha=BAR_STYLE['alpha'])
    ax.set_ylabel('Training Time (s)')
    ax.set_title('Training Time Comparison', fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=fontsize_labels)
    ax.legend(loc='upper right', fontsize=7)
    
    # Panel (1,1): Peak Memory
    ax = axes[1, 1]
    bars1 = ax.bar(x - width/2, baseline_memory, width,
                   label='Baseline', color=COLORS['original'],
                   edgecolor=BAR_STYLE['edgecolor'], linewidth=BAR_STYLE['linewidth'],
                   alpha=BAR_STYLE['alpha'])
    bars2 = ax.bar(x + width/2, efficient_memory, width,
                   label='Efficient', color=COLORS['efficient'],
                   edgecolor=BAR_STYLE['edgecolor'], linewidth=BAR_STYLE['linewidth'],
                   alpha=BAR_STYLE['alpha'])
    ax.set_ylabel('Peak Memory (GB)')
    ax.set_title('Memory Usage Comparison', fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=fontsize_labels)
    ax.legend(loc='upper right', fontsize=7)
    
    # Panel (1,2): Model Scaling
    ax = axes[1, 2]
    
    # Group by task for line plot
    tasks = list(set(s.get('task', '') for s in summaries))
    task_colors = {'promoter': COLORS['accent'], 'enhancer': COLORS['neutral']}
    
    for task in tasks:
        task_data = [(s.get('model_alias', ''), s.get('training_speedup', 1))
                     for s in summaries if s.get('task') == task]
        
        # Sort by model size
        def get_size(model):
            if '110m' in model: return 110
            if '336m' in model: return 336
            if '500m' in model: return 500
            if '2.5b' in model: return 2500
            return 0
        
        task_data.sort(key=lambda x: get_size(x[0]))
        
        if task_data:
            models = [d[0] for d in task_data]
            spd = [d[1] for d in task_data]
            sizes = [get_size(m) for m in models]
            
            color = task_colors.get(task, COLORS['neutral'])
            ax.plot(sizes, spd, 'o-', color=color, linewidth=2, markersize=8,
                   label=f'{task.capitalize()}', alpha=0.85)
            
            # Add annotations
            for sz, sp in zip(sizes, spd):
                # Annotation removed: ax.annotate(f'{sp:.1f}x', xy=(sz, sp), xytext=(5, 5),
                #            textcoords='offset points', fontsize=7, color=color)
                pass
    
    ax.set_xlabel('Model Size (M params)')
    ax.set_ylabel('Training Speedup (x)')
    ax.set_title('Speedup vs Model Size', fontweight='bold')
    ax.legend(loc='best', fontsize=8)
    ax.set_xscale('log')
    
    fig.suptitle('Finetuning Comparison: Comprehensive Dashboard', 
                 fontsize=14, fontweight='bold', y=1.02)
    
    plt.tight_layout()
    
    if save_path:
        save_figure(fig, save_path)
    
    return fig


def plot_finetuning_scaling_analysis(
    results: Dict[str, Any],
    save_path: Optional[str] = None,
    figsize: Optional[Tuple[float, float]] = None,
) -> Any:
    """
    Create line plot showing how efficiency gains scale with model size.
    
    X-axis: Model parameters (110M, 336M, 500M)
    Y-axis: Training Speedup and Memory Reduction (dual axis)
    
    Args:
        results: Finetuning comparison results dict.
        save_path: Path to save figure (without extension).
        figsize: Figure size tuple. If None, uses (12, 6).
        
    Returns:
        Matplotlib figure object.
    """
    check_matplotlib()
    setup_publication_style()
    
    # Extract summaries
    summaries = None
    if 'summaries' in results:
        summaries = results['summaries']
    elif 'efficiency_comparison' in results and 'summaries' in results['efficiency_comparison']:
        summaries = results['efficiency_comparison']['summaries']
    
    if not summaries:
        print("      No finetuning comparison summaries available")
        return None
    
    if figsize is None:
        figsize = (12, 6)
    
    fig, ax1 = plt.subplots(1, 1, figsize=figsize)
    ax2 = ax1.twinx()
    
    # Extract and organize data by task
    tasks = list(set(s.get('task', '') for s in summaries))
    
    task_markers = {'promoter': 'o', 'enhancer': 's'}
    task_linestyles = {'promoter': '-', 'enhancer': '--'}
    
    def get_model_size(model):
        if '110m' in model: return 110
        if '336m' in model: return 336
        if '500m' in model: return 500
        if '2.5b' in model: return 2500
        return 0
    
    for task in tasks:
        task_summaries = [s for s in summaries if s.get('task') == task]
        task_summaries.sort(key=lambda s: get_model_size(s.get('model_alias', '')))
        
        if not task_summaries:
            continue
        
        sizes = [get_model_size(s.get('model_alias', '')) for s in task_summaries]
        speedups = [s.get('training_speedup', 1) for s in task_summaries]
        mem_reds = [s.get('memory_reduction', 1) for s in task_summaries]
        
        marker = task_markers.get(task, 'o')
        linestyle = task_linestyles.get(task, '-')
        
        # Plot speedup on primary axis
        line1, = ax1.plot(sizes, speedups, marker=marker, linestyle=linestyle,
                         color=COLORS['accent'], linewidth=2.5, markersize=10,
                         label=f'Speedup ({task})', alpha=0.9)
        
        # Plot memory reduction on secondary axis
        line2, = ax2.plot(sizes, mem_reds, marker=marker, linestyle=linestyle,
                         color=COLORS['neutral'], linewidth=2.5, markersize=10,
                         label=f'Memory Red. ({task})', alpha=0.9)
        
        # Add value annotations
        for sz, sp, mr in zip(sizes, speedups, mem_reds):
            # Annotation removed: ax1.annotate(f'{sp:.1f}x', xy=(sz, sp), xytext=(0, 10),
                        # textcoords='offset points', ha='center',
                        # fontsize=8, fontweight='bold', color=COLORS['accent'])
            # Annotation removed: ax2.annotate(f'{mr:.1f}x', xy=(sz, mr), xytext=(0, -15),
                        # textcoords='offset points', ha='center',
                        # fontsize=8, fontweight='bold', color=COLORS['neutral'])
            pass
    
    # Configure primary axis (speedup)
    ax1.set_xlabel('Model Size (M parameters)', fontsize=11)
    ax1.set_ylabel('Training Speedup (x)', fontsize=11, color=COLORS['accent'])
    ax1.tick_params(axis='y', labelcolor=COLORS['accent'])
    ax1.set_xscale('log')
    ax1.set_ylim(bottom=0)
    
    # Configure secondary axis (memory reduction)
    ax2.set_ylabel('Memory Reduction (x)', fontsize=11, color=COLORS['neutral'])
    ax2.tick_params(axis='y', labelcolor=COLORS['neutral'])
    ax2.set_ylim(bottom=0)
    
    # Add reference line
    ax1.axhline(y=1, color='gray', linestyle=LINE_STYLES['baseline_ref'], alpha=0.5)
    
    # Combine legends
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper left', 
               framealpha=0.9, fontsize=9)
    
    ax1.set_title('Efficiency Scaling with Model Size', fontsize=14, fontweight='bold')
    
    # Set x-axis ticks to show model sizes
    all_sizes = sorted(set(get_model_size(s.get('model_alias', '')) for s in summaries))
    ax1.set_xticks(all_sizes)
    ax1.set_xticklabels([f'{s}M' for s in all_sizes])
    
    plt.tight_layout()
    
    if save_path:
        save_figure(fig, save_path)
    
    return fig


def generate_finetuning_figures(
    results: Dict[str, Any],
    output_dir: Union[str, Path],
    formats: List[str] = ['png', 'pdf'],
) -> List[str]:
    """
    Generate all finetuning comparison figures.
    
    Args:
        results: Finetuning comparison results dict.
        output_dir: Output directory for figures.
        formats: List of output formats.
        
    Returns:
        List of saved figure paths.
    """
    check_matplotlib()
    setup_publication_style()
    
    output_dir = Path(output_dir)
    figures_dir = output_dir / 'figures'
    figures_dir.mkdir(parents=True, exist_ok=True)
    
    saved_paths = []
    
    # Figure 1: Performance comparison
    print("  Generating performance comparison figure...")
    try:
        fig = plot_finetuning_performance_comparison(
            results, save_path=str(figures_dir / 'performance_comparison')
        )
        if fig:
            saved_paths.extend([str(figures_dir / f'performance_comparison.{fmt}') for fmt in formats])
            plt.close(fig)
            print("    Done!")
    except Exception as e:
        print(f"    Error: {e}")
    
    # Figure 2: Efficiency summary
    print("  Generating efficiency summary figure...")
    try:
        fig = plot_finetuning_efficiency_summary(
            results, save_path=str(figures_dir / 'efficiency_summary')
        )
        if fig:
            saved_paths.extend([str(figures_dir / f'efficiency_summary.{fmt}') for fmt in formats])
            plt.close(fig)
            print("    Done!")
    except Exception as e:
        print(f"    Error: {e}")
    
    # Figure 3: Trade-off scatter
    print("  Generating trade-off scatter figure...")
    try:
        fig = plot_finetuning_tradeoff_scatter(
            results, save_path=str(figures_dir / 'tradeoff_scatter')
        )
        if fig:
            saved_paths.extend([str(figures_dir / f'tradeoff_scatter.{fmt}') for fmt in formats])
            plt.close(fig)
            print("    Done!")
    except Exception as e:
        print(f"    Error: {e}")
    
    # Figure 4: Comprehensive dashboard
    print("  Generating comprehensive dashboard figure...")
    try:
        fig = plot_finetuning_comprehensive_dashboard(
            results, save_path=str(figures_dir / 'comprehensive_dashboard')
        )
        if fig:
            saved_paths.extend([str(figures_dir / f'comprehensive_dashboard.{fmt}') for fmt in formats])
            plt.close(fig)
            print("    Done!")
    except Exception as e:
        print(f"    Error: {e}")
    
    # Figure 5: Scaling analysis
    print("  Generating scaling analysis figure...")
    try:
        fig = plot_finetuning_scaling_analysis(
            results, save_path=str(figures_dir / 'scaling_analysis')
        )
        if fig:
            saved_paths.extend([str(figures_dir / f'scaling_analysis.{fmt}') for fmt in formats])
            plt.close(fig)
            print("    Done!")
    except Exception as e:
        print(f"    Error: {e}")
    
    return saved_paths


def load_results_and_generate(
    results_path: Union[str, Path],
    output_dir: Optional[Union[str, Path]] = None,
    formats: List[str] = ['png', 'pdf'],
) -> List[str]:
    """
    Load results from JSON and generate all publication figures.
    
    Args:
        results_path: Path to summary.json file.
        output_dir: Output directory (default: same as results file).
        formats: Output formats.
        
    Returns:
        List of saved figure paths.
    """
    results_path = Path(results_path)
    
    if not results_path.exists():
        raise FileNotFoundError(f"Results file not found: {results_path}")
    
    with open(results_path, 'r') as f:
        results = json.load(f)
    
    if output_dir is None:
        output_dir = results_path.parent
    
    return generate_publication_figures(results, output_dir, formats)


# =============================================================================
# CLI entry point
# =============================================================================
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Generate publication-ready benchmark figures",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Generate figures from results file
    python publication_plots.py --results results/summary.json
    
    # Specify output directory
    python publication_plots.py --results results/summary.json --output figures/
    
    # Generate only PNG
    python publication_plots.py --results results/summary.json --formats png
        """
    )
    
    parser.add_argument("--results", "-r", required=True,
                        help="Path to summary.json file")
    parser.add_argument("--output", "-o", default=None,
                        help="Output directory (default: same as results file)")
    parser.add_argument("--formats", "-f", nargs='+', default=['png', 'pdf'],
                        help="Output formats (default: png pdf)")
    
    args = parser.parse_args()
    
    saved = load_results_and_generate(
        results_path=args.results,
        output_dir=args.output,
        formats=args.formats,
    )
    
    print(f"\nSaved {len(saved)} files:")
    for path in saved:
        print(f"  - {path}")
