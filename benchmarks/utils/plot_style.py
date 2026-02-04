"""
Centralized plot styling for publication-quality figures.

This module provides a single source of truth for all plotting styles:
- Fixed model → color mapping (invariant across all figures)
- Variant encoding via linestyle/marker fill (not color)
- Quantization encoding via hatch patterns (bars) or marker shapes (scatter/line)
- Publication-quality rcParams defaults

Usage:
    from benchmarks.utils.plot_style import (
        MODEL_COLORS, MODEL_ORDER, apply_rcparams,
        style_for, bar_style_for, get_model_color,
        create_model_legend, create_variant_legend,
    )
    
    # Apply publication style once at start
    apply_rcparams()
    
    # Get styling for a line plot
    kwargs = style_for('genalm-110m', variant='efficient', quant='bf16')
    ax.plot(x, y, **kwargs)
    
    # Get styling for a bar plot
    kwargs = bar_style_for('nt-500m', variant='original', quant='8bit')
    ax.bar(x, y, **kwargs)
"""

from typing import Any, Dict, List, Optional, Tuple, Union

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


# =============================================================================
# Model Color Palette (Colorblind-safe, print-friendly)
# =============================================================================
# These colors are from the widely-used "publication" palette with high contrast
# and colorblind-friendliness. Each model ALWAYS has the same color everywhere.

MODEL_COLORS: Dict[str, str] = {
    'genalm-110m': '#0072B2',  # Blue
    'genalm-336m': '#D55E00',  # Vermillion (orange-red)
    'nt-500m': '#009E73',      # Bluish green
    'nt-2.5b': '#CC79A7',      # Reddish purple
}

# Consistent ordering for legends and x-axes
MODEL_ORDER: List[str] = ['genalm-110m', 'genalm-336m', 'nt-500m', 'nt-2.5b']

# Human-readable display names
MODEL_DISPLAY_NAMES: Dict[str, str] = {
    'genalm-110m': 'GENA-LM 110M',
    'genalm-336m': 'GENA-LM 336M',
    'nt-500m': 'NT 500M',
    'nt-2.5b': 'NT 2.5B',
}


# =============================================================================
# Variant Encoding (Original vs Efficient)
# Color is NEVER used for variant - only linestyle and marker fill
# =============================================================================

VARIANT_STYLES: Dict[str, Dict[str, Any]] = {
    'efficient': {
        'linestyle': '-',           # Solid line
        'markerfacecolor': 'auto',  # Filled marker (use model color)
        'linewidth': 2.2,
    },
    'original': {
        'linestyle': '--',          # Dashed line
        'markerfacecolor': 'none',  # Hollow marker
        'linewidth': 2.2,
    },
}

# Display labels for variants
VARIANT_DISPLAY_NAMES: Dict[str, str] = {
    'efficient': 'Efficient',
    'original': 'Original',
}


# =============================================================================
# Quantization Encoding
# For bars: hatch patterns
# For scatter/line: marker shapes
# =============================================================================

QUANT_HATCHES: Dict[str, Optional[str]] = {
    'bf16': None,    # No hatch (baseline)
    'fp16': None,    # No hatch (same as bf16)
    'none': None,    # No hatch (no quantization = bf16)
    '8bit': '//',    # Forward diagonal hatch
    '4bit': 'xx',    # Cross hatch
    'fp8': '\\\\',   # Backward diagonal hatch
}

QUANT_MARKERS: Dict[str, str] = {
    'bf16': 'o',     # Circle (baseline)
    'fp16': 'o',     # Circle (same as bf16)
    'none': 'o',     # Circle (no quantization = bf16)
    '8bit': 's',     # Square
    '4bit': '^',     # Triangle up
    'fp8': 'D',      # Diamond
}

# Display labels for quantization levels
QUANT_DISPLAY_NAMES: Dict[str, str] = {
    'bf16': 'BF16',
    'fp16': 'FP16',
    'none': 'BF16',
    '8bit': 'INT8',
    '4bit': 'INT4',
    'fp8': 'FP8',
}


# =============================================================================
# Publication-quality rcParams
# =============================================================================

PUBLICATION_RCPARAMS: Dict[str, Any] = {
    # Figure
    'figure.figsize': (10, 6),
    'figure.dpi': 300,
    'figure.facecolor': 'white',
    'figure.edgecolor': 'white',
    
    # Font
    'font.family': ['DejaVu Sans', 'Arial', 'Helvetica', 'sans-serif'],
    'font.size': 11,
    
    # Axes
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'axes.titleweight': 'bold',
    'axes.linewidth': 1.0,
    'axes.spines.top': False,
    'axes.spines.right': False,
    
    # Ticks
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'xtick.direction': 'out',
    'ytick.direction': 'out',
    'xtick.major.width': 1.0,
    'ytick.major.width': 1.0,
    
    # Legend
    'legend.fontsize': 10,
    'legend.framealpha': 0.9,
    'legend.edgecolor': 'gray',
    
    # Lines
    'lines.linewidth': 2.0,
    'lines.markersize': 7,
    
    # Grid
    'axes.grid': True,
    'grid.alpha': 0.3,
    'grid.linewidth': 0.5,
    
    # Savefig
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.1,
    'savefig.facecolor': 'white',
    'savefig.edgecolor': 'white',
}

# Default bar styling
BAR_DEFAULTS: Dict[str, Any] = {
    'edgecolor': 'black',
    'linewidth': 1.0,
    'alpha': 0.85,
}


# =============================================================================
# Helper Functions
# =============================================================================

def check_matplotlib() -> None:
    """Check if matplotlib is available."""
    if not MATPLOTLIB_AVAILABLE:
        raise ImportError(
            "matplotlib is required for plotting. "
            "Install with: pip install matplotlib"
        )


def apply_rcparams() -> None:
    """
    Apply publication-quality rcParams globally.
    
    Call this once at the start of your plotting script or notebook.
    """
    check_matplotlib()
    
    # Apply seaborn style first if available
    if SEABORN_AVAILABLE:
        sns.set_style('whitegrid')
    
    # Then override with our publication params
    plt.rcParams.update(PUBLICATION_RCPARAMS)


def get_model_color(model_key: str) -> str:
    """
    Get the fixed color for a model.
    
    Args:
        model_key: Model identifier (e.g., 'genalm-110m', 'nt-500m')
        
    Returns:
        Hex color string
        
    Raises:
        KeyError: If model_key is not recognized
    """
    # Normalize key (lowercase, handle variations)
    key = model_key.lower().replace('_', '-').replace(' ', '-')
    
    # Handle common variations
    key_mapping = {
        'gena-lm-110m': 'genalm-110m',
        'gena-lm-336m': 'genalm-336m',
        'genalm110m': 'genalm-110m',
        'genalm336m': 'genalm-336m',
        'nt500m': 'nt-500m',
        'nt2.5b': 'nt-2.5b',
        'nt-2.5b': 'nt-2.5b',
        'nt-25b': 'nt-2.5b',
    }
    
    key = key_mapping.get(key, key)
    
    if key not in MODEL_COLORS:
        raise KeyError(
            f"Unknown model '{model_key}'. "
            f"Valid models: {list(MODEL_COLORS.keys())}"
        )
    
    return MODEL_COLORS[key]


def get_model_display_name(model_key: str) -> str:
    """
    Get the human-readable display name for a model.
    
    Args:
        model_key: Model identifier (e.g., 'genalm-110m')
        
    Returns:
        Display name (e.g., 'GENA-LM 110M')
    """
    # Normalize key
    key = model_key.lower().replace('_', '-').replace(' ', '-')
    
    key_mapping = {
        'gena-lm-110m': 'genalm-110m',
        'gena-lm-336m': 'genalm-336m',
        'genalm110m': 'genalm-110m',
        'genalm336m': 'genalm-336m',
        'nt500m': 'nt-500m',
        'nt2.5b': 'nt-2.5b',
        'nt-25b': 'nt-2.5b',
    }
    
    key = key_mapping.get(key, key)
    
    return MODEL_DISPLAY_NAMES.get(key, model_key.upper())


def normalize_quant_key(quant: Optional[str]) -> str:
    """Normalize quantization key to standard form."""
    if quant is None:
        return 'bf16'
    
    key = str(quant).lower().replace('-', '').replace('_', '')
    
    # Handle common variations
    mapping = {
        'bf16': 'bf16',
        'fp16': 'fp16',
        'none': 'none',
        '8bit': '8bit',
        'int8': '8bit',
        '4bit': '4bit',
        'int4': '4bit',
        'fp8': 'fp8',
    }
    
    return mapping.get(key, 'bf16')


def style_for(
    model: str,
    variant: Optional[str] = None,
    quant: Optional[str] = None,
    marker: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Get styling kwargs for line/scatter plots.
    
    Color is determined by model identity.
    Linestyle and marker fill are determined by variant (original/efficient).
    Marker shape is determined by quantization level (if no explicit marker given).
    
    Args:
        model: Model identifier (e.g., 'genalm-110m')
        variant: 'original' or 'efficient' (default: None = efficient style)
        quant: Quantization level ('bf16', '8bit', '4bit', etc.)
        marker: Override marker shape (if None, uses quant-based marker)
        
    Returns:
        Dict of kwargs suitable for ax.plot() or ax.scatter()
    """
    color = get_model_color(model)
    
    # Get variant style (default to efficient)
    var_key = variant.lower() if variant else 'efficient'
    var_style = VARIANT_STYLES.get(var_key, VARIANT_STYLES['efficient'])
    
    # Get quantization marker
    quant_key = normalize_quant_key(quant)
    quant_marker = QUANT_MARKERS.get(quant_key, 'o')
    
    # Build kwargs
    kwargs: Dict[str, Any] = {
        'color': color,
        'linestyle': var_style['linestyle'],
        'linewidth': var_style['linewidth'],
        'marker': marker if marker is not None else quant_marker,
        'markersize': 8,
        'markeredgecolor': color,
        'markeredgewidth': 1.5,
    }
    
    # Handle marker fill based on variant
    if var_style['markerfacecolor'] == 'auto':
        kwargs['markerfacecolor'] = color  # Filled
    else:
        kwargs['markerfacecolor'] = var_style['markerfacecolor']  # 'none' = hollow
    
    return kwargs


def bar_style_for(
    model: str,
    variant: Optional[str] = None,
    quant: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Get styling kwargs for bar plots.
    
    Color is determined by model identity.
    Hatch pattern is determined by quantization level.
    Alpha/edge style differentiates variant (subtle).
    
    Args:
        model: Model identifier (e.g., 'genalm-110m')
        variant: 'original' or 'efficient' (default: None = efficient style)
        quant: Quantization level ('bf16', '8bit', '4bit', etc.)
        
    Returns:
        Dict of kwargs suitable for ax.bar()
    """
    color = get_model_color(model)
    
    # Get quantization hatch
    quant_key = normalize_quant_key(quant)
    hatch = QUANT_HATCHES.get(quant_key)
    
    # Build kwargs
    kwargs: Dict[str, Any] = {
        'color': color,
        'edgecolor': BAR_DEFAULTS['edgecolor'],
        'linewidth': BAR_DEFAULTS['linewidth'],
        'alpha': BAR_DEFAULTS['alpha'],
    }
    
    # Add hatch if present
    if hatch:
        kwargs['hatch'] = hatch
    
    # Subtle variant differentiation
    var_key = variant.lower() if variant else 'efficient'
    if var_key == 'original':
        # Original: slightly lower alpha, thicker edge
        kwargs['alpha'] = 0.65
        kwargs['linewidth'] = 1.5
        kwargs['linestyle'] = '--'
    
    return kwargs


def scatter_style_for(
    model: str,
    variant: Optional[str] = None,
    quant: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Get styling kwargs for scatter plots.
    
    Args:
        model: Model identifier
        variant: 'original' or 'efficient'
        quant: Quantization level
        
    Returns:
        Dict of kwargs suitable for ax.scatter()
    """
    color = get_model_color(model)
    
    # Get variant style
    var_key = variant.lower() if variant else 'efficient'
    var_style = VARIANT_STYLES.get(var_key, VARIANT_STYLES['efficient'])
    
    # Get quantization marker
    quant_key = normalize_quant_key(quant)
    marker = QUANT_MARKERS.get(quant_key, 'o')
    
    kwargs: Dict[str, Any] = {
        'c': color,
        'marker': marker,
        's': 80,  # Size
        'edgecolors': color,
        'linewidths': 1.5,
    }
    
    # Handle fill based on variant
    if var_style['markerfacecolor'] == 'auto':
        kwargs['facecolors'] = color
    else:
        kwargs['facecolors'] = 'none'  # Hollow
    
    return kwargs


# =============================================================================
# Legend Helpers
# =============================================================================

def create_model_legend(
    ax: Any,
    models: Optional[List[str]] = None,
    loc: str = 'upper right',
    **kwargs,
) -> Any:
    """
    Create a legend showing model colors.
    
    Args:
        ax: Matplotlib axes
        models: List of model keys to include (default: all in MODEL_ORDER)
        loc: Legend location
        **kwargs: Additional legend kwargs
        
    Returns:
        Legend object
    """
    check_matplotlib()
    
    if models is None:
        models = MODEL_ORDER
    
    handles = []
    labels = []
    
    for model in models:
        if model in MODEL_COLORS:
            color = MODEL_COLORS[model]
            handle = mpatches.Patch(
                facecolor=color,
                edgecolor='black',
                linewidth=0.5,
            )
            handles.append(handle)
            labels.append(get_model_display_name(model))
    
    return ax.legend(handles, labels, loc=loc, title='Model', **kwargs)


def create_variant_legend(
    ax: Any,
    loc: str = 'upper left',
    include_marker: bool = True,
    **kwargs,
) -> Any:
    """
    Create a legend showing variant encodings (linestyle/marker fill).
    
    Args:
        ax: Matplotlib axes
        loc: Legend location
        include_marker: Whether to show marker fill difference
        **kwargs: Additional legend kwargs
        
    Returns:
        Legend object
    """
    check_matplotlib()
    
    handles = []
    labels = []
    
    # Use a neutral gray for the variant legend
    neutral_color = '#555555'
    
    for var_key in ['efficient', 'original']:
        style = VARIANT_STYLES[var_key]
        
        if include_marker:
            handle = Line2D(
                [0], [0],
                color=neutral_color,
                linestyle=style['linestyle'],
                linewidth=style['linewidth'],
                marker='o',
                markersize=8,
                markerfacecolor=neutral_color if style['markerfacecolor'] == 'auto' else 'none',
                markeredgecolor=neutral_color,
                markeredgewidth=1.5,
            )
        else:
            handle = Line2D(
                [0], [0],
                color=neutral_color,
                linestyle=style['linestyle'],
                linewidth=style['linewidth'],
            )
        
        handles.append(handle)
        labels.append(VARIANT_DISPLAY_NAMES[var_key])
    
    return ax.legend(handles, labels, loc=loc, title='Variant', **kwargs)


def create_quant_legend(
    ax: Any,
    quant_levels: Optional[List[str]] = None,
    plot_type: str = 'bar',
    loc: str = 'lower right',
    **kwargs,
) -> Any:
    """
    Create a legend showing quantization encodings.
    
    Args:
        ax: Matplotlib axes
        quant_levels: List of quantization levels to include (default: bf16, 8bit, 4bit)
        plot_type: 'bar' for hatch patterns, 'line'/'scatter' for markers
        loc: Legend location
        **kwargs: Additional legend kwargs
        
    Returns:
        Legend object
    """
    check_matplotlib()
    
    if quant_levels is None:
        quant_levels = ['bf16', '8bit', '4bit']
    
    handles = []
    labels = []
    
    neutral_color = '#555555'
    
    for quant in quant_levels:
        quant_key = normalize_quant_key(quant)
        
        if plot_type == 'bar':
            hatch = QUANT_HATCHES.get(quant_key)
            handle = mpatches.Patch(
                facecolor=neutral_color,
                edgecolor='black',
                linewidth=1.0,
                hatch=hatch,
                alpha=0.85,
            )
        else:
            marker = QUANT_MARKERS.get(quant_key, 'o')
            handle = Line2D(
                [0], [0],
                color=neutral_color,
                linestyle='none',
                marker=marker,
                markersize=8,
                markerfacecolor=neutral_color,
                markeredgecolor=neutral_color,
            )
        
        handles.append(handle)
        labels.append(QUANT_DISPLAY_NAMES.get(quant_key, quant.upper()))
    
    return ax.legend(handles, labels, loc=loc, title='Precision', **kwargs)


def create_combined_legend(
    ax: Any,
    models: Optional[List[str]] = None,
    show_variants: bool = True,
    show_quant: bool = False,
    quant_levels: Optional[List[str]] = None,
    loc: str = 'upper right',
    ncol: int = 1,
    **kwargs,
) -> Any:
    """
    Create a combined legend with model colors and optionally variant/quant encodings.
    
    Args:
        ax: Matplotlib axes
        models: List of model keys to include
        show_variants: Include variant (original/efficient) in legend
        show_quant: Include quantization levels in legend
        quant_levels: Quantization levels to show
        loc: Legend location
        ncol: Number of columns
        **kwargs: Additional legend kwargs
        
    Returns:
        Legend object
    """
    check_matplotlib()
    
    if models is None:
        models = MODEL_ORDER
    
    handles = []
    labels = []
    
    # Model colors
    for model in models:
        if model in MODEL_COLORS:
            color = MODEL_COLORS[model]
            handle = mpatches.Patch(
                facecolor=color,
                edgecolor='black',
                linewidth=0.5,
            )
            handles.append(handle)
            labels.append(get_model_display_name(model))
    
    # Variant styles
    if show_variants:
        neutral_color = '#555555'
        for var_key in ['efficient', 'original']:
            style = VARIANT_STYLES[var_key]
            handle = Line2D(
                [0], [0],
                color=neutral_color,
                linestyle=style['linestyle'],
                linewidth=style['linewidth'],
                marker='o',
                markersize=6,
                markerfacecolor=neutral_color if style['markerfacecolor'] == 'auto' else 'none',
                markeredgecolor=neutral_color,
            )
            handles.append(handle)
            labels.append(VARIANT_DISPLAY_NAMES[var_key])
    
    # Quantization
    if show_quant:
        if quant_levels is None:
            quant_levels = ['bf16', '8bit', '4bit']
        
        for quant in quant_levels:
            quant_key = normalize_quant_key(quant)
            marker = QUANT_MARKERS.get(quant_key, 'o')
            handle = Line2D(
                [0], [0],
                color='#555555',
                linestyle='none',
                marker=marker,
                markersize=8,
                markerfacecolor='#555555',
            )
            handles.append(handle)
            labels.append(QUANT_DISPLAY_NAMES.get(quant_key, quant.upper()))
    
    return ax.legend(handles, labels, loc=loc, ncol=ncol, **kwargs)


# =============================================================================
# Utility Functions
# =============================================================================

def get_models_from_results(results: Dict[str, Any]) -> List[str]:
    """
    Extract model keys from benchmark results, in consistent order.
    
    Args:
        results: Benchmark results dictionary
        
    Returns:
        List of model keys in MODEL_ORDER
    """
    found_models = set()
    
    # Check various result structures
    if 'baseline_comparison' in results:
        comparisons = results['baseline_comparison'].get('comparisons', {})
        found_models.update(comparisons.keys())
    
    if 'models' in results:
        found_models.update(results['models'])
    
    # Return in consistent order
    return [m for m in MODEL_ORDER if m in found_models]


def save_figure(
    fig: Any,
    path: Union[str, 'Path'],
    formats: List[str] = ['png', 'pdf'],
    dpi: int = 300,
) -> List[str]:
    """
    Save figure in multiple formats.
    
    Args:
        fig: Matplotlib figure
        path: Base path (without extension)
        formats: List of formats to save
        dpi: DPI for raster formats
        
    Returns:
        List of saved file paths
    """
    from pathlib import Path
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
            edgecolor='white',
        )
        saved_paths.append(str(save_path))
    
    return saved_paths


# =============================================================================
# Exports
# =============================================================================

__all__ = [
    # Constants
    'MODEL_COLORS',
    'MODEL_ORDER',
    'MODEL_DISPLAY_NAMES',
    'VARIANT_STYLES',
    'VARIANT_DISPLAY_NAMES',
    'QUANT_HATCHES',
    'QUANT_MARKERS',
    'QUANT_DISPLAY_NAMES',
    'PUBLICATION_RCPARAMS',
    'BAR_DEFAULTS',
    # Functions
    'apply_rcparams',
    'get_model_color',
    'get_model_display_name',
    'normalize_quant_key',
    'style_for',
    'bar_style_for',
    'scatter_style_for',
    # Legend helpers
    'create_model_legend',
    'create_variant_legend',
    'create_quant_legend',
    'create_combined_legend',
    # Utilities
    'get_models_from_results',
    'save_figure',
    'check_matplotlib',
]
