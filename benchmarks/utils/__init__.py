"""
Utility functions for benchmarks.

This module provides shared utilities for:
- Data loading and preprocessing
- Evaluation metrics
- Result visualization
- Common benchmark utilities (memory, sequences, model loading)
"""

from .common import (
    get_model_class_and_tokenizers,
    generate_random_sequences,
    clear_memory,
    get_memory_gb,
    get_peak_memory_gb,
    is_oom_error,
)
from .data_loading import (
    load_promoter_dataset,
    load_enhancer_dataset,
    load_tf_binding_dataset,
    load_variant_dataset,
    load_classification_dataset,
    load_spliceai_dataset,
    load_deepsea_dataset,
    generate_synthetic_dataset,
    split_dataset,
    DNADataset,
    make_collate_fn,
)
from .metrics import (
    compute_classification_metrics,
    compute_regression_metrics,
    compute_multilabel_metrics,
    compute_auroc,
    compute_auprc,
)
from .visualization import (
    plot_speed_comparison,
    plot_memory_comparison,
    plot_quantization_impact,
    plot_downstream_results,
    plot_confusion_matrix,
    save_figure,
)
from .plot_style import (
    MODEL_COLORS,
    MODEL_ORDER,
    MODEL_DISPLAY_NAMES,
    VARIANT_STYLES,
    QUANT_HATCHES,
    QUANT_MARKERS,
    apply_rcparams,
    get_model_color,
    get_model_display_name,
    style_for,
    bar_style_for,
    scatter_style_for,
    create_model_legend,
    create_variant_legend,
    create_quant_legend,
)
from .heads import (
    ClassificationHead,
    SimpleClassificationHead,
    SequenceClassificationModel,
)
from .training import (
    train_epoch,
    evaluate_classification,
    evaluate_multilabel,
    run_training_loop,
)

__all__ = [
    # Common utilities
    'get_model_class_and_tokenizers',
    'generate_random_sequences',
    'clear_memory',
    'get_memory_gb',
    'get_peak_memory_gb',
    'is_oom_error',
    # Data loading
    'load_promoter_dataset',
    'load_enhancer_dataset',
    'load_tf_binding_dataset',
    'load_variant_dataset',
    'load_classification_dataset',
    'load_spliceai_dataset',
    'load_deepsea_dataset',
    'generate_synthetic_dataset',
    'split_dataset',
    'DNADataset',
    'make_collate_fn',
    # Metrics
    'compute_classification_metrics',
    'compute_regression_metrics',
    'compute_multilabel_metrics',
    'compute_auroc',
    'compute_auprc',
    # Visualization
    'plot_speed_comparison',
    'plot_memory_comparison',
    'plot_quantization_impact',
    'plot_downstream_results',
    'plot_confusion_matrix',
    'save_figure',
    # Plot styling (centralized)
    'MODEL_COLORS',
    'MODEL_ORDER',
    'MODEL_DISPLAY_NAMES',
    'VARIANT_STYLES',
    'QUANT_HATCHES',
    'QUANT_MARKERS',
    'apply_rcparams',
    'get_model_color',
    'get_model_display_name',
    'style_for',
    'bar_style_for',
    'scatter_style_for',
    'create_model_legend',
    'create_variant_legend',
    'create_quant_legend',
    # Classification heads
    'ClassificationHead',
    'SimpleClassificationHead',
    'SequenceClassificationModel',
    # Training utilities
    'train_epoch',
    'evaluate_classification',
    'evaluate_multilabel',
    'run_training_loop',
]
