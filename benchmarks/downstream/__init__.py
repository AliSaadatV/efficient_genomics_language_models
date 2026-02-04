"""
Downstream task benchmarks for Efficient GENA-LM.

This module contains DNA-specific downstream task evaluations:
- Promoter prediction (binary classification)
- Enhancer prediction (binary classification)
- Transcription factor binding prediction (multi-label classification)
- Variant effect prediction (regression)
- Sequence classification (multi-class classification)
- SpliceAI splice site prediction (multi-class classification) [GENA-LM benchmark]
- DeepSea chromatin profiling (multi-label classification) [GENA-LM benchmark]
"""

from .promoter_prediction import run_promoter_benchmark, PromoterPredictor
from .enhancer_prediction import run_enhancer_benchmark, EnhancerPredictor
from .tf_binding_prediction import run_tf_binding_benchmark, TFBindingPredictor
from .variant_effect_prediction import run_variant_benchmark, VariantEffectPredictor
from .sequence_classification import run_classification_benchmark, SequenceClassifier
from .spliceai_prediction import run_spliceai_benchmark, SpliceAIPredictor
from .deepsea_chromatin import run_deepsea_benchmark, DeepSeaPredictor
from .baseline_comparison import (
    run_downstream_comparison,
    run_full_downstream_comparison,
    DownstreamComparisonResult,
    TaskComparisonSummary,
)
from .training_memory_benchmark import (
    run_training_memory_benchmark,
    run_full_memory_benchmark,
    MemoryBenchmarkResult,
)

__all__ = [
    # Original benchmarks
    'run_promoter_benchmark',
    'PromoterPredictor',
    'run_enhancer_benchmark',
    'EnhancerPredictor',
    'run_tf_binding_benchmark',
    'TFBindingPredictor',
    'run_variant_benchmark',
    'VariantEffectPredictor',
    'run_classification_benchmark',
    'SequenceClassifier',
    # GENA-LM benchmarks
    'run_spliceai_benchmark',
    'SpliceAIPredictor',
    'run_deepsea_benchmark',
    'DeepSeaPredictor',
    # Baseline comparison
    'run_downstream_comparison',
    'run_full_downstream_comparison',
    'DownstreamComparisonResult',
    'TaskComparisonSummary',
    # Training memory benchmark
    'run_training_memory_benchmark',
    'run_full_memory_benchmark',
    'MemoryBenchmarkResult',
]
