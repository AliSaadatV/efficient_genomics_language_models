"""
Inference benchmarks for Efficient GENA-LM.

This module contains benchmarks for measuring:
- Inference speed (FlashAttention, Partition-Attention)
- Memory usage across configurations
- Quantization impact on performance
- Baseline comparison (Original vs Efficient model)
"""

from .speed_benchmark import (
    run_speed_benchmark,
    benchmark_padded_vs_unpadded,
    benchmark_sequence_lengths,
    benchmark_batch_sizes,
)
from .memory_benchmark import (
    run_memory_benchmark,
    measure_peak_memory,
    benchmark_memory_vs_sequence_length,
    benchmark_memory_vs_batch_size,
)
from .quantization_benchmark import (
    run_quantization_benchmark,
    compare_quantization_accuracy,
    compare_quantization_speed,
    compare_quantization_memory,
)
from .baseline_comparison import (
    run_baseline_comparison,
    run_single_comparison,
    run_sequence_length_scaling,
    run_batch_size_scaling,
    MODEL_ALIASES,
)

__all__ = [
    'run_speed_benchmark',
    'benchmark_padded_vs_unpadded',
    'benchmark_sequence_lengths',
    'benchmark_batch_sizes',
    'run_memory_benchmark',
    'measure_peak_memory',
    'benchmark_memory_vs_sequence_length',
    'benchmark_memory_vs_batch_size',
    'run_quantization_benchmark',
    'compare_quantization_accuracy',
    'compare_quantization_speed',
    'compare_quantization_memory',
    'run_baseline_comparison',
    'run_single_comparison',
    'run_sequence_length_scaling',
    'run_batch_size_scaling',
    'MODEL_ALIASES',
]
