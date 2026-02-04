"""
Default benchmark configuration values.

This module centralizes all default values used across benchmarks to ensure
consistency and make it easy to understand/modify benchmark parameters.

Benchmark Modes:
    - INFERENCE: Forward pass only (model.eval(), torch.no_grad())
    - TRAINING: Full training with backward pass (memory ablation, training time)
    - FINETUNING: Task-specific adaptation (LoRA, head-only fine-tuning)

Implementation Modes (ESM-Efficient paper alignment):
    For Speed/Memory Benchmarks (Fig 1A/1B style):
        - ORIGINAL_BF16: Vanilla HuggingFace with BF16, standard attention, padded batching
        - EFFICIENT_BF16: Optimized with BF16, FlashAttention, packing
    
    For Correctness Benchmarks (Fig 2A/2B style):
        - ORIGINAL_FP32: Vanilla HuggingFace with FP32 (higher precision reference)
        - EFFICIENT_BF16: Optimized with BF16
        - QUANT_8BIT/QUANT_4BIT: Quantized variants for accuracy comparison

Usage:
    from configs.benchmark_defaults import (
        INFERENCE_DEFAULTS,
        TRAINING_DEFAULTS,
        FINETUNING_DEFAULTS,
        IMPLEMENTATION_MODES,
    )
    
    # Use defaults
    batch_size = INFERENCE_DEFAULTS['batch_size']
    
    # Override specific values
    my_config = {**TRAINING_DEFAULTS, 'batch_size': 16}
"""

from typing import Dict, List, Any, Optional
from dataclasses import dataclass
from enum import Enum


# =============================================================================
# Implementation Modes (ESM-Efficient Paper Alignment)
# =============================================================================

class BenchmarkType(Enum):
    """
    Benchmark type determines which implementation modes to compare.
    
    THROUGHPUT: Original BF16 vs Efficient BF16 (Fig 1 style)
        - Fair comparison: both use same precision
        - Speedup comes from FlashAttention, packing optimizations
        
    CORRECTNESS: Original FP32 vs Efficient BF16 (Fig 2 style)
        - Verifies that lower precision maintains accuracy
        - Also compares quantization variants (8-bit, 4-bit)
    """
    THROUGHPUT = "throughput"      # Original BF16 vs Efficient BF16
    SPEED_MEMORY = "throughput"    # Legacy alias (deprecated)
    CORRECTNESS = "correctness"    # Original FP32 vs Efficient BF16 + quantized


# Implementation mode defaults for each benchmark type
IMPLEMENTATION_MODES: Dict[str, Dict[str, str]] = {
    # For throughput benchmarks (Fig 1A/1B style)
    'throughput': {
        'original_precision': 'bf16',   # Baseline uses BF16 for fair comparison
        'efficient_precision': 'bf16',  # Efficient uses BF16
        'description': 'Throughput comparison with same precision (BF16)',
    },
    # Legacy alias (deprecated)
    'speed_memory': {
        'original_precision': 'bf16',
        'efficient_precision': 'bf16',
        'description': 'Throughput comparison with same precision (BF16)',
    },
    # For correctness benchmarks (Fig 2A/2B style)  
    'correctness': {
        'original_precision': 'fp32',   # Baseline uses FP32 as reference
        'efficient_precision': 'bf16',  # Efficient uses BF16
        'quantization_modes': ['8bit', '4bit'],  # Also test quantized variants
        'description': 'Correctness comparison (FP32 reference vs BF16/quantized)',
    },
}


def get_implementation_mode(benchmark_type: str) -> Dict[str, Any]:
    """
    Get implementation mode settings for a benchmark type.
    
    Args:
        benchmark_type: Either 'throughput' or 'correctness' (legacy: 'speed_memory')
        
    Returns:
        Dictionary with precision settings for original and efficient implementations.
    """
    if benchmark_type not in IMPLEMENTATION_MODES:
        raise ValueError(
            f"Unknown benchmark type: {benchmark_type}. "
            f"Valid types: {list(IMPLEMENTATION_MODES.keys())}"
        )
    return IMPLEMENTATION_MODES[benchmark_type].copy()


# =============================================================================
# Inference Benchmark Defaults
# =============================================================================

INFERENCE_DEFAULTS: Dict[str, Any] = {
    # Batch settings
    'batch_size': 16,
    'seq_lengths': [256, 512, 1024, 2048, 4096],  # Extended to 4096 for H100
    'default_seq_length': 1024,
    
    # Benchmark settings
    'num_runs': 1,            # Number of timing runs (single run)
    'warmup_runs': 3,         # Warmup runs before timing
    'num_sequences': 32,      # Number of sequences for throughput tests
    
    # Model settings
    'precision': 'bf16',      # Default precision
    'quantization': None,     # No quantization by default for inference benchmarks
    
    # Memory profiling
    'profile_memory': True,
}


# =============================================================================
# Training Benchmark Defaults (Full Training with Backward Pass)
# =============================================================================

TRAINING_DEFAULTS: Dict[str, Any] = {
    # Batch settings
    'batch_size': 8,          # Smaller batch for training due to activation memory
    'seq_length': 1000,       # Standard sequence length
    
    # DeepSpeed settings (ZeRO Stage 2 with CPU offload - DEFAULT)
    'use_deepspeed': True,    # ENABLED by default for training benchmarks
    'deepspeed_config': 'configs/deepspeed_zero2.json',
    'zero_stage': 2,
    'cpu_offload': True,      # Offload optimizer states to CPU
    
    # Checkpointing
    'use_checkpointing': True,  # Enable activation checkpointing by default
    
    # Optimization settings
    'learning_rate': 1e-4,
    'weight_decay': 0.01,
    'max_grad_norm': 1.0,
    
    # Training steps for benchmarking
    'num_steps': 5,           # Steps for memory measurement
    
    # Precision
    'precision': 'bf16',
}


# =============================================================================
# Fine-tuning Benchmark Defaults (LoRA or Head-Only)
# =============================================================================

FINETUNING_DEFAULTS: Dict[str, Any] = {
    # Batch settings
    'batch_size': 16,
    'seq_length': None,       # Task-dependent (uses task default)
    
    # LoRA settings
    'use_lora': True,
    'lora_rank': 16,
    'lora_alpha': 32,         # Usually 2x rank
    'lora_dropout': 0.1,
    'lora_layers': ('query', 'key', 'value'),
    
    # Training settings
    'epochs': 5,
    'learning_rate': 1e-4,
    'weight_decay': 0.01,
    'warmup_ratio': 0.1,
    
    # Checkpointing for fine-tuning
    'use_checkpointing': True,
    
    # Precision
    'precision': 'bf16',
    
    # Evaluation
    'eval_steps': 100,
    'save_steps': 500,
}


# =============================================================================
# Model-Specific Sequence Length Limits
# =============================================================================

MODEL_SEQ_LIMITS: Dict[str, int] = {
    # GENA-LM models (native 512 tokens, can extend with positional interpolation)
    'genalm-110m': 512,
    'genalm-336m': 512,
    
    # Nucleotide Transformer v1 (native 1000 tokens, architecture supports up to 4096)
    'nt-500m': 4096,   # Extended from 1000 (architecture supports RoPE up to 4096)
    'nt-2.5b': 4096,   # Extended from 1000 (architecture supports RoPE up to 4096)
}

# Native model limits (before extension) - for reference
MODEL_NATIVE_LIMITS: Dict[str, int] = {
    'genalm-110m': 512,
    'genalm-336m': 512,
    'nt-500m': 1000,
    'nt-2.5b': 1000,
}


# =============================================================================
# Quantization and Precision Settings
# =============================================================================

QUANTIZATION_DEFAULTS: Dict[str, Any] = {
    # For inference benchmarks - efficient modes (baseline uses FP32 or BF16)
    'modes': [None, '4bit', '8bit'],  # None = BF16 (efficient default)
    'fp8_available': False,  # FP8 requires H100 + TransformerEngine
    
    # NT-specific quantization strategy
    'nt_strategy': 'conservative',  # Keep SwiGLU in FP16 (recommended)
    
    # Memory estimation (bytes per parameter)
    # Precision hierarchy: FP32 (baseline) > BF16/FP16 (efficient) > FP8 > 8-bit > 4-bit
    'bits_per_param': {
        'fp32': 4.0,    # FP32 = 4 bytes (original baseline for correctness)
        None: 2.0,      # BF16 = 2 bytes (efficient default, no quantization)
        'bf16': 2.0,    # BF16 = 2 bytes (original baseline for speed/memory)
        'fp16': 2.0,    # FP16 = 2 bytes
        'fp8': 1.0,     # FP8 = 1 byte (H100 only)
        '8bit': 1.0,    # 8-bit = 1 byte
        '4bit': 0.5,    # 4-bit = 0.5 bytes
    },
    
    # Memory reduction factors vs FP32 baseline
    'memory_reduction_vs_fp32': {
        'fp32': 1.0,    # Baseline
        'bf16': 2.0,    # 2x reduction
        'fp16': 2.0,    # 2x reduction
        'fp8': 4.0,     # 4x reduction (H100 only)
        '8bit': 4.0,    # 4x reduction
        '4bit': 8.0,    # 8x reduction
    },
}


# =============================================================================
# Task-Specific Defaults
# =============================================================================

TASK_DEFAULTS: Dict[str, Dict[str, Any]] = {
    'promoter': {
        'seq_length': 300,
        'num_classes': 2,
        'metric': 'accuracy',
    },
    'enhancer': {
        'seq_length': 200,
        'num_classes': 2,
        'metric': 'accuracy',
    },
    'tf_binding': {
        'seq_length': 101,
        'num_classes': 690,
        'metric': 'macro_auroc',
    },
    'splice_site': {
        'seq_length': 15000,
        'num_classes': 3,
        'metric': 'accuracy',
    },
    'deepsea': {
        'seq_length': 1000,
        'num_classes': 919,
        'metric': 'macro_auroc',
    },
    'H3K27ac': {  # Chromatin accessibility benchmark task
        'seq_length': 1000,
        'num_classes': 2,
        'metric': 'accuracy',
    },
}


# =============================================================================
# Convenience Functions
# =============================================================================

def get_defaults_for_mode(mode: str) -> Dict[str, Any]:
    """
    Get default configuration for a benchmark mode.
    
    Args:
        mode: One of 'inference', 'training', 'finetuning'
        
    Returns:
        Dictionary of default values for the mode.
    """
    mode = mode.lower()
    if mode == 'inference':
        return INFERENCE_DEFAULTS.copy()
    elif mode == 'training':
        return TRAINING_DEFAULTS.copy()
    elif mode == 'finetuning':
        return FINETUNING_DEFAULTS.copy()
    else:
        raise ValueError(f"Unknown mode: {mode}. Expected 'inference', 'training', or 'finetuning'")


def get_seq_length_limit(model_alias: str) -> int:
    """
    Get maximum sequence length for a model.
    
    Args:
        model_alias: Model alias (e.g., 'genalm-110m', 'nt-500m')
        
    Returns:
        Maximum sequence length in tokens.
    """
    return MODEL_SEQ_LIMITS.get(model_alias, 512)


def validate_batch_size(batch_size: int, mode: str) -> int:
    """
    Validate and potentially adjust batch size for a mode.
    
    Args:
        batch_size: Requested batch size
        mode: Benchmark mode
        
    Returns:
        Validated batch size (may be reduced for training mode).
    """
    defaults = get_defaults_for_mode(mode)
    max_batch = defaults.get('batch_size', 16) * 2  # Allow up to 2x default
    
    if batch_size > max_batch and mode == 'training':
        import warnings
        warnings.warn(
            f"Batch size {batch_size} is large for training mode. "
            f"Consider using {defaults['batch_size']} to avoid OOM errors."
        )
    
    return batch_size


@dataclass
class BenchmarkConfig:
    """
    Combined configuration for running benchmarks.
    
    Example:
        >>> config = BenchmarkConfig.for_mode('training', model='nt-500m')
        >>> print(config.batch_size)
        8
        >>> print(config.use_deepspeed)
        True
    """
    mode: str
    model_alias: str
    batch_size: int
    seq_length: int
    precision: str
    use_checkpointing: bool
    use_deepspeed: bool
    use_lora: bool
    lora_rank: Optional[int]
    
    @classmethod
    def for_mode(
        cls, 
        mode: str, 
        model: str = 'genalm-110m',
        **overrides
    ) -> 'BenchmarkConfig':
        """Create configuration for a benchmark mode with optional overrides."""
        defaults = get_defaults_for_mode(mode)
        
        # Get model-specific seq_length if not specified
        seq_length = overrides.get('seq_length') or defaults.get('seq_length') or defaults.get('default_seq_length')
        if seq_length is None:
            seq_length = get_seq_length_limit(model)
        
        return cls(
            mode=mode,
            model_alias=model,
            batch_size=overrides.get('batch_size', defaults['batch_size']),
            seq_length=seq_length,
            precision=overrides.get('precision', defaults['precision']),
            use_checkpointing=overrides.get('use_checkpointing', defaults.get('use_checkpointing', False)),
            use_deepspeed=overrides.get('use_deepspeed', defaults.get('use_deepspeed', False)),
            use_lora=overrides.get('use_lora', defaults.get('use_lora', False)),
            lora_rank=overrides.get('lora_rank', defaults.get('lora_rank')),
        )
