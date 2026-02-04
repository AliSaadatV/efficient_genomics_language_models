"""
Efficient DNA Language Models: Fast inference and fine-tuning.

This package implements optimization techniques from the ESM-Efficient paper
for DNA language models including GENA-LM and Nucleotide Transformer:
- FlashAttention for O(n) memory usage
- Partition-Attention for variable-length sequences
- Token-Budget Batching for consistent computational load
- LoRA adapters for parameter-efficient fine-tuning
- Head-Only fine-tuning for lightweight task adaptation
- 4-bit/8-bit/16-bit quantization and precision reduction for reduced memory
- Activation checkpointing for training
- Multiple pooling strategies (CLS, Mean, Attention)

Supported Models:
- GENA-LM (AIRI-Institute/gena-lm-bert-base-t2t-multi)
- Nucleotide Transformer v1 (InstaDeepAI/nucleotide-transformer-500m-human-ref)
- Nucleotide Transformer 2.5B (InstaDeepAI/nucleotide-transformer-2.5b-multi-species)

Precision Hierarchy:
- FP32 (original baseline): 32-bit float, used by vanilla HuggingFace models
- BF16/FP16 (efficient default): 16-bit, 2x memory reduction vs FP32
- 8-bit (LLM.int8): 4x memory reduction vs FP32
- 4-bit (NF4): 8x memory reduction vs FP32

Efficient implementations use BF16 by default with additional optimizations
(FlashAttention, Partition-Attention, smart batching) for maximum performance.

Quantization Strategies (NT models only):
- Conservative: Quantizes attention only, keeps SwiGLU in FP16 (recommended)
- Aggressive: Quantizes all layers including SwiGLU (max memory savings)
"""

from dataclasses import dataclass, asdict
from typing import Optional, Dict, Any
from enum import Enum
import torch

# =============================================================================
# Implementation Mode (ESM-Efficient Paper Alignment)
# =============================================================================

class ImplementationMode(Enum):
    """
    Implementation modes for benchmarking, following ESM-Efficient paper methodology.
    
    For Speed/Memory Benchmarks (Fig 1A/1B style):
        - ORIGINAL_BF16: Vanilla HuggingFace models with BF16, standard attention, padded batching
        - EFFICIENT_BF16: Optimized implementations with BF16, FlashAttention, packing
        
    For Correctness Benchmarks (Fig 2A/2B style):
        - ORIGINAL_FP32: Vanilla HuggingFace models with FP32 (higher precision reference)
        - EFFICIENT_BF16: Optimized implementations with BF16
        - QUANT_8BIT, QUANT_4BIT: Quantized efficient variants for accuracy comparison
        
    This ensures fair comparison: speed/memory improvements come from algorithmic
    optimizations (FlashAttention, packing), not precision reduction. Correctness
    benchmarks verify that lower precision maintains accuracy.
    """
    # Baseline modes (vanilla HuggingFace, no FlashAttention, padded batching)
    ORIGINAL_FP32 = "original_fp32"    # For correctness comparison (Fig 2 style)
    ORIGINAL_BF16 = "original_bf16"    # For speed/memory comparison (Fig 1 style)
    
    # Efficient modes (FlashAttention, packing, token-budget batching)
    EFFICIENT_BF16 = "efficient_bf16"  # Default efficient implementation
    EFFICIENT_FP16 = "efficient_fp16"  # Alternative 16-bit
    
    # Quantized modes (within efficient implementation)
    QUANT_8BIT = "quant_8bit"          # 8-bit quantization (LLM.int8)
    QUANT_4BIT = "quant_4bit"          # 4-bit quantization (NF4)
    
    # H100-specific (optional)
    FP8 = "fp8"                        # FP8 precision (requires TransformerEngine)
    
    @property
    def is_original(self) -> bool:
        """Check if this is an original/baseline mode."""
        return self in (ImplementationMode.ORIGINAL_FP32, ImplementationMode.ORIGINAL_BF16)
    
    @property
    def is_efficient(self) -> bool:
        """Check if this is an efficient mode."""
        return self in (
            ImplementationMode.EFFICIENT_BF16,
            ImplementationMode.EFFICIENT_FP16,
            ImplementationMode.QUANT_8BIT,
            ImplementationMode.QUANT_4BIT,
            ImplementationMode.FP8,
        )
    
    @property
    def is_quantized(self) -> bool:
        """Check if this is a quantized mode."""
        return self in (ImplementationMode.QUANT_8BIT, ImplementationMode.QUANT_4BIT)
    
    @property
    def dtype(self) -> torch.dtype:
        """Get the torch dtype for this mode."""
        if self == ImplementationMode.ORIGINAL_FP32:
            return torch.float32
        elif self in (ImplementationMode.EFFICIENT_FP16,):
            return torch.float16
        else:
            # BF16 is default for most modes
            return torch.bfloat16
    
    @property
    def precision_str(self) -> str:
        """Get precision string for display/logging."""
        mapping = {
            ImplementationMode.ORIGINAL_FP32: "fp32",
            ImplementationMode.ORIGINAL_BF16: "bf16",
            ImplementationMode.EFFICIENT_BF16: "bf16",
            ImplementationMode.EFFICIENT_FP16: "fp16",
            ImplementationMode.QUANT_8BIT: "8bit",
            ImplementationMode.QUANT_4BIT: "4bit",
            ImplementationMode.FP8: "fp8",
        }
        return mapping.get(self, "bf16")
    
    @property
    def quantization(self) -> Optional[str]:
        """Get quantization type if applicable."""
        if self == ImplementationMode.QUANT_8BIT:
            return "8bit"
        elif self == ImplementationMode.QUANT_4BIT:
            return "4bit"
        return None
    
    @classmethod
    def from_string(cls, s: str) -> 'ImplementationMode':
        """Parse mode from string."""
        s_lower = s.lower().replace("-", "_").replace(" ", "_")
        for mode in cls:
            if mode.value == s_lower:
                return mode
        raise ValueError(f"Unknown implementation mode: {s}. Valid modes: {[m.value for m in cls]}")


def get_mode_display_name(mode: ImplementationMode, include_precision: bool = True) -> str:
    """
    Get display name for a mode suitable for plot labels.
    
    Args:
        mode: Implementation mode.
        include_precision: Whether to include precision in parentheses.
        
    Returns:
        Display string like "Original (BF16)" or "Efficient (BF16)".
    """
    if mode.is_original:
        base = "Original"
    else:
        base = "Efficient"
    
    if include_precision:
        precision = mode.precision_str.upper()
        if mode.is_quantized:
            return f"{base} ({precision})"
        return f"{base} ({precision})"
    return base


# =============================================================================
# Model Configuration
# =============================================================================

@dataclass
class ModelConfig:
    """
    Configuration for an efficient DNA language model.
    
    This dataclass captures all relevant configuration parameters for
    reproducibility and clarity about model setup.
    
    Attributes:
        model_alias: Short model name (e.g., 'genalm-110m', 'nt-500m')
        model_name: Full HuggingFace model name
        model_type: Model family ('genalm' or 'nt')
        precision: Data precision ('fp32', 'bf16', 'fp16', '8bit', '4bit')
        quantization_strategy: For NT models: 'conservative' or 'aggressive' (None for GENALM)
        use_flash_attention: Whether FlashAttention is enabled
        use_checkpointing: Whether activation checkpointing is enabled
        use_lora: Whether LoRA adapters are active
        lora_rank: LoRA rank if LoRA is enabled
        device: Device model is loaded on
        num_parameters: Total number of parameters
        trainable_parameters: Number of trainable parameters
    """
    model_alias: str
    model_name: str
    model_type: str  # 'genalm' or 'nt'
    precision: str  # 'fp32' (baseline), 'bf16', 'fp16' (efficient), '8bit', '4bit' (quantized)
    quantization_strategy: Optional[str] = None  # 'conservative', 'aggressive', None
    use_flash_attention: bool = True
    use_checkpointing: bool = False
    use_lora: bool = False
    lora_rank: Optional[int] = None
    device: str = 'cpu'
    num_parameters: int = 0
    trainable_parameters: int = 0
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary."""
        return asdict(self)
    
    def __str__(self) -> str:
        """Human-readable configuration summary."""
        lines = [
            f"ModelConfig:",
            f"  Model: {self.model_alias} ({self.model_type})",
            f"  HuggingFace: {self.model_name}",
            f"  Precision: {self.precision}",
        ]
        if self.quantization_strategy:
            lines.append(f"  Quantization Strategy: {self.quantization_strategy}")
        lines.extend([
            f"  FlashAttention: {self.use_flash_attention}",
            f"  Checkpointing: {self.use_checkpointing}",
        ])
        if self.use_lora:
            lines.append(f"  LoRA: rank={self.lora_rank}")
        lines.extend([
            f"  Device: {self.device}",
            f"  Parameters: {self.num_parameters:,} total, {self.trainable_parameters:,} trainable",
        ])
        return "\n".join(lines)


def _log_model_config(config: ModelConfig, verbose: bool = True) -> None:
    """Log model configuration on load."""
    if not verbose:
        return
    
    print(f"[EfficientModel] Loaded {config.model_alias}")
    print(f"  Precision: {config.precision}", end="")
    if config.quantization_strategy:
        print(f" (strategy: {config.quantization_strategy})")
    else:
        print()
    print(f"  FlashAttention: {config.use_flash_attention}")
    print(f"  Checkpointing: {config.use_checkpointing}")
    print(f"  Device: {config.device}")
    print(f"  Parameters: {config.num_parameters:,}")


from .model import EfficientGENALM, VanillaGENALM
from .nt_model import EfficientNT, VanillaNT, is_nt_model
from .tokenization import (
    tokenize, 
    tokenize_unpad, 
    DNATokenizer,
    tokenize_nt,
    tokenize_nt_unpad,
    NTTokenizer,
    get_nt_tokenizer,
    is_nt_model as is_nt_model_tokenizer,
)
from .lora import (
    LoRA,
    mark_only_lora_as_trainable,
    lora_state_dict,
    add_lora_to_model,
    get_lora_params,
    get_lora_parameters,
    count_lora_parameters,
    save_lora,
    load_lora,
)
from .baseline import BaselineGENALM, BaselineNT, load_baseline_model, clear_memory
from .registry import (
    MODEL_REGISTRY,
    DATASET_REGISTRY,
    HF_DATASET_NAME,
    get_model_config,
    get_hf_model_name,
    get_dataset_config,
    list_models,
    list_datasets,
)
# Pooling strategies
from .pooling import (
    CLSPooling,
    MeanPooling,
    AttentionPooling,
    MaxPooling,
    WeightedLayerPooling,
    get_pooling,
)
# Token-budget batching
from .batching import (
    TokenBudgetBatchSampler,
    SortedTokenBudgetBatchSampler,
    create_token_budget_dataloader,
    estimate_max_tokens,
    compute_sequence_lengths,
    PackedSequenceCollator,
)
# Training utilities with DeepSpeed support
from .training import (
    setup_training,
    setup_finetuning,
    setup_full_training,
    TrainingConfig,
    DEEPSPEED_AVAILABLE,
)

__version__ = "0.3.0"
__all__ = [
    # Implementation Mode
    "ImplementationMode",
    "get_mode_display_name",
    # Model Configuration
    "ModelConfig",
    # GENA-LM
    "EfficientGENALM",
    "VanillaGENALM",
    "tokenize",
    "tokenize_unpad",
    "DNATokenizer",
    # Nucleotide Transformer
    "EfficientNT",
    "VanillaNT",
    "tokenize_nt",
    "tokenize_nt_unpad",
    "NTTokenizer",
    "get_nt_tokenizer",
    "is_nt_model",
    # Baselines
    "BaselineGENALM",
    "BaselineNT",
    "load_baseline_model",
    "clear_memory",
    # Registry
    "MODEL_REGISTRY",
    "DATASET_REGISTRY",
    "HF_DATASET_NAME",
    "get_model_config",
    "get_hf_model_name",
    "get_dataset_config",
    "list_models",
    "list_datasets",
    # LoRA
    "LoRA",
    "mark_only_lora_as_trainable",
    "lora_state_dict",
    "add_lora_to_model",
    "get_lora_params",
    "get_lora_parameters",
    "count_lora_parameters",
    "save_lora",
    "load_lora",
    # Pooling
    "CLSPooling",
    "MeanPooling",
    "AttentionPooling",
    "MaxPooling",
    "WeightedLayerPooling",
    "get_pooling",
    # Token-Budget Batching
    "TokenBudgetBatchSampler",
    "SortedTokenBudgetBatchSampler",
    "create_token_budget_dataloader",
    "estimate_max_tokens",
    "compute_sequence_lengths",
    "PackedSequenceCollator",
    # Training utilities
    "setup_training",
    "setup_finetuning",
    "setup_full_training",
    "TrainingConfig",
    "DEEPSPEED_AVAILABLE",
]
