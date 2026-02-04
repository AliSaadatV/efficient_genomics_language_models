"""
Benchmarks for Efficient DNA Language Models.

This module contains all benchmarks and experiments from the ESM-Efficient paper,
adapted for DNA language models including GENA-LM and Nucleotide Transformer.

Benchmark Categories:
    - INFERENCE: Forward pass only, no gradients (speed, memory, quantization)
    - TRAINING: Full model training with backward pass (training time, memory ablation)
    - FINETUNING: Task-specific adaptation with LoRA or head-only training

Submodules:
    - inference: Speed, memory, and quantization benchmarks
    - downstream: DNA-specific downstream task evaluations (fine-tuning)
    - utils: Shared utilities for data loading, metrics, and visualization
"""

from enum import Enum
from dataclasses import dataclass
from typing import Optional, Dict, Any

from . import inference
from . import downstream
from . import utils


class BenchmarkMode(Enum):
    """
    Benchmark execution mode.
    
    This enum distinguishes between different types of model execution:
    
    - INFERENCE: Forward pass only, no gradient computation.
        - Used for: speed benchmarks, memory profiling, quantization tests
        - Typical settings: model.eval(), torch.no_grad()
        
    - TRAINING: Full model training with backward pass.
        - Used for: training time benchmarks, memory ablation studies
        - Typical settings: model.train(), gradient accumulation
        - Includes: DeepSpeed ZeRO-offload, activation checkpointing
        
    - FINETUNING: Task-specific adaptation with partial training.
        - Used for: downstream tasks with LoRA or head-only training
        - Typical settings: frozen backbone, trainable adapters
        - Trains only ~0.1% of parameters (LoRA) or task head
    """
    INFERENCE = "inference"      # Forward pass only, no gradients
    TRAINING = "training"        # Full training with backward pass  
    FINETUNING = "finetuning"   # LoRA or head-only fine-tuning


@dataclass
class BenchmarkResult:
    """
    Base class for benchmark results with mode tracking.
    
    All benchmark result dataclasses should include these common fields
    to ensure consistency in result reporting and analysis.
    
    Attributes:
        mode: Benchmark execution mode (inference/training/finetuning)
        model_alias: Short model identifier (e.g., 'genalm-110m', 'nt-500m')
        model_name: Full HuggingFace model name
        precision: Model precision ('bf16', 'fp16', '4bit', '8bit')
        batch_size: Batch size used
        seq_length: Sequence length used
        device: Device used for benchmark
    """
    mode: str  # BenchmarkMode value
    model_alias: str
    model_name: str
    precision: str
    batch_size: int
    seq_length: int
    device: str = 'cuda'
    
    # Optional fields for additional context
    quantization_strategy: Optional[str] = None  # 'conservative', 'aggressive'
    use_checkpointing: bool = False
    use_lora: bool = False
    lora_rank: Optional[int] = None
    use_deepspeed: bool = False


def get_mode_description(mode: BenchmarkMode) -> str:
    """Get a human-readable description for a benchmark mode."""
    descriptions = {
        BenchmarkMode.INFERENCE: "Forward pass only (no gradients)",
        BenchmarkMode.TRAINING: "Full training with backward pass",
        BenchmarkMode.FINETUNING: "LoRA or head-only fine-tuning",
    }
    return descriptions.get(mode, "Unknown mode")


__all__ = [
    'inference', 
    'downstream', 
    'utils',
    'BenchmarkMode',
    'BenchmarkResult',
    'get_mode_description',
]
