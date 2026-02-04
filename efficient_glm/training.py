"""
Training utilities for Efficient DNA Language Models.

This module provides training wrappers with DeepSpeed ZeRO-offload enabled by default.
DeepSpeed ZeRO Stage 2 with CPU offload is the recommended configuration for training
as it significantly reduces GPU memory usage (up to 6x reduction).

Features:
- DeepSpeed ZeRO Stage 2 with CPU offload (default)
- Activation checkpointing support
- BF16 mixed precision training
- Gradient accumulation

Usage:
    from efficient_glm.training import setup_training, TrainingConfig
    
    # Setup training with DeepSpeed (default)
    model_engine, optimizer, scheduler = setup_training(
        model, 
        learning_rate=1e-4,
        batch_size=8,
    )
    
    # Training loop
    for batch in dataloader:
        loss = model_engine(batch)
        model_engine.backward(loss)
        model_engine.step()
"""

import os
import json
from pathlib import Path
from typing import Optional, Dict, Any, Tuple, Union
from dataclasses import dataclass

import torch
from torch import nn
from torch.optim import Optimizer, AdamW
from torch.optim.lr_scheduler import _LRScheduler


# Check for DeepSpeed availability
try:
    import deepspeed
    DEEPSPEED_AVAILABLE = True
except ImportError:
    deepspeed = None
    DEEPSPEED_AVAILABLE = False


@dataclass
class TrainingConfig:
    """
    Configuration for training with DeepSpeed ZeRO-offload.
    
    Attributes:
        use_deepspeed: Enable DeepSpeed (default: True)
        zero_stage: ZeRO optimization stage (default: 2)
        cpu_offload: Offload optimizer states to CPU (default: True)
        precision: Training precision ('bf16' or 'fp16')
        learning_rate: Learning rate
        weight_decay: Weight decay
        max_grad_norm: Gradient clipping norm
        gradient_accumulation_steps: Number of gradient accumulation steps
        batch_size: Micro batch size per GPU
        warmup_steps: Number of warmup steps
        deepspeed_config_path: Path to custom DeepSpeed config (optional)
    """
    use_deepspeed: bool = True
    zero_stage: int = 2
    cpu_offload: bool = True
    precision: str = 'bf16'
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    gradient_accumulation_steps: int = 1
    batch_size: int = 8
    warmup_steps: int = 0
    deepspeed_config_path: Optional[str] = None
    
    def to_deepspeed_config(self) -> Dict[str, Any]:
        """Convert to DeepSpeed configuration dictionary."""
        config = {
            "zero_optimization": {
                "stage": self.zero_stage,
                "contiguous_gradients": True,
                "overlap_comm": True,
                "reduce_scatter": True,
                "reduce_bucket_size": 500000000,
                "allgather_bucket_size": 500000000,
            },
            "gradient_accumulation_steps": self.gradient_accumulation_steps,
            "gradient_clipping": self.max_grad_norm,
            "train_batch_size": "auto",
            "train_micro_batch_size_per_gpu": self.batch_size,
            "wall_clock_breakdown": False,
            "steps_per_print": 100,
        }
        
        # Add CPU offload if enabled
        if self.cpu_offload and self.zero_stage >= 2:
            config["zero_optimization"]["offload_optimizer"] = {
                "device": "cpu",
                "pin_memory": True,
            }
        
        # Precision settings
        if self.precision == 'bf16':
            config["bf16"] = {"enabled": True}
            config["fp16"] = {"enabled": False}
        elif self.precision == 'fp16':
            config["bf16"] = {"enabled": False}
            config["fp16"] = {
                "enabled": True,
                "loss_scale": 0,
                "loss_scale_window": 1000,
                "initial_scale_power": 16,
                "hysteresis": 2,
                "min_loss_scale": 1,
            }
        
        return config


def check_deepspeed():
    """Check if DeepSpeed is available and provide installation instructions if not."""
    if not DEEPSPEED_AVAILABLE:
        raise ImportError(
            "DeepSpeed is required for training with ZeRO-offload. "
            "Install with: pip install deepspeed\n"
            "Or use setup_training(..., use_deepspeed=False) for standard PyTorch training."
        )


def get_default_deepspeed_config(
    config_path: Optional[str] = None,
    precision: str = 'bf16',
) -> Dict[str, Any]:
    """
    Load DeepSpeed configuration from file or return default.
    
    Args:
        config_path: Path to DeepSpeed config JSON file.
        precision: Precision mode ('bf16' or 'fp16')
        
    Returns:
        DeepSpeed configuration dictionary.
    """
    # Try to load from provided path
    if config_path and Path(config_path).exists():
        with open(config_path) as f:
            return json.load(f)
    
    # Try default paths
    default_paths = [
        'configs/deepspeed_zero2.json',
        '../configs/deepspeed_zero2.json',
        Path(__file__).parent.parent / 'configs' / f'deepspeed_zero2{"_fp16" if precision == "fp16" else ""}.json',
    ]
    
    for path in default_paths:
        path = Path(path)
        if path.exists():
            with open(path) as f:
                return json.load(f)
    
    # Return default configuration
    return TrainingConfig(precision=precision).to_deepspeed_config()


def setup_training(
    model: nn.Module,
    learning_rate: float = 1e-4,
    weight_decay: float = 0.01,
    batch_size: int = 8,
    use_deepspeed: bool = True,
    deepspeed_config: Optional[Union[str, Dict[str, Any]]] = None,
    optimizer: Optional[Optimizer] = None,
    lr_scheduler: Optional[_LRScheduler] = None,
    precision: str = 'bf16',
    gradient_accumulation_steps: int = 1,
    max_grad_norm: float = 1.0,
    cpu_offload: bool = True,
    verbose: bool = True,
) -> Tuple[Any, Any, Any]:
    """
    Setup training with DeepSpeed ZeRO-offload (default) or standard PyTorch.
    
    This is the recommended way to setup training for efficient DNA language models.
    DeepSpeed ZeRO Stage 2 with CPU offload is enabled by default, providing:
    - 2-3x memory reduction from optimizer state offloading
    - Efficient gradient communication
    - Support for larger batch sizes
    
    Args:
        model: The model to train.
        learning_rate: Learning rate (default: 1e-4).
        weight_decay: Weight decay (default: 0.01).
        batch_size: Micro batch size per GPU (default: 8).
        use_deepspeed: Use DeepSpeed for training (default: True).
        deepspeed_config: Path to config file or config dict.
        optimizer: Custom optimizer (optional, created if not provided).
        lr_scheduler: Custom LR scheduler (optional).
        precision: Training precision - 'bf16' or 'fp16' (default: 'bf16').
        gradient_accumulation_steps: Gradient accumulation steps (default: 1).
        max_grad_norm: Gradient clipping norm (default: 1.0).
        cpu_offload: Offload optimizer states to CPU (default: True).
        verbose: Print configuration (default: True).
        
    Returns:
        Tuple of (model_engine, optimizer, lr_scheduler).
        - With DeepSpeed: (DeepSpeedEngine, DeepSpeedOptimizer, scheduler)
        - Without DeepSpeed: (model, optimizer, scheduler)
        
    Example:
        >>> model = EfficientGENALM.from_pretrained('genalm-110m', checkpointing=True)
        >>> model_engine, optimizer, scheduler = setup_training(
        ...     model, 
        ...     learning_rate=1e-4,
        ...     batch_size=8,
        ... )
        >>> # Training loop
        >>> for batch in dataloader:
        ...     outputs = model_engine.forward_representation(batch['input_ids'])
        ...     loss = compute_loss(outputs, batch['labels'])
        ...     model_engine.backward(loss)
        ...     model_engine.step()
    """
    if use_deepspeed:
        check_deepspeed()
        
        # Get or create DeepSpeed config
        if isinstance(deepspeed_config, dict):
            ds_config = deepspeed_config
        else:
            ds_config = get_default_deepspeed_config(deepspeed_config, precision)
        
        # Update config with provided parameters
        ds_config['train_micro_batch_size_per_gpu'] = batch_size
        ds_config['gradient_accumulation_steps'] = gradient_accumulation_steps
        ds_config['gradient_clipping'] = max_grad_norm
        
        # Ensure CPU offload setting
        if cpu_offload and ds_config.get('zero_optimization', {}).get('stage', 2) >= 2:
            if 'zero_optimization' not in ds_config:
                ds_config['zero_optimization'] = {'stage': 2}
            ds_config['zero_optimization']['offload_optimizer'] = {
                'device': 'cpu',
                'pin_memory': True,
            }
        
        # Handle optimizer for CPU offload compatibility
        # When cpu_offload is enabled and no custom optimizer provided,
        # let DeepSpeed manage the optimizer (uses DeepSpeedCPUAdam internally)
        if optimizer is None and cpu_offload:
            # Ensure optimizer config exists for DeepSpeed to create internally
            if 'optimizer' not in ds_config:
                ds_config['optimizer'] = {
                    'type': 'AdamW',
                    'params': {
                        'lr': learning_rate,
                        'betas': [0.9, 0.999],
                        'eps': 1e-8,
                        'weight_decay': weight_decay,
                    }
                }
            else:
                # Update learning rate and weight decay in existing config
                ds_config['optimizer']['params']['lr'] = learning_rate
                ds_config['optimizer']['params']['weight_decay'] = weight_decay
            
            # Initialize DeepSpeed without external optimizer
            model_engine, optimizer, _, lr_scheduler = deepspeed.initialize(
                model=model,
                config=ds_config,
                lr_scheduler=lr_scheduler,
            )
        else:
            # Create optimizer if not provided (non-offload case)
            if optimizer is None:
                optimizer = AdamW(
                    model.parameters(),
                    lr=learning_rate,
                    weight_decay=weight_decay,
                )
            
            # Initialize DeepSpeed with external optimizer
            model_engine, optimizer, _, lr_scheduler = deepspeed.initialize(
                model=model,
                optimizer=optimizer,
                config=ds_config,
                lr_scheduler=lr_scheduler,
            )
        
        if verbose:
            print("[Training] DeepSpeed ZeRO-offload initialized")
            print(f"  ZeRO Stage: {ds_config.get('zero_optimization', {}).get('stage', 2)}")
            print(f"  CPU Offload: {cpu_offload}")
            print(f"  Precision: {precision}")
            print(f"  Batch Size: {batch_size}")
            print(f"  Gradient Accumulation: {gradient_accumulation_steps}")
        
        return model_engine, optimizer, lr_scheduler
    
    else:
        # Standard PyTorch training
        if optimizer is None:
            optimizer = AdamW(
                model.parameters(),
                lr=learning_rate,
                weight_decay=weight_decay,
            )
        
        # Move model to appropriate device and dtype
        device = next(model.parameters()).device
        if precision == 'bf16':
            model = model.to(torch.bfloat16)
        elif precision == 'fp16':
            model = model.to(torch.float16)
        
        if verbose:
            print("[Training] Standard PyTorch training")
            print(f"  Precision: {precision}")
            print(f"  Batch Size: {batch_size}")
            print(f"  Device: {device}")
        
        return model, optimizer, lr_scheduler


def create_deepspeed_config_file(
    output_path: str = 'configs/deepspeed_zero2.json',
    precision: str = 'bf16',
    cpu_offload: bool = True,
    zero_stage: int = 2,
) -> str:
    """
    Create a DeepSpeed configuration file.
    
    Args:
        output_path: Path to save the config file.
        precision: Training precision ('bf16' or 'fp16').
        cpu_offload: Enable CPU offload for optimizer states.
        zero_stage: ZeRO optimization stage (2 or 3).
        
    Returns:
        Path to the created config file.
    """
    config = TrainingConfig(
        precision=precision,
        cpu_offload=cpu_offload,
        zero_stage=zero_stage,
    ).to_deepspeed_config()
    
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w') as f:
        json.dump(config, f, indent=2)
    
    return str(output_path)


# =============================================================================
# Convenience Functions for Common Training Scenarios
# =============================================================================

def setup_finetuning(
    model: nn.Module,
    learning_rate: float = 1e-4,
    batch_size: int = 16,
    lora_rank: int = 16,
    use_deepspeed: bool = False,  # LoRA fine-tuning typically doesn't need DeepSpeed
    **kwargs,
) -> Tuple[Any, Any, Any]:
    """
    Setup for LoRA fine-tuning (typically doesn't need DeepSpeed due to low memory).
    
    Args:
        model: Model with LoRA already added (call model.add_lora() first).
        learning_rate: Learning rate (default: 1e-4).
        batch_size: Batch size (default: 16).
        lora_rank: LoRA rank for logging (default: 16).
        use_deepspeed: Use DeepSpeed (default: False for LoRA).
        **kwargs: Additional arguments passed to setup_training.
        
    Returns:
        Tuple of (model, optimizer, scheduler).
    """
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    
    print(f"[Fine-tuning] LoRA rank: {lora_rank}")
    print(f"  Trainable parameters: {trainable:,} ({100*trainable/total:.2f}%)")
    
    return setup_training(
        model,
        learning_rate=learning_rate,
        batch_size=batch_size,
        use_deepspeed=use_deepspeed,
        **kwargs,
    )


def setup_full_training(
    model: nn.Module,
    learning_rate: float = 1e-4,
    batch_size: int = 8,
    use_deepspeed: bool = True,  # DeepSpeed recommended for full training
    cpu_offload: bool = True,
    **kwargs,
) -> Tuple[Any, Any, Any]:
    """
    Setup for full model training (DeepSpeed ZeRO-offload recommended).
    
    Args:
        model: Model to train.
        learning_rate: Learning rate (default: 1e-4).
        batch_size: Batch size (default: 8).
        use_deepspeed: Use DeepSpeed (default: True).
        cpu_offload: CPU offload for optimizer (default: True).
        **kwargs: Additional arguments passed to setup_training.
        
    Returns:
        Tuple of (model_engine, optimizer, scheduler).
    """
    print("[Full Training] DeepSpeed ZeRO Stage 2 with CPU Offload")
    
    return setup_training(
        model,
        learning_rate=learning_rate,
        batch_size=batch_size,
        use_deepspeed=use_deepspeed,
        cpu_offload=cpu_offload,
        **kwargs,
    )
