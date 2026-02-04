"""
Utility functions for Efficient GENA-LM.
"""

import torch


def import_checkpointing(deepspeed: bool = False):
    """
    Import the appropriate checkpointing function.
    
    Args:
        deepspeed: Whether to use DeepSpeed checkpointing.
        
    Returns:
        Checkpoint function.
    """
    if deepspeed:
        try:
            import deepspeed
            return deepspeed.checkpointing.checkpoint
        except ImportError:
            raise ImportError("DeepSpeed is required for deepspeed checkpointing")
    else:
        from torch.utils.checkpoint import checkpoint
        return lambda *args: checkpoint(*args, use_reentrant=False)


def count_parameters(model: torch.nn.Module, trainable_only: bool = True) -> int:
    """
    Count the number of parameters in a model.
    
    Args:
        model: PyTorch model.
        trainable_only: If True, count only trainable parameters.
        
    Returns:
        Number of parameters.
    """
    if trainable_only:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())
