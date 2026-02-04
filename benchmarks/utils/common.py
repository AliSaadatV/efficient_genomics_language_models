"""
Common utility functions shared across benchmark modules.

This module provides reusable functions for:
- Model loading and tokenization
- Random sequence generation
- Memory management
- GPU memory tracking
- OOM error detection
"""

import gc
import logging
import random
from typing import List, Tuple, Callable

import torch

# Module logger
logger = logging.getLogger(__name__)

# Import from main package
from efficient_glm import (
    EfficientGENALM,
    EfficientNT,
    tokenize,
    tokenize_unpad,
    tokenize_nt,
    tokenize_nt_unpad,
    is_nt_model,
)


def get_model_class_and_tokenizers(model_name: str) -> Tuple[type, Callable, Callable, str]:
    """
    Get the appropriate model class and tokenizer functions based on model name.
    
    Args:
        model_name: HuggingFace model name or alias.
        
    Returns:
        Tuple of (model_class, tokenize_fn, tokenize_unpad_fn, model_type_name).
    """
    if is_nt_model(model_name):
        logger.debug(f"Using Nucleotide Transformer for model: {model_name}")
        return (
            EfficientNT, 
            lambda seqs: tokenize_nt(seqs, model_name=model_name),
            lambda seqs: tokenize_nt_unpad(seqs, model_name=model_name),
            'EfficientNT',
        )
    else:
        logger.debug(f"Using GENA-LM for model: {model_name}")
        return (EfficientGENALM, tokenize, tokenize_unpad, 'EfficientGENALM')


def generate_random_sequences(
    num_sequences: int,
    seq_length: int,
    seed: int = 42
) -> List[str]:
    """
    Generate random DNA sequences for benchmarking.
    
    Args:
        num_sequences: Number of sequences to generate.
        seq_length: Length of each sequence in nucleotides.
        seed: Random seed for reproducibility.
        
    Returns:
        List of DNA sequences (strings of A, T, C, G).
    """
    random.seed(seed)
    bases = "ATCG"
    return [
        ''.join(random.choices(bases, k=seq_length))
        for _ in range(num_sequences)
    ]


def clear_memory() -> None:
    """
    Clear GPU memory cache and reset peak memory statistics.
    
    This should be called between benchmark runs to ensure accurate
    memory measurements.
    """
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def get_memory_gb() -> float:
    """
    Get current GPU memory allocated in GB.
    
    Returns:
        Current allocated GPU memory in gigabytes, or 0.0 if no GPU.
    """
    if torch.cuda.is_available():
        return torch.cuda.memory_allocated() / (1024 ** 3)
    return 0.0


def get_peak_memory_gb() -> float:
    """
    Get peak GPU memory allocated in GB.
    
    Returns:
        Peak allocated GPU memory in gigabytes, or 0.0 if no GPU.
    """
    if torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / (1024 ** 3)
    return 0.0


def is_oom_error(exc: BaseException) -> bool:
    """
    Check whether an exception indicates an error that should skip the benchmark.
    
    Catches:
        - CUDA out-of-memory errors
        - Position embedding overflow errors (when sequence exceeds model's max length)
    
    Args:
        exc: The exception to check.
        
    Returns:
        True if the exception should cause benchmark to skip, False otherwise.
    """
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    message = str(exc).lower()
    # OOM errors
    if "out of memory" in message:
        return True
    # Position embedding overflow (e.g., "expanded size of the tensor (753) must match the existing size (512)")
    if "expanded size" in message and "must match the existing size" in message:
        return True
    return False


__all__ = [
    'get_model_class_and_tokenizers',
    'generate_random_sequences',
    'clear_memory',
    'get_memory_gb',
    'get_peak_memory_gb',
    'is_oom_error',
]
