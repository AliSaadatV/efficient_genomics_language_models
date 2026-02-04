"""
Model and dataset registries for efficient GLM benchmarking.

This module provides centralized configuration for:
- Supported models (GENA-LM, Nucleotide Transformer)
- Benchmark datasets from HuggingFace
- Model aliases for easy reference
"""

from typing import Dict, Any, Optional, List
from dataclasses import dataclass


# =============================================================================
# Model Registry
# =============================================================================

@dataclass
class ModelConfig:
    """Configuration for a supported model."""
    hf_name: str  # HuggingFace model name
    model_type: str  # 'genalm' or 'nt'
    params: str  # Human-readable parameter count
    description: str
    max_seq_length: int = 4096  # Max sequence length (tokens) - architecture supports up to 4096
    vocab_size: int = 4096
    hidden_size: int = 768
    num_layers: int = 12


MODEL_REGISTRY: Dict[str, ModelConfig] = {
    # GENA-LM models
    "genalm-110m": ModelConfig(
        hf_name="AIRI-Institute/gena-lm-bert-base-t2t-multi",
        model_type="genalm",
        params="110M",
        description="GENA-LM 110M (base model)",
        max_seq_length=512,
        vocab_size=32000,
        hidden_size=768,
        num_layers=12,
    ),
    "genalm-336m": ModelConfig(
        hf_name="AIRI-Institute/gena-lm-bert-large-t2t",
        model_type="genalm",
        params="336M",
        description="GENA-LM 336M (large model)",
        max_seq_length=512,
        vocab_size=32000,
        hidden_size=1024,
        num_layers=24,
    ),
    
    # Nucleotide Transformer v1 models
    "nt-500m": ModelConfig(
        hf_name="InstaDeepAI/nucleotide-transformer-500m-human-ref",
        model_type="nt",
        params="500M",
        description="Nucleotide Transformer v1 500M (human reference)",
        max_seq_length=1000,
        vocab_size=4096,
        hidden_size=1280,
        num_layers=24,
    ),
    "nt-2.5b": ModelConfig(
        hf_name="InstaDeepAI/nucleotide-transformer-2.5b-multi-species",
        model_type="nt",
        params="2.5B",
        description="Nucleotide Transformer v1 2.5B (multi-species)",
        max_seq_length=2048,
        vocab_size=4105,
        hidden_size=2560,
        num_layers=32,
    ),
}


def get_model_config(model_alias: str) -> ModelConfig:
    """
    Get model configuration by alias.
    
    Args:
        model_alias: Model alias (e.g., 'nt-500m', 'genalm-110m').
        
    Returns:
        ModelConfig for the requested model.
        
    Raises:
        KeyError: If model alias not found.
    """
    if model_alias not in MODEL_REGISTRY:
        available = ", ".join(MODEL_REGISTRY.keys())
        raise KeyError(
            f"Unknown model alias: {model_alias}. "
            f"Available models: {available}"
        )
    return MODEL_REGISTRY[model_alias]


def get_hf_model_name(model_alias: str) -> str:
    """
    Get HuggingFace model name from alias.
    
    Args:
        model_alias: Model alias or HuggingFace name.
        
    Returns:
        HuggingFace model name.
    """
    if model_alias in MODEL_REGISTRY:
        return MODEL_REGISTRY[model_alias].hf_name
    # Assume it's already a HuggingFace name
    return model_alias


def list_models(model_type: Optional[str] = None) -> List[str]:
    """
    List available model aliases.
    
    Args:
        model_type: Filter by type ('genalm', 'nt', or None for all).
        
    Returns:
        List of model aliases.
    """
    if model_type is None:
        return list(MODEL_REGISTRY.keys())
    return [
        alias for alias, config in MODEL_REGISTRY.items()
        if config.model_type == model_type
    ]


# =============================================================================
# Dataset Registry
# =============================================================================

@dataclass
class DatasetConfig:
    """Configuration for a benchmark dataset."""
    name: str  # Task name in HuggingFace dataset
    seq_length: int  # Sequence length in bp
    num_classes: int  # Number of classification classes
    train_size: int  # Approximate training set size
    test_size: int  # Approximate test set size
    task_type: str  # 'binary', 'multiclass', or 'multilabel'
    description: str
    metric: str  # Primary evaluation metric


# HuggingFace dataset name
HF_DATASET_NAME = "InstaDeepAI/nucleotide_transformer_downstream_tasks_revised"


DATASET_REGISTRY: Dict[str, DatasetConfig] = {
    "promoter_all": DatasetConfig(
        name="promoter_all",
        seq_length=300,
        num_classes=2,
        train_size=30000,
        test_size=1584,
        task_type="binary",
        description="Promoter prediction (all promoters)",
        metric="f1",
    ),
    "enhancers": DatasetConfig(
        name="enhancers",
        seq_length=400,
        num_classes=2,
        train_size=30000,
        test_size=3000,
        task_type="binary",
        description="Enhancer element prediction",
        metric="f1",
    ),
    "splice_sites_all": DatasetConfig(
        name="splice_sites_all",
        seq_length=600,
        num_classes=3,
        train_size=30000,
        test_size=3000,
        task_type="multiclass",
        description="Splice site prediction (donor/acceptor/neither)",
        metric="f1_macro",
    ),
    "H3K27ac": DatasetConfig(
        name="H3K27ac",
        seq_length=1000,
        num_classes=2,
        train_size=30000,
        test_size=1616,
        task_type="binary",
        description="H3K27ac histone mark prediction",
        metric="auroc",
    ),
}


# Additional histone mark datasets (for reference)
HISTONE_MARKS = [
    "H2AFZ", "H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1", 
    "H3K4me2", "H3K4me3", "H3K9ac", "H3K9me3", "H4K20me1"
]


def get_dataset_config(task_name: str) -> DatasetConfig:
    """
    Get dataset configuration by task name.
    
    Args:
        task_name: Task name (e.g., 'promoter_all', 'H3K27ac').
        
    Returns:
        DatasetConfig for the requested task.
        
    Raises:
        KeyError: If task not found.
    """
    if task_name not in DATASET_REGISTRY:
        available = ", ".join(DATASET_REGISTRY.keys())
        raise KeyError(
            f"Unknown task: {task_name}. "
            f"Available tasks: {available}"
        )
    return DATASET_REGISTRY[task_name]


def list_datasets() -> List[str]:
    """
    List available dataset/task names.
    
    Returns:
        List of task names.
    """
    return list(DATASET_REGISTRY.keys())


# =============================================================================
# Benchmark Configuration
# =============================================================================

@dataclass
class BenchmarkConfig:
    """Configuration for benchmark experiments."""
    # Models to benchmark
    models: List[str]
    # Datasets/tasks to use
    tasks: List[str]
    # Quantization levels
    quantizations: List[Optional[str]]
    # Training parameters
    batch_size: int = 16
    learning_rate: float = 1e-4
    num_epochs: int = 5
    lora_rank: int = 16
    lora_alpha: float = 16.0
    # Random seed
    seed: int = 42


# Default benchmark configurations
DEFAULT_QUANTIZATION_BENCHMARK = BenchmarkConfig(
    models=["nt-500m", "genalm-110m"],
    tasks=["promoter_all", "enhancers", "splice_sites_all"],
    quantizations=[None, "8bit", "4bit"],
    batch_size=16,
    num_epochs=5,
)

DEFAULT_MEMORY_BENCHMARK = BenchmarkConfig(
    models=["nt-500m", "genalm-110m"],
    tasks=["H3K27ac"],  # 1000bp sequences
    quantizations=[None],
    batch_size=8,
    num_epochs=1,
)

DEFAULT_TRAINING_TIME_BENCHMARK = BenchmarkConfig(
    models=["nt-500m", "genalm-110m"],
    tasks=["H3K27ac"],  # 30k sequences, 1000bp
    quantizations=[None],
    batch_size=16,
    num_epochs=1,
)


# =============================================================================
# Utility Functions
# =============================================================================

def is_valid_model(model_alias_or_name: str) -> bool:
    """Check if a model alias or HuggingFace name is valid."""
    if model_alias_or_name in MODEL_REGISTRY:
        return True
    # Check if it matches a known HuggingFace pattern
    return (
        "gena-lm" in model_alias_or_name.lower() or
        "nucleotide-transformer" in model_alias_or_name.lower()
    )


def is_valid_task(task_name: str) -> bool:
    """Check if a task name is valid."""
    return task_name in DATASET_REGISTRY


def get_model_type(model_alias_or_name: str) -> str:
    """
    Determine model type ('genalm' or 'nt') from name.
    
    Args:
        model_alias_or_name: Model alias or HuggingFace name.
        
    Returns:
        Model type string.
    """
    if model_alias_or_name in MODEL_REGISTRY:
        return MODEL_REGISTRY[model_alias_or_name].model_type
    
    name_lower = model_alias_or_name.lower()
    if "gena-lm" in name_lower or "genalm" in name_lower:
        return "genalm"
    elif "nucleotide-transformer" in name_lower or "nt-" in name_lower:
        return "nt"
    else:
        raise ValueError(f"Cannot determine model type for: {model_alias_or_name}")
