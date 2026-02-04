"""
Baseline comparison benchmarks for downstream tasks.

This module compares the original HuggingFace model against the efficient
implementation on downstream tasks (fine-tuning), following the methodology
from the ESM-Efficient paper (Celik & Xie, 2025).

=============================================================================
WHAT "EFFICIENT" MEANS IN THIS BENCHMARK (ESM-Efficient Paper Methodology)
=============================================================================

The "efficient" implementation includes these optimizations:

1. **FlashAttention**: O(n) memory attention instead of O(n²)
   - Uses flash_attn library for memory-efficient attention
   - Enables processing of longer sequences without OOM

2. **Sequence Packing (Partition-Attention)**: No padding waste
   - Variable-length sequences packed without padding
   - Consistent GPU utilization across batches

3. **BF16 Precision**: 2x memory reduction vs FP32
   - Both baseline and efficient use BF16 for fair comparison
   - Speedup reflects algorithmic improvements, not precision

4. **LoRA (Low-Rank Adaptation)**: Parameter-efficient fine-tuning
   - Only ~0.1% of parameters trainable (vs 100% for full fine-tuning)
   - Matches ESM-Efficient paper's recommended approach
   - Default: rank=16, applied to query/key/value layers

5. **Activation Checkpointing**: Trade compute for memory
   - Recompute activations during backward pass
   - Enables larger batch sizes and models

=============================================================================
BENCHMARK METHODOLOGY
=============================================================================

Following ESM-Efficient paper (Fig 1 style - speed/memory comparison):

| Model Type | Precision | Attention | Packing | Fine-tuning | Checkpointing |
|------------|-----------|-----------|---------|-------------|---------------|
| Baseline   | BF16      | Standard  | Padded  | LoRA        | No            |
| Efficient  | BF16      | Flash     | Packed  | LoRA        | Smart*        |

*Smart checkpointing: Disabled for small models (genalm-110m, genalm-336m, nt-500m)
 to avoid overhead, enabled for large models (nt-2.5b) where memory is the bottleneck.

Key insight: Both use the same precision (BF16) and same fine-tuning method (LoRA),
so speedup and memory reduction come purely from algorithmic optimizations
(FlashAttention, sequence packing, activation checkpointing for large models).

Metrics measured:
- Task performance (accuracy, F1, AU-ROC, AU-PRC)
- Training time (per-epoch and total)
- Peak GPU memory during training
- Trainable parameters

Reference:
    Celik, M.H. & Xie, X. (2025). Efficient inference, training, and 
    fine-tuning of protein language models. iScience, 28(10), 113495.
    https://doi.org/10.1016/j.isci.2025.113495
"""

import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Union
from dataclasses import dataclass, asdict, field

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm

# PEFT library for LoRA (optional for baseline)
try:
    from peft import LoraConfig, get_peft_model, TaskType
    PEFT_AVAILABLE = True
except ImportError:
    PEFT_AVAILABLE = False

# Note: Install package with `pip install -e .` from repo root

from efficient_glm import (
    EfficientGENALM,
    EfficientNT,
    BaselineGENALM,
    BaselineNT,
    tokenize,
    tokenize_nt,
    is_nt_model,
)
from efficient_glm.registry import get_hf_model_name, get_model_config

from benchmarks.utils.common import clear_memory
from benchmarks.utils.data_loading import (
    load_promoter_dataset,
    load_enhancer_dataset,
    load_tf_binding_dataset,
    load_classification_dataset,
    DNADataset,
    DNADatasetConfig,
)
from benchmarks.utils.metrics import (
    compute_classification_metrics,
    compute_multilabel_metrics,
    ClassificationMetrics,
    MultilabelMetrics,
    format_metrics,
)


def should_use_checkpointing(model_alias: str, seq_length: int = 1000) -> bool:
    """
    Determine whether to use activation checkpointing based on model size.
    
    Activation checkpointing trades ~2x compute for memory savings. This is only
    beneficial when the model is memory-bound (large models or long sequences).
    For small models, the compute overhead actually slows down training.
    
    Args:
        model_alias: Model alias like 'genalm-110m', 'nt-500m', 'nt-2.5b'.
        seq_length: Sequence length being used.
        
    Returns:
        True if checkpointing should be enabled, False otherwise.
    """
    model_alias_lower = model_alias.lower()
    
    # Small models: checkpointing overhead not worth it
    if 'genalm-110m' in model_alias_lower or 'gena-lm-bert-base' in model_alias_lower:
        return False
    if 'genalm-336m' in model_alias_lower or 'gena-lm-bert-large' in model_alias_lower:
        return False
    
    # Medium models: only checkpoint for long sequences
    if 'nt-500m' in model_alias_lower or 'nucleotide-transformer-500m' in model_alias_lower:
        return seq_length >= 2048
    
    # Large models: always checkpoint
    if 'nt-2.5b' in model_alias_lower or 'nucleotide-transformer-2.5b' in model_alias_lower:
        return True
    
    # Default: checkpoint for safety
    return True


@dataclass
class DownstreamComparisonResult:
    """Results from a downstream task baseline comparison."""
    model_alias: str
    model_name: str
    task: str
    implementation: str  # 'baseline' or 'efficient'
    
    # Task performance
    accuracy: Optional[float] = None
    f1_score: Optional[float] = None
    auroc: Optional[float] = None
    auprc: Optional[float] = None
    
    # Training metrics
    training_time_s: float = 0.0
    per_epoch_time_s: float = 0.0
    num_epochs: int = 0
    final_train_loss: float = 0.0
    final_val_loss: float = 0.0
    
    # Memory metrics
    peak_memory_gb: float = 0.0
    model_memory_gb: float = 0.0
    
    # Model configuration
    total_params: int = 0
    trainable_params: int = 0
    use_lora: bool = False
    lora_rank: Optional[int] = None
    use_checkpointing: bool = False
    
    # Dataset info
    num_train_samples: int = 0
    num_val_samples: int = 0
    num_test_samples: int = 0
    batch_size: int = 16
    
    # Additional metrics
    extra_metrics: Dict[str, float] = field(default_factory=dict)


@dataclass
class TaskComparisonSummary:
    """Summary comparison between baseline and efficient for a task."""
    task: str
    model_alias: str
    
    baseline_accuracy: Optional[float] = None
    efficient_accuracy: Optional[float] = None
    accuracy_diff: Optional[float] = None
    
    baseline_f1: Optional[float] = None
    efficient_f1: Optional[float] = None
    f1_diff: Optional[float] = None
    
    baseline_auroc: Optional[float] = None
    efficient_auroc: Optional[float] = None
    auroc_diff: Optional[float] = None
    
    baseline_training_time_s: float = 0.0
    efficient_training_time_s: float = 0.0
    training_speedup: float = 1.0
    
    baseline_peak_memory_gb: float = 0.0
    efficient_peak_memory_gb: float = 0.0
    memory_reduction: float = 1.0
    
    baseline_trainable_params: int = 0
    efficient_trainable_params: int = 0
    param_reduction_percent: float = 0.0


def get_memory_stats() -> Tuple[float, float]:
    """Get current and peak GPU memory in GB."""
    if torch.cuda.is_available():
        current = torch.cuda.memory_allocated() / (1024 ** 3)
        peak = torch.cuda.max_memory_allocated() / (1024 ** 3)
        return current, peak
    return 0.0, 0.0


def get_hidden_size(model_alias: str) -> int:
    """Get hidden size from model alias using registry."""
    try:
        config = get_model_config(model_alias)
        return config.hidden_size
    except KeyError:
        # Fallback for HF model names
        name_lower = model_alias.lower()
        if 'nt-500m' in name_lower or 'nucleotide-transformer-500m' in name_lower:
            return 1280
        elif 'nt-2.5b' in name_lower or 'nucleotide-transformer-2.5b' in name_lower:
            return 2560
        elif 'genalm-336m' in name_lower or 'gena-lm-bert-large' in name_lower:
            return 1024
        return 768


class ClassificationHead(nn.Module):
    """Classification head for downstream tasks."""
    
    def __init__(self, hidden_size: int, num_classes: int, dropout: float = 0.1, 
                 dtype: torch.dtype = torch.float32):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, hidden_size, dtype=dtype),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, num_classes, dtype=dtype),
        )
    
    def forward(self, pooled_output: torch.Tensor) -> torch.Tensor:
        return self.classifier(pooled_output)


class DownstreamModel(nn.Module):
    """Wrapper combining base model with classification head."""
    
    def __init__(self, base_model, hidden_size: int, num_classes: int, 
                 task_type: str = 'binary', dropout: float = 0.1,
                 dtype: torch.dtype = torch.float32):
        super().__init__()
        self.base_model = base_model
        self.classifier = ClassificationHead(hidden_size, num_classes, dropout, dtype=dtype)
        self.task_type = task_type
        self.num_classes = num_classes
        self._dtype = dtype
    
    def forward(self, input_ids: torch.Tensor, 
                attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        if hasattr(self.base_model, 'get_pooled_output'):
            pooled = self.base_model.get_pooled_output(input_ids, attention_mask=attention_mask)
        else:
            output = self.base_model.forward_representation(input_ids, attention_mask=attention_mask)
            pooled = output[:, 0]
        return self.classifier(pooled)


def make_collate_fn(use_nt: bool = False, model_name: str = None):
    """Create collate function for appropriate tokenizer."""
    def collate_fn(batch):
        sequences, labels = zip(*batch)
        if use_nt:
            tokens, attention_mask = tokenize_nt(list(sequences), model_name=model_name)
        else:
            tokens, attention_mask = tokenize(list(sequences))
        
        if isinstance(labels[0], (list, np.ndarray)):
            labels_tensor = torch.tensor(labels, dtype=torch.float)
        else:
            labels_tensor = torch.tensor(labels, dtype=torch.long)
        
        return tokens, attention_mask, labels_tensor
    return collate_fn


def train_epoch(model, dataloader, optimizer, criterion, device):
    """Train for one epoch. Returns (loss, time)."""
    model.train()
    total_loss = 0
    num_batches = 0
    start_time = time.time()
    
    for tokens, attention_mask, labels in tqdm(dataloader, desc="Training", leave=False):
        tokens = tokens.to(device)
        attention_mask = attention_mask.to(device)
        labels = labels.to(device)
        
        optimizer.zero_grad()
        logits = model(tokens, attention_mask=attention_mask)
        # Compute loss in FP32 to avoid BF16 numerical issues
        loss = criterion(logits.float(), labels)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        num_batches += 1
    
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    
    return total_loss / num_batches, time.time() - start_time


def evaluate(model, dataloader, device, task_type='binary', num_classes=2, class_names=None):
    """Evaluate model. Returns (metrics, loss)."""
    model.eval()
    all_preds, all_labels, all_probs = [], [], []
    total_loss = 0
    num_batches = 0
    
    criterion = nn.BCEWithLogitsLoss() if task_type == 'multilabel' else nn.CrossEntropyLoss()
    
    with torch.no_grad():
        for tokens, attention_mask, labels in dataloader:
            tokens = tokens.to(device)
            attention_mask = attention_mask.to(device)
            labels = labels.to(device)
            
            logits = model(tokens, attention_mask=attention_mask)
            # Compute loss in FP32 to avoid BF16 numerical issues
            loss = criterion(logits.float(), labels)
            
            if task_type == 'multilabel':
                probs = torch.sigmoid(logits.float())
                preds = (probs > 0.5).long()
            else:
                probs = F.softmax(logits.float(), dim=-1)
                preds = torch.argmax(logits, dim=-1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
            if task_type == 'binary':
                all_probs.extend(probs[:, 1].float().cpu().numpy())
            else:
                all_probs.extend(probs.float().cpu().numpy())
            
            total_loss += loss.item()
            num_batches += 1
    
    if task_type == 'multilabel':
        metrics = compute_multilabel_metrics(
            np.array(all_labels), np.array(all_preds), np.array(all_probs), num_classes
        )
    else:
        metrics = compute_classification_metrics(
            np.array(all_labels), np.array(all_preds),
            np.array(all_probs) if task_type == 'binary' else None,
            num_classes, class_names
        )
    
    return metrics, total_loss / num_batches



def run_baseline_downstream(
    model_alias: str, task: str, train_dataset, val_dataset, test_dataset, config,
    num_epochs: int = 5, batch_size: int = 16, learning_rate: float = 1e-4,
    use_head_only: bool = False, use_lora: bool = True, lora_rank: int = 16,
    device: str = 'cuda', seed: int = 42,
) -> DownstreamComparisonResult:
    """
    Run downstream task with baseline (non-efficient) model.
    
    Args:
        use_head_only: If True, freeze backbone and train only classifier head.
                      Deprecated: use use_lora=True for fair comparison with efficient.
        use_lora: If True, add LoRA adapters to the model (requires PEFT library).
                 This enables a fair comparison with the efficient implementation.
        lora_rank: LoRA rank (default: 16, same as efficient).
    """
    if use_lora and not PEFT_AVAILABLE:
        raise ImportError("PEFT library required for LoRA. Install with: pip install peft")
    
    if use_lora:
        training_mode = f"LoRA (rank={lora_rank})"
    elif use_head_only:
        training_mode = "Head-only"
    else:
        training_mode = "Full fine-tuning"
    
    print(f"\n{'='*60}")
    print(f"Baseline Model: {model_alias}, Task: {task}")
    print(f"Training mode: {training_mode}")
    print(f"{'='*60}")
    
    torch.manual_seed(seed)
    np.random.seed(seed)
    clear_memory()
    
    device = torch.device(device if torch.cuda.is_available() else 'cpu')
    model_name = get_hf_model_name(model_alias)
    hidden_size = get_hidden_size(model_alias)  # Use alias, not HF model name
    use_nt = is_nt_model(model_name)
    
    print(f"Loading baseline model: {model_name}")
    
    try:
        # Baseline uses BF16 precision for fair speed/memory comparison (ESM paper approach)
        # This ensures speedup comes from algorithmic improvements (FlashAttention, packing),
        # not from precision reduction
        baseline_dtype = torch.bfloat16
        if use_nt:
            base_model = BaselineNT.from_pretrained(model_name, device=device, dtype=baseline_dtype)
        else:
            base_model = BaselineGENALM.from_pretrained(model_name, device=device, dtype=baseline_dtype)
    except Exception as e:
        print(f"Error loading baseline model: {e}")
        return DownstreamComparisonResult(model_alias=model_alias, model_name=model_name, 
                                          task=task, implementation='baseline')
    
    task_type = config.task_type
    num_classes = config.num_classes or 2
    
    # Apply LoRA if requested (for fair comparison with efficient implementation)
    actual_lora_rank = None
    if use_lora:
        print(f"Adding LoRA adapters (rank={lora_rank})...")
        # Determine target modules based on model type
        if use_nt:
            target_modules = ["query", "key", "value"]
        else:
            # GENA-LM BERT-style attention layer names
            target_modules = ["query", "key", "value"]
        
        lora_config = LoraConfig(
            r=lora_rank,
            lora_alpha=lora_rank * 2,  # Standard alpha = 2 * rank
            target_modules=target_modules,
            lora_dropout=0.1,
            bias="none",
            task_type=TaskType.FEATURE_EXTRACTION,
        )
        # Apply LoRA to the underlying HuggingFace model
        base_model.model = get_peft_model(base_model.model, lora_config)
        actual_lora_rank = lora_rank
    
    # Baseline model uses BF16 precision for fair speed/memory comparison (ESM paper approach)
    # Both baseline and efficient use the same precision so speedup reflects algorithmic improvements
    baseline_dtype = torch.bfloat16
    model = DownstreamModel(base_model, hidden_size, num_classes, task_type, dtype=baseline_dtype).to(device=device, dtype=baseline_dtype)
    
    # Freeze backbone for head-only fine-tuning (only if not using LoRA)
    if use_head_only and not use_lora:
        for param in model.base_model.parameters():
            param.requires_grad = False
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total params: {total_params:,}, Trainable: {trainable_params:,} ({100*trainable_params/total_params:.2f}%)")
    
    collate_fn = make_collate_fn(use_nt=use_nt, model_name=model_name)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
    
    # Only train parameters with requires_grad=True (classifier head for head-only mode)
    trainable_params_list = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params_list, lr=learning_rate, weight_decay=0.01)
    criterion = nn.BCEWithLogitsLoss() if task_type == 'multilabel' else nn.CrossEntropyLoss()
    
    clear_memory()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    
    print("\nTraining...")
    total_training_time = 0.0
    final_train_loss, final_val_loss = 0.0, 0.0
    
    for epoch in range(num_epochs):
        train_loss, epoch_time = train_epoch(model, train_loader, optimizer, criterion, device)
        val_metrics, val_loss = evaluate(model, val_loader, device, task_type, num_classes, config.class_names)
        total_training_time += epoch_time
        final_train_loss, final_val_loss = train_loss, val_loss
        print(f"Epoch {epoch + 1}/{num_epochs} - Train: {train_loss:.4f}, Val: {val_loss:.4f}")
    
    _, peak_memory = get_memory_stats()
    
    print("\nEvaluating on test set...")
    test_metrics, _ = evaluate(model, test_loader, device, task_type, num_classes, config.class_names)
    print(format_metrics(test_metrics))
    
    if task_type == 'multilabel':
        accuracy, f1_score = None, test_metrics.macro_f1
        auroc, auprc = test_metrics.macro_auroc, test_metrics.macro_auprc
        extra_metrics = {'micro_auroc': test_metrics.micro_auroc, 'micro_auprc': test_metrics.micro_auprc}
    else:
        accuracy, f1_score = test_metrics.accuracy, test_metrics.f1_score
        auroc, auprc = test_metrics.auroc, test_metrics.auprc
        extra_metrics = {}
    
    del model, base_model, optimizer
    clear_memory()
    
    return DownstreamComparisonResult(
        model_alias=model_alias, model_name=model_name, task=task, implementation='baseline',
        accuracy=accuracy, f1_score=f1_score, auroc=auroc, auprc=auprc,
        training_time_s=total_training_time, per_epoch_time_s=total_training_time/num_epochs,
        num_epochs=num_epochs, final_train_loss=final_train_loss, final_val_loss=final_val_loss,
        peak_memory_gb=peak_memory, total_params=total_params, trainable_params=trainable_params,
        use_lora=use_lora,
        lora_rank=actual_lora_rank,
        use_checkpointing=False,
        num_train_samples=len(train_dataset), num_val_samples=len(val_dataset),
        num_test_samples=len(test_dataset), batch_size=batch_size, extra_metrics=extra_metrics,
    )


def run_efficient_downstream(
    model_alias: str, task: str, train_dataset, val_dataset, test_dataset, config,
    num_epochs: int = 5, batch_size: int = 16, learning_rate: float = 1e-4,
    use_lora: bool = True, lora_rank: int = 16, use_checkpointing: Union[bool, str] = 'auto',
    device: str = 'cuda', seed: int = 42,
) -> DownstreamComparisonResult:
    """
    Run downstream task with efficient model implementation.
    
    Args:
        use_checkpointing: Whether to use activation checkpointing.
            - True: Always use checkpointing
            - False: Never use checkpointing
            - 'auto': Use smart checkpointing based on model size (recommended)
    """
    # Smart checkpointing: determine based on model size if 'auto'
    if use_checkpointing == 'auto':
        actual_checkpointing = should_use_checkpointing(model_alias)
    else:
        actual_checkpointing = bool(use_checkpointing)
    
    print(f"\n{'='*60}")
    print(f"Efficient Model: {model_alias}, Task: {task}")
    print(f"LoRA: {use_lora} (rank={lora_rank}), Checkpointing: {actual_checkpointing}")
    print(f"{'='*60}")
    
    torch.manual_seed(seed)
    np.random.seed(seed)
    clear_memory()
    
    device = torch.device(device if torch.cuda.is_available() else 'cpu')
    model_name = get_hf_model_name(model_alias)
    hidden_size = get_hidden_size(model_alias)  # Use alias, not HF model name
    use_nt = is_nt_model(model_name)
    
    print(f"Loading efficient model: {model_name}")
    
    try:
        if use_nt:
            base_model = EfficientNT.from_pretrained(model_name, device=device, dtype=torch.bfloat16,
                                                     checkpointing=actual_checkpointing)
        else:
            base_model = EfficientGENALM.from_pretrained(model_name, device=device, dtype=torch.bfloat16,
                                                         checkpointing=actual_checkpointing)
    except Exception as e:
        print(f"Error loading efficient model: {e}")
        return DownstreamComparisonResult(model_alias=model_alias, model_name=model_name,
                                          task=task, implementation='efficient')
    
    if use_lora:
        print(f"Adding LoRA adapters (rank={lora_rank})...")
        base_model.add_lora(rank=lora_rank, layers=('query', 'key', 'value'))
    
    task_type = config.task_type
    num_classes = config.num_classes or 2
    
    efficient_dtype = torch.bfloat16
    model = DownstreamModel(base_model, hidden_size, num_classes, task_type, dtype=efficient_dtype).to(device=device, dtype=efficient_dtype)
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total params: {total_params:,}, Trainable: {trainable_params:,} ({100*trainable_params/total_params:.2f}%)")
    
    collate_fn = make_collate_fn(use_nt=use_nt, model_name=model_name)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
    
    if use_lora:
        trainable_params_list = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable_params_list, lr=learning_rate, weight_decay=0.01)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    
    criterion = nn.BCEWithLogitsLoss() if task_type == 'multilabel' else nn.CrossEntropyLoss()
    
    clear_memory()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    
    print("\nTraining...")
    total_training_time = 0.0
    final_train_loss, final_val_loss = 0.0, 0.0
    
    for epoch in range(num_epochs):
        train_loss, epoch_time = train_epoch(model, train_loader, optimizer, criterion, device)
        val_metrics, val_loss = evaluate(model, val_loader, device, task_type, num_classes, config.class_names)
        total_training_time += epoch_time
        final_train_loss, final_val_loss = train_loss, val_loss
        print(f"Epoch {epoch + 1}/{num_epochs} - Train: {train_loss:.4f}, Val: {val_loss:.4f}")
    
    _, peak_memory = get_memory_stats()
    
    print("\nEvaluating on test set...")
    test_metrics, _ = evaluate(model, test_loader, device, task_type, num_classes, config.class_names)
    print(format_metrics(test_metrics))
    
    if task_type == 'multilabel':
        accuracy, f1_score = None, test_metrics.macro_f1
        auroc, auprc = test_metrics.macro_auroc, test_metrics.macro_auprc
        extra_metrics = {'micro_auroc': test_metrics.micro_auroc, 'micro_auprc': test_metrics.micro_auprc}
    else:
        accuracy, f1_score = test_metrics.accuracy, test_metrics.f1_score
        auroc, auprc = test_metrics.auroc, test_metrics.auprc
        extra_metrics = {}
    
    del model, base_model, optimizer
    clear_memory()
    
    return DownstreamComparisonResult(
        model_alias=model_alias, model_name=model_name, task=task, implementation='efficient',
        accuracy=accuracy, f1_score=f1_score, auroc=auroc, auprc=auprc,
        training_time_s=total_training_time, per_epoch_time_s=total_training_time/num_epochs,
        num_epochs=num_epochs, final_train_loss=final_train_loss, final_val_loss=final_val_loss,
        peak_memory_gb=peak_memory, total_params=total_params, trainable_params=trainable_params,
        use_lora=use_lora, lora_rank=lora_rank if use_lora else None, use_checkpointing=actual_checkpointing,
        num_train_samples=len(train_dataset), num_val_samples=len(val_dataset),
        num_test_samples=len(test_dataset), batch_size=batch_size, extra_metrics=extra_metrics,
    )


def run_downstream_comparison(
    model_alias: str, task: str = 'promoter', num_epochs: int = 5, batch_size: int = 16,
    learning_rate: float = 1e-4, use_lora: bool = True, lora_rank: int = 16,
    use_checkpointing: Union[bool, str] = 'auto', use_synthetic: bool = True,
    num_samples: int = 2000, device: str = 'cuda', seed: int = 42,
    output_dir: Optional[str] = None,
) -> Tuple[DownstreamComparisonResult, DownstreamComparisonResult, TaskComparisonSummary]:
    """
    Run full comparison between baseline and efficient model on a downstream task.
    
    Following ESM-Efficient paper methodology:
    - Both baseline and efficient use BF16 precision for fair speed/memory comparison
    - Both use LoRA fine-tuning (use_lora=True, default) for fair comparison
    - Smart checkpointing: only enabled for large models where memory is the bottleneck
    - Speedup and memory reduction reflect algorithmic improvements (FlashAttention, packing)
    
    What "Efficient" means in this benchmark:
    - FlashAttention: O(n) memory attention instead of O(n²)
    - Sequence Packing: No padding waste, consistent GPU utilization
    - LoRA: Parameter-efficient fine-tuning (~0.1% trainable params)
    - Activation Checkpointing: Trade compute for memory (for large models only)
    - BF16 Precision: 2x memory reduction vs FP32
    
    Args:
        model_alias: Model alias (e.g., 'genalm-110m', 'nt-500m')
        task: Task name ('promoter', 'enhancer', 'tf_binding', 'classification')
        num_epochs: Number of training epochs
        batch_size: Batch size for training
        learning_rate: Learning rate
        use_lora: Use LoRA adapters (default: True, same for baseline and efficient)
        lora_rank: LoRA rank (default: 16)
        use_checkpointing: Enable activation checkpointing. 'auto' uses smart checkpointing
                          (disabled for small models, enabled for large models)
        use_synthetic: Use synthetic data (default: True)
        num_samples: Number of samples (default: 2000)
        device: Device to use
        seed: Random seed
        output_dir: Output directory
    """
    if use_lora:
        training_regime = f"Parameter-efficient (Both: LoRA rank={lora_rank})"
    else:
        training_regime = "Full fine-tuning (both baseline and efficient)"
    print(f"\n{'='*70}")
    print(f"DOWNSTREAM TASK COMPARISON: {model_alias} / {task}")
    print(f"Training regime: {training_regime}")
    print(f"Methodology: ESM-Efficient paper (BF16, FlashAttention + checkpointing)")
    print(f"{'='*70}")
    
    # Load dataset
    print("\nLoading dataset...")
    if task == 'promoter':
        train_ds, val_ds, test_ds, config = load_promoter_dataset(
            use_synthetic=use_synthetic, num_samples=num_samples, seed=seed)
    elif task == 'enhancer':
        train_ds, val_ds, test_ds, config = load_enhancer_dataset(
            use_synthetic=use_synthetic, num_samples=num_samples, seed=seed)
    elif task == 'tf_binding':
        train_ds, val_ds, test_ds, config = load_tf_binding_dataset(
            use_synthetic=use_synthetic, num_samples=num_samples, seed=seed)
    elif task == 'classification':
        train_ds, val_ds, test_ds, config = load_classification_dataset(
            use_synthetic=use_synthetic, num_samples=num_samples, seed=seed)
    else:
        raise ValueError(f"Unknown task: {task}")
    
    print(f"Train: {len(train_ds)}, Val: {len(val_ds)}, Test: {len(test_ds)}")
    
    # Run baseline (use same LoRA settings as efficient for fair comparison)
    # Both use LoRA to ensure the comparison isolates efficiency techniques
    # (FlashAttention, packing, checkpointing) rather than fine-tuning method
    baseline_result = run_baseline_downstream(
        model_alias, task, train_ds, val_ds, test_ds, config,
        num_epochs, batch_size, learning_rate,
        use_head_only=False, use_lora=use_lora, lora_rank=lora_rank,
        device=device, seed=seed)
    
    # Run efficient (same LoRA settings as baseline, but with efficiency optimizations)
    efficient_result = run_efficient_downstream(
        model_alias, task, train_ds, val_ds, test_ds, config,
        num_epochs, batch_size, learning_rate, use_lora, lora_rank, use_checkpointing, device, seed)
    
    # Compute comparison summary
    def safe_diff(a, b):
        return (a - b) if a is not None and b is not None else None
    
    summary = TaskComparisonSummary(
        task=task, model_alias=model_alias,
        baseline_accuracy=baseline_result.accuracy,
        efficient_accuracy=efficient_result.accuracy,
        accuracy_diff=safe_diff(efficient_result.accuracy, baseline_result.accuracy),
        baseline_f1=baseline_result.f1_score,
        efficient_f1=efficient_result.f1_score,
        f1_diff=safe_diff(efficient_result.f1_score, baseline_result.f1_score),
        baseline_auroc=baseline_result.auroc,
        efficient_auroc=efficient_result.auroc,
        auroc_diff=safe_diff(efficient_result.auroc, baseline_result.auroc),
        baseline_training_time_s=baseline_result.training_time_s,
        efficient_training_time_s=efficient_result.training_time_s,
        training_speedup=baseline_result.training_time_s / efficient_result.training_time_s if efficient_result.training_time_s > 0 else 0.0,
        baseline_peak_memory_gb=baseline_result.peak_memory_gb,
        efficient_peak_memory_gb=efficient_result.peak_memory_gb,
        memory_reduction=baseline_result.peak_memory_gb / efficient_result.peak_memory_gb if efficient_result.peak_memory_gb > 0 else 0.0,
        baseline_trainable_params=baseline_result.trainable_params,
        efficient_trainable_params=efficient_result.trainable_params,
        param_reduction_percent=100 * (1 - efficient_result.trainable_params / baseline_result.trainable_params) if baseline_result.trainable_params > 0 else 0.0,
    )
    
    # Print summary
    print(f"\n{'='*70}")
    print("COMPARISON SUMMARY")
    print(f"{'='*70}")
    if summary.f1_diff is not None:
        print(f"F1: {summary.baseline_f1:.4f} -> {summary.efficient_f1:.4f} ({summary.f1_diff:+.4f})")
    if summary.accuracy_diff is not None:
        print(f"Accuracy: {summary.baseline_accuracy:.4f} -> {summary.efficient_accuracy:.4f}")
    print(f"Time: {summary.baseline_training_time_s:.2f}s -> {summary.efficient_training_time_s:.2f}s ({summary.training_speedup:.2f}x)")
    print(f"Memory: {summary.baseline_peak_memory_gb:.2f}GB -> {summary.efficient_peak_memory_gb:.2f}GB ({summary.memory_reduction:.2f}x)")
    print(f"Params: {summary.param_reduction_percent:.1f}% reduction")
    
    if output_dir:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        results = {'baseline': asdict(baseline_result), 'efficient': asdict(efficient_result), 'summary': asdict(summary)}
        with open(output_path / f'downstream_comparison_{model_alias}_{task}.json', 'w') as f:
            json.dump(results, f, indent=2, default=str)
        print(f"\nResults saved to: {output_path}")
    
    return baseline_result, efficient_result, summary


def run_full_downstream_comparison(
    models: List[str] = None, tasks: List[str] = None, num_epochs: int = 5,
    batch_size: int = 16, learning_rate: float = 1e-4, use_lora: bool = True,
    lora_rank: int = 16, use_checkpointing: Union[bool, str] = 'auto',
    use_synthetic: bool = True, num_samples: int = 2000, device: str = 'cuda',
    seed: int = 42, output_dir: str = 'results/downstream_comparison',
) -> Dict[str, Any]:
    """
    Run full downstream comparison across multiple models and tasks.
    
    Following ESM-Efficient paper methodology:
    - use_lora defaults to True for parameter-efficient fine-tuning (same for baseline and efficient)
    - Both baseline and efficient use BF16 precision
    - Smart checkpointing: only enabled for large models where memory is the bottleneck
    - Speedup reflects algorithmic improvements (FlashAttention, packing)
    
    Args:
        use_checkpointing: Whether to use activation checkpointing.
            - True: Always use checkpointing
            - False: Never use checkpointing  
            - 'auto': Use smart checkpointing based on model size (recommended)
    """
    if models is None:
        models = ['genalm-110m']
    if tasks is None:
        tasks = ['promoter', 'enhancer']
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    all_results = {'config': {'models': models, 'tasks': tasks, 'num_epochs': num_epochs,
                              'use_lora': use_lora, 'lora_rank': lora_rank},
                   'results': {}, 'summaries': []}
    
    for model in models:
        all_results['results'][model] = {}
        for task in tasks:
            try:
                baseline, efficient, summary = run_downstream_comparison(
                    model, task, num_epochs, batch_size, learning_rate, use_lora,
                    lora_rank, use_checkpointing, use_synthetic, num_samples, device, seed, output_dir)
                all_results['results'][model][task] = {'baseline': asdict(baseline), 'efficient': asdict(efficient)}
                all_results['summaries'].append(asdict(summary))
            except Exception as e:
                print(f"Error running {model}/{task}: {e}")
                import traceback
                traceback.print_exc()
    
    with open(output_path / 'downstream_comparison_all.json', 'w') as f:
        json.dump(all_results, f, indent=2, default=str)
    
    # Print summary table
    print(f"\n{'='*80}")
    print("DOWNSTREAM COMPARISON SUMMARY")
    print(f"{'='*80}")
    print(f"{'Model':<15} {'Task':<15} {'Base F1':<10} {'Eff F1':<10} {'Speedup':<10} {'Mem Red':<10}")
    print("-" * 80)
    for s in all_results['summaries']:
        f1_b = f"{s['baseline_f1']:.4f}" if s['baseline_f1'] else "N/A"
        f1_e = f"{s['efficient_f1']:.4f}" if s['efficient_f1'] else "N/A"
        print(f"{s['model_alias']:<15} {s['task']:<15} {f1_b:<10} {f1_e:<10} {s['training_speedup']:.2f}x      {s['memory_reduction']:.2f}x")
    
    return all_results


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description="Downstream task baseline comparison")
    parser.add_argument('--models', nargs='+', default=['genalm-110m'])
    parser.add_argument('--tasks', nargs='+', default=['promoter', 'enhancer'])
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--lora-rank', type=int, default=16)
    parser.add_argument('--no-lora', action='store_true', 
                        help='Disable LoRA (default: LoRA enabled per ESM-Efficient paper)')
    parser.add_argument('--no-checkpointing', action='store_true',
                        help='Disable activation checkpointing')
    parser.add_argument('--num-samples', type=int, default=2000)
    parser.add_argument('--output-dir', default='results/downstream_comparison')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    
    run_full_downstream_comparison(
        models=args.models, tasks=args.tasks, num_epochs=args.epochs,
        batch_size=args.batch_size, learning_rate=args.lr,
        use_lora=not args.no_lora, lora_rank=args.lora_rank,
        use_checkpointing=not args.no_checkpointing,
        use_synthetic=True, num_samples=args.num_samples,
        device=args.device, seed=args.seed, output_dir=args.output_dir)
