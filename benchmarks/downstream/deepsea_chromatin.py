"""
DeepSea chromatin profiling benchmark for Efficient GENA-LM.

This module implements multi-label classification to predict 919 chromatin features
from 1000bp DNA sequences. Based on the DeepSea benchmark from GENA-LM.

Task: Multi-label classification (919 binary targets)
  - DNase I-hypersensitive sites: 125 features
  - Transcription factors: 690 features
  - Histone marks: 104 features

Metric: AU-ROC (Area Under ROC Curve)

Reference:
- Zhou & Troyanskaya, "Predicting effects of noncoding variants with deep learning-based sequence model", Nature Methods 2015
- GENA-LM: https://github.com/AIRI-Institute/GENA_LM/tree/main/downstream_tasks/DeepSea
"""

import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm

# Note: Install package with `pip install -e .` from repo root
from efficient_glm import EfficientGENALM, EfficientNT, tokenize, tokenize_nt, is_nt_model

from benchmarks.utils.data_loading import load_deepsea_dataset, DNADataset
from benchmarks.utils.metrics import (
    compute_classification_metrics,
    ClassificationMetrics,
    format_metrics,
)
from benchmarks.utils.heads import SequenceClassificationModel


def DeepSeaPredictor(
    encoder=None,
    model=None,  # Backward compatibility
    hidden_size: int = 768,
    num_targets: int = 919,
    num_classes: int = None,  # Alternative to num_targets
    dropout: float = 0.1,
    pos_weight: float = 8.0,  # Not used in model, only for loss function
) -> SequenceClassificationModel:
    """
    Factory function for DeepSea chromatin profiling model (multilabel, simple head).
    
    Following BigBird paper approach: use a single linear layer with num_targets outputs.
    
    Args:
        encoder: Pre-trained encoder model.
        model: Deprecated, use encoder instead.
        hidden_size: Hidden dimension.
        num_targets: Number of target features (919 for full DeepSea).
        num_classes: Alternative to num_targets for consistency.
        dropout: Dropout probability.
        pos_weight: Weight for positive class (passed to loss function, not used in model).
        
    Returns:
        SequenceClassificationModel configured for multilabel classification with simple head.
    """
    # Backward compatibility: accept 'model' or 'encoder'
    enc = encoder if encoder is not None else model
    # Accept either num_targets or num_classes
    n_classes = num_classes if num_classes is not None else num_targets
    
    predictor = SequenceClassificationModel(
        encoder=enc,
        hidden_size=hidden_size,
        num_classes=n_classes,
        dropout=dropout,
        multilabel=True,
        simple_head=True,  # DeepSea uses simpler head (just Dropout -> Linear)
    )
    # Store pos_weight for loss function (backward compatibility)
    predictor.pos_weight = pos_weight
    return predictor


def make_collate_fn(use_nt: bool = False):
    """Create a collate function for the appropriate tokenizer."""
    def collate_fn(batch: List[Tuple[str, List[int]]]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Collate function for DataLoader."""
        sequences, labels = zip(*batch)
        
        if use_nt:
            tokens, attention_mask = tokenize_nt(list(sequences))
        else:
            tokens, attention_mask = tokenize(list(sequences))
        labels = torch.tensor(labels, dtype=torch.float)  # Float for BCE loss
        
        return tokens, attention_mask, labels
    return collate_fn


def train_epoch(
    model: DeepSeaPredictor,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    """Train for one epoch."""
    model.train()
    total_loss = 0
    num_batches = 0
    
    for tokens, attention_mask, labels in tqdm(dataloader, desc="Training", leave=False):
        tokens = tokens.to(device)
        attention_mask = attention_mask.to(device)
        labels = labels.to(device)
        
        optimizer.zero_grad()
        
        logits = model(tokens, attention_mask=attention_mask)
        loss = criterion(logits, labels)
        
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        num_batches += 1
    
    return total_loss / num_batches


def evaluate(
    model: DeepSeaPredictor,
    dataloader: DataLoader,
    device: torch.device,
    num_targets: int,
    threshold: float = 0.5,
) -> Tuple[Dict[str, float], float]:
    """
    Evaluate model on a dataset.
    
    For multi-label classification, we compute:
    - Macro-averaged AU-ROC
    - Macro-averaged AU-PRC
    - Per-target AU-ROC (optional)
    
    Returns:
        Tuple of (metrics_dict, loss).
    """
    model.eval()
    
    all_preds = []
    all_labels = []
    all_probs = []
    total_loss = 0
    num_batches = 0
    
    # Use BCEWithLogitsLoss for numerical stability
    criterion = nn.BCEWithLogitsLoss()
    
    with torch.no_grad():
        for tokens, attention_mask, labels in dataloader:
            tokens = tokens.to(device)
            attention_mask = attention_mask.to(device)
            labels = labels.to(device)
            
            logits = model(tokens, attention_mask=attention_mask)
            loss = criterion(logits, labels)
            
            probs = torch.sigmoid(logits)
            preds = (probs > threshold).long()
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.float().cpu().numpy())
            
            total_loss += loss.item()
            num_batches += 1
    
    # Convert to arrays
    all_probs = np.array(all_probs)
    all_labels = np.array(all_labels)
    all_preds = np.array(all_preds)
    
    # Compute metrics
    from sklearn.metrics import (
        roc_auc_score,
        average_precision_score,
        f1_score,
        accuracy_score,
    )
    
    metrics = {}
    
    # Compute per-target metrics and then macro-average
    try:
        # Only compute for targets with both positive and negative examples
        valid_targets = []
        aurocs = []
        auprcs = []
        
        for i in range(num_targets):
            if len(np.unique(all_labels[:, i])) > 1:
                valid_targets.append(i)
                aurocs.append(roc_auc_score(all_labels[:, i], all_probs[:, i]))
                auprcs.append(average_precision_score(all_labels[:, i], all_probs[:, i]))
        
        if aurocs:
            metrics['auroc_macro'] = np.mean(aurocs)
            metrics['auprc_macro'] = np.mean(auprcs)
            metrics['num_valid_targets'] = len(valid_targets)
    except Exception as e:
        print(f"Warning: Could not compute AU-ROC/AU-PRC: {e}")
        metrics['auroc_macro'] = None
        metrics['auprc_macro'] = None
    
    # Compute overall accuracy and F1
    metrics['accuracy'] = accuracy_score(all_labels.flatten(), all_preds.flatten())
    metrics['f1_micro'] = f1_score(all_labels, all_preds, average='micro', zero_division=0)
    metrics['f1_macro'] = f1_score(all_labels, all_preds, average='macro', zero_division=0)
    
    # Compute positive rate
    metrics['positive_rate'] = np.mean(all_labels)
    metrics['predicted_positive_rate'] = np.mean(all_preds)
    
    return metrics, total_loss / num_batches


def run_deepsea_benchmark(
    model_name: str = 'AIRI-Institute/gena-lm-bert-base-t2t-multi',
    data_dir: str = 'data/deepsea',
    output_dir: Optional[str] = None,
    device: str = 'cuda',
    num_epochs: int = 5,
    batch_size: int = 16,
    learning_rate: float = 1e-4,
    lora_rank: int = 16,
    use_synthetic: bool = True,
    num_targets: int = 100,  # Use smaller number for synthetic
    seq_length: int = 1000,
    pos_weight: float = 8.0,  # Weight for positive class (imbalanced data)
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Run DeepSea chromatin profiling benchmark.
    
    Args:
        model_name: HuggingFace model name.
        data_dir: Directory containing data.
        output_dir: Directory to save results.
        device: Device to use.
        num_epochs: Number of training epochs.
        batch_size: Batch size.
        learning_rate: Learning rate.
        lora_rank: LoRA rank.
        use_synthetic: Use synthetic data if real data unavailable.
        num_targets: Number of targets (919 for full DeepSea, smaller for synthetic).
        seq_length: Sequence length (1000bp for DeepSea).
        pos_weight: Weight for positive class in loss.
        seed: Random seed.
        
    Returns:
        Dictionary with benchmark results.
    """
    if output_dir:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
    
    # Set seed
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    # Check device
    if device == 'cuda' and not torch.cuda.is_available():
        print("CUDA not available, falling back to CPU")
        device = 'cpu'
    
    device = torch.device(device)
    
    print("=" * 60)
    print("DeepSea Chromatin Profiling Benchmark")
    print("=" * 60)
    print(f"Device: {device}")
    print(f"LoRA rank: {lora_rank}")
    print(f"Batch size: {batch_size}")
    print(f"Epochs: {num_epochs}")
    print(f"Sequence length: {seq_length}")
    print(f"Positive weight: {pos_weight}")
    
    # Load data
    print("\nLoading data...")
    train_dataset, val_dataset, test_dataset, config = load_deepsea_dataset(
        data_dir=data_dir,
        use_synthetic=use_synthetic,
        num_targets=num_targets,
        seq_length=seq_length,
        seed=seed,
    )
    
    actual_num_targets = config.num_classes
    
    print(f"Train samples: {len(train_dataset)}")
    print(f"Val samples: {len(val_dataset)}")
    print(f"Test samples: {len(test_dataset)}")
    print(f"Task: {config.task_type} ({actual_num_targets} targets)")
    
    # Determine model type for tokenization
    use_nt = is_nt_model(model_name)
    collate_fn = make_collate_fn(use_nt=use_nt)
    
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn
    )
    
    # Load model
    print("\nLoading model...")
    if use_nt:
        base_model = EfficientNT.from_pretrained(
            model_name,
            device=device,
            dtype=torch.bfloat16,
            checkpointing=True,
        )
    else:
        base_model = EfficientGENALM.from_pretrained(
            model_name,
            device=device,
            dtype=torch.bfloat16,  # FlashAttention requires fp16/bf16; bf16 has better stability
            checkpointing=True,
        )
    
    # Add LoRA
    print(f"Adding LoRA adapters (rank={lora_rank})...")
    base_model.add_lora(
        rank=lora_rank,
        layers=('query', 'key', 'value'),
    )
    
    # Create predictor
    predictor = DeepSeaPredictor(
        encoder=base_model,
        hidden_size=base_model.hidden_size,
        num_targets=actual_num_targets,
        pos_weight=pos_weight,
    ).to(device=device, dtype=torch.bfloat16)
    
    # Count parameters
    total_params = sum(p.numel() for p in predictor.parameters())
    trainable_params = sum(p.numel() for p in predictor.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"Trainable %: {100 * trainable_params / total_params:.2f}%")
    
    # Optimizer and criterion
    optimizer = torch.optim.AdamW(
        predictor.parameters(),
        lr=learning_rate,
        weight_decay=0.01,
    )
    
    # Use pos_weight for imbalanced data
    # Following BigBird paper: "we upweighted loss function for positive examples by factor of 8"
    pos_weight_tensor = torch.tensor([pos_weight] * actual_num_targets, dtype=torch.bfloat16, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)
    
    # Training
    print("\nTraining...")
    print("-" * 40)
    
    results = {
        'model_name': model_name,
        'config': asdict(config),
        'hyperparameters': {
            'num_epochs': num_epochs,
            'batch_size': batch_size,
            'learning_rate': learning_rate,
            'lora_rank': lora_rank,
            'seq_length': seq_length,
            'num_targets': actual_num_targets,
            'pos_weight': pos_weight,
        },
        'training_history': [],
    }
    
    best_val_auroc = 0
    best_epoch = 0
    
    start_time = time.time()
    
    for epoch in range(num_epochs):
        train_loss = train_epoch(predictor, train_loader, optimizer, criterion, device)
        val_metrics, val_loss = evaluate(
            predictor, val_loader, device, num_targets=actual_num_targets
        )
        
        results['training_history'].append({
            'epoch': epoch + 1,
            'train_loss': train_loss,
            'val_loss': val_loss,
            'val_metrics': val_metrics,
        })
        
        print(f"Epoch {epoch + 1}/{num_epochs}")
        print(f"  Train Loss: {train_loss:.4f}")
        print(f"  Val Loss: {val_loss:.4f}")
        print(f"  Val Accuracy: {val_metrics['accuracy']:.4f}")
        print(f"  Val F1 (micro): {val_metrics['f1_micro']:.4f}")
        if val_metrics.get('auroc_macro'):
            print(f"  Val AU-ROC (macro): {val_metrics['auroc_macro']:.4f}")
            if val_metrics['auroc_macro'] > best_val_auroc:
                best_val_auroc = val_metrics['auroc_macro']
                best_epoch = epoch + 1
        elif val_metrics['f1_micro'] > best_val_auroc:
            best_val_auroc = val_metrics['f1_micro']
            best_epoch = epoch + 1
    
    training_time = time.time() - start_time
    results['training_time_seconds'] = training_time
    print(f"\nTraining completed in {training_time:.1f} seconds")
    print(f"Best validation metric: {best_val_auroc:.4f} (epoch {best_epoch})")
    
    # Final evaluation on test set
    print("\nEvaluating on test set...")
    test_metrics, test_loss = evaluate(
        predictor, test_loader, device, num_targets=actual_num_targets
    )
    
    results['test_metrics'] = test_metrics
    results['test_loss'] = test_loss
    
    print("\nTest Results:")
    print(f"  Accuracy: {test_metrics['accuracy']:.4f}")
    print(f"  F1 (micro): {test_metrics['f1_micro']:.4f}")
    print(f"  F1 (macro): {test_metrics['f1_macro']:.4f}")
    if test_metrics.get('auroc_macro'):
        print(f"  AU-ROC (macro): {test_metrics['auroc_macro']:.4f}")
    if test_metrics.get('auprc_macro'):
        print(f"  AU-PRC (macro): {test_metrics['auprc_macro']:.4f}")
    print(f"  Positive rate (actual): {test_metrics['positive_rate']:.4f}")
    print(f"  Positive rate (predicted): {test_metrics['predicted_positive_rate']:.4f}")
    
    # Save results
    if output_dir:
        json_path = output_path / 'deepsea_chromatin.json'
        with open(json_path, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to {json_path}")
        
        # Save model
        model_path = output_path / 'deepsea_predictor_lora.safetensors'
        base_model.save_lora(str(model_path))
        print(f"LoRA weights saved to {model_path}")
    
    print("\n" + "=" * 60)
    print("DeepSea chromatin profiling benchmark completed!")
    
    return results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Run DeepSea chromatin profiling benchmark")
    parser.add_argument("--model", default="AIRI-Institute/gena-lm-bert-base-t2t-multi",
                        help="Model name or path")
    parser.add_argument("--data-dir", default="data/deepsea",
                        help="Data directory")
    parser.add_argument("--output-dir", default="results/downstream",
                        help="Output directory")
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"],
                        help="Device to use")
    parser.add_argument("--epochs", type=int, default=5,
                        help="Number of epochs")
    parser.add_argument("--batch-size", type=int, default=16,
                        help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-4,
                        help="Learning rate")
    parser.add_argument("--lora-rank", type=int, default=16,
                        help="LoRA rank")
    parser.add_argument("--num-targets", type=int, default=100,
                        help="Number of targets (919 for full DeepSea)")
    parser.add_argument("--seq-length", type=int, default=1000,
                        help="Sequence length")
    parser.add_argument("--pos-weight", type=float, default=8.0,
                        help="Positive class weight for imbalanced data")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    
    args = parser.parse_args()
    
    run_deepsea_benchmark(
        model_name=args.model,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        device=args.device,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        lora_rank=args.lora_rank,
        num_targets=args.num_targets,
        seq_length=args.seq_length,
        pos_weight=args.pos_weight,
        seed=args.seed,
    )
