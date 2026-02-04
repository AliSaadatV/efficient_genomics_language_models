"""
Sequence Classification benchmark for Efficient GENA-LM.

This module implements multi-class classification for DNA sequences.
Uses LoRA fine-tuning for parameter-efficient training.

Metrics:
- Accuracy
- Per-class Precision, Recall, F1-score
- Confusion matrix
- Macro/Micro averaged metrics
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

from benchmarks.utils.data_loading import load_classification_dataset, DNADataset
from benchmarks.utils.metrics import (
    compute_classification_metrics,
    compute_confusion_matrix,
    ClassificationMetrics,
    format_metrics,
)
from benchmarks.utils.heads import SequenceClassificationModel

# Backward compatibility alias
SequenceClassifier = SequenceClassificationModel


def make_collate_fn(use_nt: bool = False):
    """Create a collate function for the appropriate tokenizer."""
    def collate_fn(batch: List[Tuple[str, int]]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Collate function for DataLoader."""
        sequences, labels = zip(*batch)
        if use_nt:
            tokens, attention_mask = tokenize_nt(list(sequences))
        else:
            tokens, attention_mask = tokenize(list(sequences))
        labels = torch.tensor(labels, dtype=torch.long)
        return tokens, attention_mask, labels
    return collate_fn


def train_epoch(
    model: SequenceClassifier,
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
    model: SequenceClassifier,
    dataloader: DataLoader,
    device: torch.device,
    num_classes: int,
    class_names: Optional[List[str]] = None,
) -> Tuple[ClassificationMetrics, float, np.ndarray]:
    """
    Evaluate model on a dataset.
    
    Returns:
        Tuple of (metrics, loss, confusion_matrix).
    """
    model.eval()
    
    all_preds = []
    all_labels = []
    all_probs = []
    total_loss = 0
    num_batches = 0
    
    criterion = nn.CrossEntropyLoss()
    
    with torch.no_grad():
        for tokens, attention_mask, labels in dataloader:
            tokens = tokens.to(device)
            attention_mask = attention_mask.to(device)
            labels = labels.to(device)
            
            logits = model(tokens, attention_mask=attention_mask)
            loss = criterion(logits, labels)
            
            probs = F.softmax(logits, dim=-1)
            preds = torch.argmax(logits, dim=-1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.append(probs.float().cpu().numpy())
            
            total_loss += loss.item()
            num_batches += 1
    
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.concatenate(all_probs, axis=0)
    
    # Compute metrics
    metrics = compute_classification_metrics(
        y_true=all_labels,
        y_pred=all_preds,
        y_score=all_probs,
        num_classes=num_classes,
        class_names=class_names,
    )
    
    # Compute confusion matrix
    cm = compute_confusion_matrix(all_labels, all_preds, num_classes)
    
    return metrics, total_loss / num_batches, cm


def run_classification_benchmark(
    model_name: str = 'AIRI-Institute/gena-lm-bert-base-t2t-multi',
    data_dir: str = 'data/classification',
    output_dir: Optional[str] = None,
    device: str = 'cuda',
    num_epochs: int = 5,
    batch_size: int = 16,
    learning_rate: float = 1e-4,
    lora_rank: int = 16,
    num_classes: int = 4,
    use_synthetic: bool = True,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Run sequence classification benchmark.
    
    Args:
        model_name: HuggingFace model name.
        data_dir: Directory containing data.
        output_dir: Directory to save results.
        device: Device to use.
        num_epochs: Number of training epochs.
        batch_size: Batch size.
        learning_rate: Learning rate.
        lora_rank: LoRA rank.
        num_classes: Number of classes.
        use_synthetic: Use synthetic data if real data unavailable.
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
    print("Sequence Classification Benchmark")
    print("=" * 60)
    print(f"Device: {device}")
    print(f"LoRA rank: {lora_rank}")
    print(f"Batch size: {batch_size}")
    print(f"Epochs: {num_epochs}")
    print(f"Number of classes: {num_classes}")
    
    # Load data
    print("\nLoading data...")
    train_dataset, val_dataset, test_dataset, config = load_classification_dataset(
        data_dir=data_dir,
        use_synthetic=use_synthetic,
        num_classes=num_classes,
        seed=seed,
    )
    
    print(f"Train samples: {len(train_dataset)}")
    print(f"Val samples: {len(val_dataset)}")
    print(f"Test samples: {len(test_dataset)}")
    print(f"Classes: {config.class_names}")
    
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
    
    # Create classifier
    classifier = SequenceClassifier(
        encoder=base_model,
        hidden_size=base_model.hidden_size,
        num_classes=config.num_classes,
    ).to(device=device, dtype=torch.bfloat16)
    
    # Count parameters
    total_params = sum(p.numel() for p in classifier.parameters())
    trainable_params = sum(p.numel() for p in classifier.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"Trainable %: {100 * trainable_params / total_params:.2f}%")
    
    # Optimizer and criterion
    optimizer = torch.optim.AdamW(
        classifier.parameters(),
        lr=learning_rate,
        weight_decay=0.01,
    )
    criterion = nn.CrossEntropyLoss()
    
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
        },
        'training_history': [],
    }
    
    best_val_acc = 0
    best_epoch = 0
    
    start_time = time.time()
    
    for epoch in range(num_epochs):
        train_loss = train_epoch(classifier, train_loader, optimizer, criterion, device)
        val_metrics, val_loss, val_cm = evaluate(
            classifier, val_loader, device, config.num_classes, config.class_names
        )
        
        results['training_history'].append({
            'epoch': epoch + 1,
            'train_loss': train_loss,
            'val_loss': val_loss,
            'val_metrics': asdict(val_metrics),
        })
        
        print(f"Epoch {epoch + 1}/{num_epochs}")
        print(f"  Train Loss: {train_loss:.4f}")
        print(f"  Val Loss: {val_loss:.4f}")
        print(f"  Val Accuracy: {val_metrics.accuracy:.4f}")
        print(f"  Val Macro F1: {val_metrics.f1_score:.4f}")
        
        if val_metrics.accuracy > best_val_acc:
            best_val_acc = val_metrics.accuracy
            best_epoch = epoch + 1
    
    training_time = time.time() - start_time
    results['training_time_seconds'] = training_time
    print(f"\nTraining completed in {training_time:.1f} seconds")
    print(f"Best validation accuracy: {best_val_acc:.4f} (epoch {best_epoch})")
    
    # Final evaluation on test set
    print("\nEvaluating on test set...")
    test_metrics, test_loss, test_cm = evaluate(
        classifier, test_loader, device, config.num_classes, config.class_names
    )
    
    results['test_metrics'] = asdict(test_metrics)
    results['test_loss'] = test_loss
    results['confusion_matrix'] = test_cm.tolist()
    
    print("\nTest Results:")
    print(format_metrics(test_metrics))
    
    # Print confusion matrix
    print("\nConfusion Matrix:")
    print("Predicted ->")
    header = "True ↓  " + " ".join([f"{name[:6]:>7}" for name in config.class_names])
    print(header)
    for i, row in enumerate(test_cm):
        row_str = f"{config.class_names[i][:6]:>6}  " + " ".join([f"{val:>7}" for val in row])
        print(row_str)
    
    # Per-class metrics
    if test_metrics.per_class_f1:
        print("\nPer-class F1 scores:")
        for class_name, f1 in test_metrics.per_class_f1.items():
            print(f"  {class_name}: {f1:.4f}")
    
    # Save results
    if output_dir:
        json_path = output_path / 'classification.json'
        with open(json_path, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to {json_path}")
        
        # Save model
        model_path = output_path / 'sequence_classifier_lora.safetensors'
        base_model.save_lora(str(model_path))
        print(f"LoRA weights saved to {model_path}")
    
    print("\n" + "=" * 60)
    print("Sequence classification benchmark completed!")
    
    return results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Run sequence classification benchmark")
    parser.add_argument("--model", default="AIRI-Institute/gena-lm-bert-base-t2t-multi",
                        help="Model name or path")
    parser.add_argument("--data-dir", default="data/classification",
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
    parser.add_argument("--num-classes", type=int, default=4,
                        help="Number of classes")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    
    args = parser.parse_args()
    
    run_classification_benchmark(
        model_name=args.model,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        device=args.device,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        lora_rank=args.lora_rank,
        num_classes=args.num_classes,
        seed=args.seed,
    )
