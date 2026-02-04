"""
Transcription Factor Binding Prediction benchmark for Efficient GENA-LM.

This module implements multi-label classification to predict which TFs bind to a sequence.
Uses LoRA fine-tuning for parameter-efficient training.

Metrics:
- Per-TF: AU-ROC, AU-PRC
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

from benchmarks.utils.data_loading import load_tf_binding_dataset, DNADataset
from benchmarks.utils.metrics import (
    compute_multilabel_metrics,
    MultilabelMetrics,
    format_metrics,
)
from benchmarks.utils.heads import SequenceClassificationModel


def TFBindingPredictor(
    encoder=None,
    model=None,  # Backward compatibility
    hidden_size: int = 768,
    num_tfs: int = 5,
    num_classes: int = None,  # Alternative to num_tfs
    dropout: float = 0.1,
) -> SequenceClassificationModel:
    """
    Factory function for TF Binding prediction model (multilabel classification).
    
    Args:
        encoder: Pre-trained encoder model.
        model: Deprecated, use encoder instead.
        hidden_size: Hidden dimension.
        num_tfs: Number of transcription factors (output labels).
        num_classes: Alternative to num_tfs for consistency.
        dropout: Dropout probability.
        
    Returns:
        SequenceClassificationModel configured for multilabel classification.
    """
    # Backward compatibility: accept 'model' or 'encoder'
    enc = encoder if encoder is not None else model
    # Accept either num_tfs or num_classes
    n_classes = num_classes if num_classes is not None else num_tfs
    
    return SequenceClassificationModel(
        encoder=enc,
        hidden_size=hidden_size,
        num_classes=n_classes,
        dropout=dropout,
        multilabel=True,
    )


def make_collate_fn(use_nt: bool = False):
    """Create a collate function for the appropriate tokenizer."""
    def collate_fn(batch: List[Tuple[str, List[int]]]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Collate function for DataLoader."""
        sequences, labels = zip(*batch)
        if use_nt:
            tokens, attention_mask = tokenize_nt(list(sequences))
        else:
            tokens, attention_mask = tokenize(list(sequences))
        labels = torch.tensor(labels, dtype=torch.float32)
        return tokens, attention_mask, labels
    return collate_fn


def train_epoch(
    model: TFBindingPredictor,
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
    model: TFBindingPredictor,
    dataloader: DataLoader,
    device: torch.device,
    label_names: Optional[List[str]] = None,
) -> Tuple[MultilabelMetrics, float]:
    """
    Evaluate model on a dataset.
    
    Returns:
        Tuple of (metrics, loss).
    """
    model.eval()
    
    all_preds = []
    all_labels = []
    all_probs = []
    total_loss = 0
    num_batches = 0
    
    criterion = nn.BCEWithLogitsLoss()
    
    with torch.no_grad():
        for tokens, attention_mask, labels in dataloader:
            tokens = tokens.to(device)
            attention_mask = attention_mask.to(device)
            labels = labels.to(device)
            
            logits = model(tokens, attention_mask=attention_mask)
            loss = criterion(logits, labels)
            
            probs = torch.sigmoid(logits)
            preds = (probs > 0.5).long()
            
            all_preds.append(preds.cpu().numpy())
            all_labels.append(labels.cpu().numpy())
            all_probs.append(probs.float().cpu().numpy())
            
            total_loss += loss.item()
            num_batches += 1
    
    all_preds = np.concatenate(all_preds, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)
    all_probs = np.concatenate(all_probs, axis=0)
    
    metrics = compute_multilabel_metrics(
        y_true=all_labels,
        y_pred=all_preds,
        y_score=all_probs,
        label_names=label_names,
    )
    
    return metrics, total_loss / num_batches


def run_tf_binding_benchmark(
    model_name: str = 'AIRI-Institute/gena-lm-bert-base-t2t-multi',
    data_dir: str = 'data/tf_binding',
    output_dir: Optional[str] = None,
    device: str = 'cuda',
    num_epochs: int = 5,
    batch_size: int = 16,
    learning_rate: float = 1e-4,
    lora_rank: int = 16,
    num_tfs: int = 5,
    use_synthetic: bool = True,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Run TF binding prediction benchmark.
    
    Args:
        model_name: HuggingFace model name.
        data_dir: Directory containing data.
        output_dir: Directory to save results.
        device: Device to use.
        num_epochs: Number of training epochs.
        batch_size: Batch size.
        learning_rate: Learning rate.
        lora_rank: LoRA rank.
        num_tfs: Number of transcription factors.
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
    print("Transcription Factor Binding Prediction Benchmark")
    print("=" * 60)
    print(f"Device: {device}")
    print(f"LoRA rank: {lora_rank}")
    print(f"Batch size: {batch_size}")
    print(f"Epochs: {num_epochs}")
    print(f"Number of TFs: {num_tfs}")
    
    # Load data
    print("\nLoading data...")
    train_dataset, val_dataset, test_dataset, config = load_tf_binding_dataset(
        data_dir=data_dir,
        use_synthetic=use_synthetic,
        num_tfs=num_tfs,
        seed=seed,
    )
    
    print(f"Train samples: {len(train_dataset)}")
    print(f"Val samples: {len(val_dataset)}")
    print(f"Test samples: {len(test_dataset)}")
    print(f"TF labels: {config.class_names}")
    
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
    predictor = TFBindingPredictor(
        encoder=base_model,
        hidden_size=base_model.hidden_size,
        num_tfs=config.num_classes,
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
    criterion = nn.BCEWithLogitsLoss()
    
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
    
    best_val_auroc = 0
    best_epoch = 0
    
    start_time = time.time()
    
    for epoch in range(num_epochs):
        train_loss = train_epoch(predictor, train_loader, optimizer, criterion, device)
        val_metrics, val_loss = evaluate(
            predictor, val_loader, device, label_names=config.class_names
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
        print(f"  Val Macro AU-ROC: {val_metrics.macro_auroc:.4f}")
        print(f"  Val Macro AU-PRC: {val_metrics.macro_auprc:.4f}")
        print(f"  Val Macro F1: {val_metrics.macro_f1:.4f}")
        
        if val_metrics.macro_auroc > best_val_auroc:
            best_val_auroc = val_metrics.macro_auroc
            best_epoch = epoch + 1
    
    training_time = time.time() - start_time
    results['training_time_seconds'] = training_time
    print(f"\nTraining completed in {training_time:.1f} seconds")
    print(f"Best validation AU-ROC: {best_val_auroc:.4f} (epoch {best_epoch})")
    
    # Final evaluation on test set
    print("\nEvaluating on test set...")
    test_metrics, test_loss = evaluate(
        predictor, test_loader, device, label_names=config.class_names
    )
    
    results['test_metrics'] = asdict(test_metrics)
    results['test_loss'] = test_loss
    
    print("\nTest Results:")
    print(format_metrics(test_metrics))
    
    # Per-TF results
    if test_metrics.per_label_auroc:
        print("\nPer-TF AU-ROC:")
        for tf, auroc in test_metrics.per_label_auroc.items():
            print(f"  {tf}: {auroc:.4f}")
    
    # Save results
    if output_dir:
        json_path = output_path / 'tf_binding.json'
        with open(json_path, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to {json_path}")
        
        # Save model
        model_path = output_path / 'tf_binding_predictor_lora.safetensors'
        base_model.save_lora(str(model_path))
        print(f"LoRA weights saved to {model_path}")
    
    print("\n" + "=" * 60)
    print("TF binding prediction benchmark completed!")
    
    return results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Run TF binding prediction benchmark")
    parser.add_argument("--model", default="AIRI-Institute/gena-lm-bert-base-t2t-multi",
                        help="Model name or path")
    parser.add_argument("--data-dir", default="data/tf_binding",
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
    parser.add_argument("--num-tfs", type=int, default=5,
                        help="Number of transcription factors")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    
    args = parser.parse_args()
    
    run_tf_binding_benchmark(
        model_name=args.model,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        device=args.device,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        lora_rank=args.lora_rank,
        num_tfs=args.num_tfs,
        seed=args.seed,
    )
