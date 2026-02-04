"""
SpliceAI splice site prediction benchmark for Efficient GENA-LM.

This module implements multi-class classification to predict splice donor and
acceptor sites from DNA sequences. Based on the SpliceAI benchmark from GENA-LM.

Task: 3-class classification (neither, acceptor, donor)
Metric: PR AUC (Precision-Recall Area Under Curve)

Reference:
- Jaganathan et al., "Predicting Splicing from Primary Sequence with Deep Learning", Cell 2019
- GENA-LM: https://github.com/AIRI-Institute/GENA_LM/tree/main/downstream_tasks/SpliceAI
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

from benchmarks.utils.data_loading import load_spliceai_dataset, DNADataset
from benchmarks.utils.metrics import (
    compute_classification_metrics,
    ClassificationMetrics,
    format_metrics,
)
from benchmarks.utils.heads import SequenceClassificationModel

# Backward compatibility alias
SpliceAIPredictor = SequenceClassificationModel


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
    model: SpliceAIPredictor,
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
    model: SpliceAIPredictor,
    dataloader: DataLoader,
    device: torch.device,
    num_classes: int = 3,
) -> Tuple[ClassificationMetrics, float]:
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
            all_probs.extend(probs.float().cpu().numpy())
            
            total_loss += loss.item()
            num_batches += 1
    
    # Convert to arrays
    all_probs = np.array(all_probs)
    all_labels = np.array(all_labels)
    all_preds = np.array(all_preds)
    
    metrics = compute_classification_metrics(
        y_true=all_labels,
        y_pred=all_preds,
        y_score=all_probs,
        num_classes=num_classes,
        class_names=["neither", "acceptor", "donor"],
    )
    
    return metrics, total_loss / num_batches


def run_spliceai_benchmark(
    model_name: str = 'AIRI-Institute/gena-lm-bert-base-t2t-multi',
    data_dir: str = 'data/spliceai',
    output_dir: Optional[str] = None,
    device: str = 'cuda',
    num_epochs: int = 5,
    batch_size: int = 8,
    learning_rate: float = 1e-4,
    lora_rank: int = 16,
    use_synthetic: bool = True,
    seq_length: int = 5000,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Run SpliceAI splice site prediction benchmark.
    
    Args:
        model_name: HuggingFace model name.
        data_dir: Directory containing data.
        output_dir: Directory to save results.
        device: Device to use.
        num_epochs: Number of training epochs.
        batch_size: Batch size (smaller due to longer sequences).
        learning_rate: Learning rate.
        lora_rank: LoRA rank.
        use_synthetic: Use synthetic data if real data unavailable.
        seq_length: Sequence length for synthetic data.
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
    print("SpliceAI Splice Site Prediction Benchmark")
    print("=" * 60)
    print(f"Device: {device}")
    print(f"LoRA rank: {lora_rank}")
    print(f"Batch size: {batch_size}")
    print(f"Epochs: {num_epochs}")
    print(f"Sequence length: {seq_length}")
    
    # Load data
    print("\nLoading data...")
    train_dataset, val_dataset, test_dataset, config = load_spliceai_dataset(
        data_dir=data_dir,
        use_synthetic=use_synthetic,
        seq_length=seq_length,
        seed=seed,
    )
    
    print(f"Train samples: {len(train_dataset)}")
    print(f"Val samples: {len(val_dataset)}")
    print(f"Test samples: {len(test_dataset)}")
    print(f"Task: {config.task_type} ({config.num_classes} classes)")
    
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
    predictor = SpliceAIPredictor(
        encoder=base_model,
        hidden_size=base_model.hidden_size,
        num_classes=config.num_classes,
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
            'seq_length': seq_length,
        },
        'training_history': [],
    }
    
    best_val_auprc = 0
    best_epoch = 0
    
    start_time = time.time()
    
    for epoch in range(num_epochs):
        train_loss = train_epoch(predictor, train_loader, optimizer, criterion, device)
        val_metrics, val_loss = evaluate(
            predictor, val_loader, device, num_classes=config.num_classes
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
        print(f"  Val F1: {val_metrics.f1_score:.4f}")
        if val_metrics.auprc:
            print(f"  Val PR AUC: {val_metrics.auprc:.4f}")
            if val_metrics.auprc > best_val_auprc:
                best_val_auprc = val_metrics.auprc
                best_epoch = epoch + 1
        elif val_metrics.f1_score > best_val_auprc:
            best_val_auprc = val_metrics.f1_score
            best_epoch = epoch + 1
    
    training_time = time.time() - start_time
    results['training_time_seconds'] = training_time
    print(f"\nTraining completed in {training_time:.1f} seconds")
    print(f"Best validation metric: {best_val_auprc:.4f} (epoch {best_epoch})")
    
    # Final evaluation on test set
    print("\nEvaluating on test set...")
    test_metrics, test_loss = evaluate(
        predictor, test_loader, device, num_classes=config.num_classes
    )
    
    results['test_metrics'] = asdict(test_metrics)
    results['test_loss'] = test_loss
    
    print("\nTest Results:")
    print(format_metrics(test_metrics))
    
    # Save results
    if output_dir:
        json_path = output_path / 'spliceai.json'
        with open(json_path, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to {json_path}")
        
        # Save model
        model_path = output_path / 'spliceai_predictor_lora.safetensors'
        base_model.save_lora(str(model_path))
        print(f"LoRA weights saved to {model_path}")
    
    print("\n" + "=" * 60)
    print("SpliceAI prediction benchmark completed!")
    
    return results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Run SpliceAI splice site prediction benchmark")
    parser.add_argument("--model", default="AIRI-Institute/gena-lm-bert-base-t2t-multi",
                        help="Model name or path")
    parser.add_argument("--data-dir", default="data/spliceai",
                        help="Data directory")
    parser.add_argument("--output-dir", default="results/downstream",
                        help="Output directory")
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"],
                        help="Device to use")
    parser.add_argument("--epochs", type=int, default=5,
                        help="Number of epochs")
    parser.add_argument("--batch-size", type=int, default=8,
                        help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-4,
                        help="Learning rate")
    parser.add_argument("--lora-rank", type=int, default=16,
                        help="LoRA rank")
    parser.add_argument("--seq-length", type=int, default=5000,
                        help="Sequence length for synthetic data")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    
    args = parser.parse_args()
    
    run_spliceai_benchmark(
        model_name=args.model,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        device=args.device,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        lora_rank=args.lora_rank,
        seq_length=args.seq_length,
        seed=args.seed,
    )
