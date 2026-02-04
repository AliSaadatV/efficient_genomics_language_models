"""
Shared training utilities for downstream benchmarks.

This module provides reusable training and evaluation functions that can be used
across different downstream tasks (promoter, enhancer, TF binding, etc.).

Training Modes:
- Classification: Binary/multiclass using CrossEntropyLoss + softmax
- Multilabel: Independent binary predictions using BCEWithLogitsLoss + sigmoid
"""

from typing import Callable, Dict, List, Optional, Tuple, Union, Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm

from .metrics import (
    compute_classification_metrics,
    compute_multilabel_metrics,
    ClassificationMetrics,
    MultilabelMetrics,
)


def train_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    show_progress: bool = True,
) -> float:
    """
    Train model for one epoch.
    
    Args:
        model: The model to train.
        dataloader: Training data loader (yields tokens, attention_mask, labels).
        optimizer: Optimizer.
        criterion: Loss function.
        device: Device for computation.
        show_progress: Whether to show progress bar.
        
    Returns:
        Average loss over the epoch.
    """
    model.train()
    total_loss = 0.0
    num_batches = 0
    
    iterator = tqdm(dataloader, desc="Training", leave=False) if show_progress else dataloader
    
    for tokens, attention_mask, labels in iterator:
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
    
    return total_loss / max(num_batches, 1)


def evaluate_classification(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    num_classes: int = 2,
    class_names: Optional[List[str]] = None,
    show_progress: bool = False,
) -> Tuple[ClassificationMetrics, float]:
    """
    Evaluate model on a classification dataset.
    
    Args:
        model: The model to evaluate.
        dataloader: Evaluation data loader.
        device: Device for computation.
        num_classes: Number of classes.
        class_names: Optional names for classes.
        show_progress: Whether to show progress bar.
        
    Returns:
        Tuple of (metrics, average_loss).
    """
    model.eval()
    
    all_preds = []
    all_labels = []
    all_probs = []
    total_loss = 0.0
    num_batches = 0
    
    criterion = nn.CrossEntropyLoss()
    
    iterator = tqdm(dataloader, desc="Evaluating", leave=False) if show_progress else dataloader
    
    with torch.no_grad():
        for tokens, attention_mask, labels in iterator:
            tokens = tokens.to(device)
            attention_mask = attention_mask.to(device)
            labels = labels.to(device)
            
            logits = model(tokens, attention_mask=attention_mask)
            loss = criterion(logits, labels)
            
            probs = F.softmax(logits, dim=-1)
            preds = torch.argmax(logits, dim=-1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
            # For binary classification, store prob of positive class
            # For multiclass, store full probability distribution
            if num_classes == 2:
                all_probs.extend(probs[:, 1].float().cpu().numpy())
            else:
                all_probs.extend(probs.float().cpu().numpy())
            
            total_loss += loss.item()
            num_batches += 1
    
    # Convert to numpy arrays
    y_true = np.array(all_labels)
    y_pred = np.array(all_preds)
    y_score = np.array(all_probs)
    
    metrics = compute_classification_metrics(
        y_true=y_true,
        y_pred=y_pred,
        y_score=y_score,
        num_classes=num_classes,
        class_names=class_names,
    )
    
    return metrics, total_loss / max(num_batches, 1)


def evaluate_multilabel(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    threshold: float = 0.5,
    label_names: Optional[List[str]] = None,
    show_progress: bool = False,
) -> Tuple[MultilabelMetrics, float]:
    """
    Evaluate model on a multilabel classification dataset.
    
    Args:
        model: The model to evaluate.
        dataloader: Evaluation data loader.
        device: Device for computation.
        threshold: Threshold for binary prediction.
        label_names: Optional names for labels.
        show_progress: Whether to show progress bar.
        
    Returns:
        Tuple of (metrics, average_loss).
    """
    model.eval()
    
    all_preds = []
    all_labels = []
    all_probs = []
    total_loss = 0.0
    num_batches = 0
    
    criterion = nn.BCEWithLogitsLoss()
    
    iterator = tqdm(dataloader, desc="Evaluating", leave=False) if show_progress else dataloader
    
    with torch.no_grad():
        for tokens, attention_mask, labels in iterator:
            tokens = tokens.to(device)
            attention_mask = attention_mask.to(device)
            labels = labels.to(device)
            
            logits = model(tokens, attention_mask=attention_mask)
            loss = criterion(logits, labels)
            
            probs = torch.sigmoid(logits)
            preds = (probs > threshold).long()
            
            all_preds.append(preds.cpu().numpy())
            all_labels.append(labels.cpu().numpy())
            all_probs.append(probs.float().cpu().numpy())
            
            total_loss += loss.item()
            num_batches += 1
    
    # Concatenate batches
    y_true = np.concatenate(all_labels, axis=0)
    y_pred = np.concatenate(all_preds, axis=0)
    y_score = np.concatenate(all_probs, axis=0)
    
    metrics = compute_multilabel_metrics(
        y_true=y_true,
        y_pred=y_pred,
        y_score=y_score,
        label_names=label_names,
    )
    
    return metrics, total_loss / max(num_batches, 1)


def run_training_loop(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    num_epochs: int,
    multilabel: bool = False,
    num_classes: int = 2,
    class_names: Optional[List[str]] = None,
    label_names: Optional[List[str]] = None,
    early_stopping_patience: Optional[int] = None,
    metric_for_best: str = "f1_score",
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Run a complete training loop with validation.
    
    Args:
        model: The model to train.
        train_loader: Training data loader.
        val_loader: Validation data loader.
        optimizer: Optimizer.
        criterion: Loss function.
        device: Device for computation.
        num_epochs: Number of training epochs.
        multilabel: Whether this is a multilabel classification task.
        num_classes: Number of classes (for classification tasks).
        class_names: Optional names for classes.
        label_names: Optional names for labels (multilabel).
        early_stopping_patience: Stop if no improvement for this many epochs.
        metric_for_best: Metric to use for selecting best model.
        verbose: Whether to print progress.
        
    Returns:
        Dictionary with training history and best metrics.
    """
    training_history = []
    best_metric = 0.0
    best_epoch = 0
    patience_counter = 0
    
    # Choose evaluation function based on task type
    if multilabel:
        evaluate_fn = lambda m, dl, d: evaluate_multilabel(m, dl, d, label_names=label_names)
    else:
        evaluate_fn = lambda m, dl, d: evaluate_classification(
            m, dl, d, num_classes=num_classes, class_names=class_names
        )
    
    for epoch in range(num_epochs):
        # Train
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
        
        # Validate
        val_metrics, val_loss = evaluate_fn(model, val_loader, device)
        
        # Get metric value for comparison
        current_metric = getattr(val_metrics, metric_for_best, 0.0)
        if current_metric is None:
            current_metric = val_metrics.accuracy if hasattr(val_metrics, 'accuracy') else 0.0
        
        # Track history
        history_entry = {
            'epoch': epoch + 1,
            'train_loss': train_loss,
            'val_loss': val_loss,
        }
        
        # Add metrics to history
        if hasattr(val_metrics, '__dict__'):
            for k, v in val_metrics.__dict__.items():
                if v is not None and not k.startswith('_'):
                    history_entry[f'val_{k}'] = v
        
        training_history.append(history_entry)
        
        # Print progress
        if verbose:
            print(f"Epoch {epoch + 1}/{num_epochs}")
            print(f"  Train Loss: {train_loss:.4f}")
            print(f"  Val Loss: {val_loss:.4f}")
            if hasattr(val_metrics, 'accuracy'):
                print(f"  Val Accuracy: {val_metrics.accuracy:.4f}")
            if hasattr(val_metrics, 'f1_score') and val_metrics.f1_score is not None:
                print(f"  Val F1: {val_metrics.f1_score:.4f}")
            if hasattr(val_metrics, 'auroc') and val_metrics.auroc is not None:
                print(f"  Val AU-ROC: {val_metrics.auroc:.4f}")
            if hasattr(val_metrics, 'macro_auroc') and val_metrics.macro_auroc is not None:
                print(f"  Val Macro AU-ROC: {val_metrics.macro_auroc:.4f}")
        
        # Track best model
        if current_metric > best_metric:
            best_metric = current_metric
            best_epoch = epoch + 1
            patience_counter = 0
        else:
            patience_counter += 1
        
        # Early stopping
        if early_stopping_patience and patience_counter >= early_stopping_patience:
            if verbose:
                print(f"Early stopping at epoch {epoch + 1}")
            break
    
    return {
        'training_history': training_history,
        'best_epoch': best_epoch,
        'best_metric': best_metric,
        'metric_name': metric_for_best,
    }
