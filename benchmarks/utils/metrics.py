"""
Evaluation metrics for downstream task benchmarks.

This module provides metrics for:
- Binary and multi-class classification
- Multi-label classification
- Regression tasks

Metrics include:
- Accuracy, Precision, Recall, F1-score
- AU-ROC, AU-PRC
- Spearman and Pearson correlation
- MSE, MAE, R-squared
"""

from typing import Dict, List, Optional, Union, Any
from dataclasses import dataclass, asdict

import numpy as np
import torch


@dataclass
class ClassificationMetrics:
    """Metrics for classification tasks."""
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    auroc: Optional[float] = None
    auprc: Optional[float] = None
    per_class_precision: Optional[Dict[str, float]] = None
    per_class_recall: Optional[Dict[str, float]] = None
    per_class_f1: Optional[Dict[str, float]] = None


@dataclass
class RegressionMetrics:
    """Metrics for regression tasks."""
    mse: float
    rmse: float
    mae: float
    r_squared: float
    spearman_correlation: float
    pearson_correlation: float


@dataclass
class MultilabelMetrics:
    """Metrics for multi-label classification tasks."""
    micro_auroc: float
    macro_auroc: float
    micro_auprc: float
    macro_auprc: float
    micro_f1: float
    macro_f1: float
    per_label_auroc: Optional[Dict[str, float]] = None
    per_label_auprc: Optional[Dict[str, float]] = None


def to_numpy(tensor: Union[torch.Tensor, np.ndarray, List]) -> np.ndarray:
    """Convert tensor or list to numpy array."""
    if isinstance(tensor, torch.Tensor):
        return tensor.detach().cpu().numpy()
    elif isinstance(tensor, list):
        return np.array(tensor)
    return tensor


def compute_accuracy(
    y_true: Union[torch.Tensor, np.ndarray],
    y_pred: Union[torch.Tensor, np.ndarray],
) -> float:
    """
    Compute accuracy.
    
    Args:
        y_true: True labels.
        y_pred: Predicted labels.
        
    Returns:
        Accuracy score.
    """
    y_true = to_numpy(y_true)
    y_pred = to_numpy(y_pred)
    return float(np.mean(y_true == y_pred))


def compute_precision_recall_f1(
    y_true: Union[torch.Tensor, np.ndarray],
    y_pred: Union[torch.Tensor, np.ndarray],
    average: str = 'binary',
    num_classes: Optional[int] = None,
) -> Dict[str, float]:
    """
    Compute precision, recall, and F1-score.
    
    Args:
        y_true: True labels.
        y_pred: Predicted labels.
        average: Averaging method ('binary', 'micro', 'macro', 'weighted').
        num_classes: Number of classes (auto-detected if None).
        
    Returns:
        Dictionary with precision, recall, f1.
    """
    y_true = to_numpy(y_true)
    y_pred = to_numpy(y_pred)
    
    if num_classes is None:
        num_classes = max(int(y_true.max()), int(y_pred.max())) + 1
    
    if average == 'binary' or num_classes == 2:
        # Binary classification
        tp = np.sum((y_true == 1) & (y_pred == 1))
        fp = np.sum((y_true == 0) & (y_pred == 1))
        fn = np.sum((y_true == 1) & (y_pred == 0))
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        
    elif average == 'micro':
        # Micro averaging
        tp = fp = fn = 0
        for c in range(num_classes):
            tp += np.sum((y_true == c) & (y_pred == c))
            fp += np.sum((y_true != c) & (y_pred == c))
            fn += np.sum((y_true == c) & (y_pred != c))
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        
    elif average in ('macro', 'weighted'):
        # Macro/weighted averaging
        precisions = []
        recalls = []
        f1s = []
        weights = []
        
        for c in range(num_classes):
            tp = np.sum((y_true == c) & (y_pred == c))
            fp = np.sum((y_true != c) & (y_pred == c))
            fn = np.sum((y_true == c) & (y_pred != c))
            
            p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
            
            precisions.append(p)
            recalls.append(r)
            f1s.append(f)
            weights.append(np.sum(y_true == c))
        
        if average == 'weighted':
            total_weight = sum(weights)
            weights = [w / total_weight for w in weights]
            precision = sum(p * w for p, w in zip(precisions, weights))
            recall = sum(r * w for r, w in zip(recalls, weights))
            f1 = sum(f * w for f, w in zip(f1s, weights))
        else:  # macro
            precision = np.mean(precisions)
            recall = np.mean(recalls)
            f1 = np.mean(f1s)
    else:
        raise ValueError(f"Unknown average method: {average}")
    
    return {
        'precision': float(precision),
        'recall': float(recall),
        'f1': float(f1),
    }


def compute_auroc(
    y_true: Union[torch.Tensor, np.ndarray],
    y_score: Union[torch.Tensor, np.ndarray],
    average: str = 'binary',
) -> float:
    """
    Compute Area Under ROC Curve.
    
    Args:
        y_true: True binary labels.
        y_score: Prediction scores/probabilities.
        average: Averaging method for multi-class.
        
    Returns:
        AU-ROC score.
    """
    y_true = to_numpy(y_true)
    y_score = to_numpy(y_score)
    
    try:
        from sklearn.metrics import roc_auc_score
        return float(roc_auc_score(y_true, y_score, average=average if average != 'binary' else None))
    except ImportError:
        # Fallback implementation for binary classification
        if average == 'binary' or len(np.unique(y_true)) == 2:
            return _compute_auroc_binary(y_true, y_score)
        else:
            raise ImportError("sklearn required for multi-class AUROC")


def _compute_auroc_binary(
    y_true: np.ndarray,
    y_score: np.ndarray,
) -> float:
    """Compute binary AU-ROC without sklearn."""
    # Sort by score
    sorted_indices = np.argsort(y_score)[::-1]
    y_true_sorted = y_true[sorted_indices]
    
    # Compute TPR and FPR at each threshold
    n_pos = np.sum(y_true == 1)
    n_neg = np.sum(y_true == 0)
    
    if n_pos == 0 or n_neg == 0:
        return 0.5
    
    tp = 0
    fp = 0
    auc = 0.0
    prev_fpr = 0.0
    
    for label in y_true_sorted:
        if label == 1:
            tp += 1
        else:
            fp += 1
            # Add to AUC (trapezoidal rule)
            fpr = fp / n_neg
            tpr = tp / n_pos
            auc += (fpr - prev_fpr) * tpr
            prev_fpr = fpr
    
    return float(auc)


def compute_auprc(
    y_true: Union[torch.Tensor, np.ndarray],
    y_score: Union[torch.Tensor, np.ndarray],
    average: str = 'binary',
) -> float:
    """
    Compute Area Under Precision-Recall Curve.
    
    Args:
        y_true: True binary labels.
        y_score: Prediction scores/probabilities.
        average: Averaging method for multi-class.
        
    Returns:
        AU-PRC score.
    """
    y_true = to_numpy(y_true)
    y_score = to_numpy(y_score)
    
    try:
        from sklearn.metrics import average_precision_score
        return float(average_precision_score(y_true, y_score, average=average if average != 'binary' else None))
    except ImportError:
        # Fallback implementation
        if average == 'binary' or len(np.unique(y_true)) == 2:
            return _compute_auprc_binary(y_true, y_score)
        else:
            raise ImportError("sklearn required for multi-class AUPRC")


def _compute_auprc_binary(
    y_true: np.ndarray,
    y_score: np.ndarray,
) -> float:
    """Compute binary AU-PRC without sklearn."""
    # Sort by score descending
    sorted_indices = np.argsort(y_score)[::-1]
    y_true_sorted = y_true[sorted_indices]
    
    n_pos = np.sum(y_true == 1)
    if n_pos == 0:
        return 0.0
    
    tp = 0
    fp = 0
    precisions = []
    recalls = []
    
    for label in y_true_sorted:
        if label == 1:
            tp += 1
        else:
            fp += 1
        
        precision = tp / (tp + fp)
        recall = tp / n_pos
        precisions.append(precision)
        recalls.append(recall)
    
    # Compute AUC using trapezoidal rule
    auc = 0.0
    prev_recall = 0.0
    for p, r in zip(precisions, recalls):
        auc += (r - prev_recall) * p
        prev_recall = r
    
    return float(auc)


def compute_classification_metrics(
    y_true: Union[torch.Tensor, np.ndarray],
    y_pred: Union[torch.Tensor, np.ndarray],
    y_score: Optional[Union[torch.Tensor, np.ndarray]] = None,
    num_classes: Optional[int] = None,
    class_names: Optional[List[str]] = None,
) -> ClassificationMetrics:
    """
    Compute comprehensive classification metrics.
    
    Args:
        y_true: True labels.
        y_pred: Predicted labels.
        y_score: Prediction scores/probabilities (for AU-ROC/AU-PRC).
        num_classes: Number of classes.
        class_names: Names of classes.
        
    Returns:
        ClassificationMetrics with all computed metrics.
    """
    y_true = to_numpy(y_true)
    y_pred = to_numpy(y_pred)
    
    if num_classes is None:
        num_classes = max(int(y_true.max()), int(y_pred.max())) + 1
    
    # Basic metrics
    accuracy = compute_accuracy(y_true, y_pred)
    
    if num_classes == 2:
        prf = compute_precision_recall_f1(y_true, y_pred, average='binary')
    else:
        prf = compute_precision_recall_f1(y_true, y_pred, average='macro', num_classes=num_classes)
    
    # AU-ROC and AU-PRC
    auroc = None
    auprc = None
    if y_score is not None:
        y_score = to_numpy(y_score)
        try:
            if num_classes == 2:
                auroc = compute_auroc(y_true, y_score, average='binary')
                auprc = compute_auprc(y_true, y_score, average='binary')
            else:
                # For multi-class, use macro averaging
                auroc = compute_auroc(y_true, y_score, average='macro')
                auprc = compute_auprc(y_true, y_score, average='macro')
        except Exception:
            pass
    
    # Per-class metrics
    per_class_precision = {}
    per_class_recall = {}
    per_class_f1 = {}
    
    if class_names is None:
        class_names = [str(i) for i in range(num_classes)]
    
    for c in range(num_classes):
        binary_true = (y_true == c).astype(int)
        binary_pred = (y_pred == c).astype(int)
        class_prf = compute_precision_recall_f1(binary_true, binary_pred, average='binary')
        
        name = class_names[c] if c < len(class_names) else str(c)
        per_class_precision[name] = class_prf['precision']
        per_class_recall[name] = class_prf['recall']
        per_class_f1[name] = class_prf['f1']
    
    return ClassificationMetrics(
        accuracy=accuracy,
        precision=prf['precision'],
        recall=prf['recall'],
        f1_score=prf['f1'],
        auroc=auroc,
        auprc=auprc,
        per_class_precision=per_class_precision,
        per_class_recall=per_class_recall,
        per_class_f1=per_class_f1,
    )


def compute_regression_metrics(
    y_true: Union[torch.Tensor, np.ndarray],
    y_pred: Union[torch.Tensor, np.ndarray],
) -> RegressionMetrics:
    """
    Compute comprehensive regression metrics.
    
    Args:
        y_true: True values.
        y_pred: Predicted values.
        
    Returns:
        RegressionMetrics with all computed metrics.
    """
    y_true = to_numpy(y_true).flatten()
    y_pred = to_numpy(y_pred).flatten()
    
    # MSE, RMSE, MAE
    mse = float(np.mean((y_true - y_pred) ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(y_true - y_pred)))
    
    # R-squared
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r_squared = float(1 - ss_res / ss_tot) if ss_tot > 0 else 0.0
    
    # Correlations
    try:
        from scipy.stats import spearmanr, pearsonr
        spearman_corr, _ = spearmanr(y_true, y_pred)
        pearson_corr, _ = pearsonr(y_true, y_pred)
    except ImportError:
        # Fallback implementations
        spearman_corr = _compute_spearman(y_true, y_pred)
        pearson_corr = _compute_pearson(y_true, y_pred)
    
    return RegressionMetrics(
        mse=mse,
        rmse=rmse,
        mae=mae,
        r_squared=r_squared,
        spearman_correlation=float(spearman_corr),
        pearson_correlation=float(pearson_corr),
    )


def _compute_pearson(x: np.ndarray, y: np.ndarray) -> float:
    """Compute Pearson correlation without scipy."""
    x_centered = x - np.mean(x)
    y_centered = y - np.mean(y)
    
    numerator = np.sum(x_centered * y_centered)
    denominator = np.sqrt(np.sum(x_centered ** 2) * np.sum(y_centered ** 2))
    
    return numerator / denominator if denominator > 0 else 0.0


def _compute_spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Compute Spearman correlation without scipy."""
    # Convert to ranks
    x_ranks = np.argsort(np.argsort(x)).astype(float)
    y_ranks = np.argsort(np.argsort(y)).astype(float)
    
    return _compute_pearson(x_ranks, y_ranks)


def compute_multilabel_metrics(
    y_true: Union[torch.Tensor, np.ndarray],
    y_pred: Union[torch.Tensor, np.ndarray],
    y_score: Optional[Union[torch.Tensor, np.ndarray]] = None,
    label_names: Optional[List[str]] = None,
) -> MultilabelMetrics:
    """
    Compute metrics for multi-label classification.
    
    Args:
        y_true: True labels (n_samples, n_labels).
        y_pred: Predicted labels (n_samples, n_labels).
        y_score: Prediction scores (n_samples, n_labels).
        label_names: Names of labels.
        
    Returns:
        MultilabelMetrics with all computed metrics.
    """
    y_true = to_numpy(y_true)
    y_pred = to_numpy(y_pred)
    
    if y_score is not None:
        y_score = to_numpy(y_score)
    
    n_labels = y_true.shape[1]
    
    if label_names is None:
        label_names = [f"label_{i}" for i in range(n_labels)]
    
    # Per-label metrics
    per_label_auroc = {}
    per_label_auprc = {}
    aurocs = []
    auprcs = []
    
    for i in range(n_labels):
        label_true = y_true[:, i]
        label_pred = y_pred[:, i]
        label_score = y_score[:, i] if y_score is not None else None
        
        name = label_names[i] if i < len(label_names) else f"label_{i}"
        
        if label_score is not None and len(np.unique(label_true)) > 1:
            try:
                auroc = compute_auroc(label_true, label_score, average='binary')
                auprc = compute_auprc(label_true, label_score, average='binary')
                per_label_auroc[name] = auroc
                per_label_auprc[name] = auprc
                aurocs.append(auroc)
                auprcs.append(auprc)
            except Exception:
                pass
    
    # Macro averages
    macro_auroc = float(np.mean(aurocs)) if aurocs else 0.0
    macro_auprc = float(np.mean(auprcs)) if auprcs else 0.0
    
    # Micro averages (flatten everything)
    micro_auroc = 0.0
    micro_auprc = 0.0
    
    if y_score is not None:
        try:
            micro_auroc = compute_auroc(
                y_true.flatten(), y_score.flatten(), average='binary'
            )
            micro_auprc = compute_auprc(
                y_true.flatten(), y_score.flatten(), average='binary'
            )
        except Exception:
            pass
    
    # F1 scores
    # Micro F1
    tp = np.sum((y_true == 1) & (y_pred == 1))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))
    
    micro_precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    micro_recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    micro_f1 = 2 * micro_precision * micro_recall / (micro_precision + micro_recall) if (micro_precision + micro_recall) > 0 else 0.0
    
    # Macro F1
    f1s = []
    for i in range(n_labels):
        prf = compute_precision_recall_f1(y_true[:, i], y_pred[:, i], average='binary')
        f1s.append(prf['f1'])
    macro_f1 = float(np.mean(f1s))
    
    return MultilabelMetrics(
        micro_auroc=micro_auroc,
        macro_auroc=macro_auroc,
        micro_auprc=micro_auprc,
        macro_auprc=macro_auprc,
        micro_f1=float(micro_f1),
        macro_f1=macro_f1,
        per_label_auroc=per_label_auroc,
        per_label_auprc=per_label_auprc,
    )


def compute_confusion_matrix(
    y_true: Union[torch.Tensor, np.ndarray],
    y_pred: Union[torch.Tensor, np.ndarray],
    num_classes: Optional[int] = None,
) -> np.ndarray:
    """
    Compute confusion matrix.
    
    Args:
        y_true: True labels.
        y_pred: Predicted labels.
        num_classes: Number of classes.
        
    Returns:
        Confusion matrix of shape (num_classes, num_classes).
    """
    y_true = to_numpy(y_true)
    y_pred = to_numpy(y_pred)
    
    if num_classes is None:
        num_classes = max(int(y_true.max()), int(y_pred.max())) + 1
    
    cm = np.zeros((num_classes, num_classes), dtype=int)
    
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1
    
    return cm


def format_metrics(metrics: Union[ClassificationMetrics, RegressionMetrics, MultilabelMetrics]) -> str:
    """
    Format metrics as a string for display.
    
    Args:
        metrics: Metrics object.
        
    Returns:
        Formatted string representation.
    """
    lines = []
    
    if isinstance(metrics, ClassificationMetrics):
        lines.append("Classification Metrics:")
        lines.append(f"  Accuracy:  {metrics.accuracy:.4f}")
        lines.append(f"  Precision: {metrics.precision:.4f}")
        lines.append(f"  Recall:    {metrics.recall:.4f}")
        lines.append(f"  F1-Score:  {metrics.f1_score:.4f}")
        if metrics.auroc is not None:
            lines.append(f"  AU-ROC:    {metrics.auroc:.4f}")
        if metrics.auprc is not None:
            lines.append(f"  AU-PRC:    {metrics.auprc:.4f}")
    
    elif isinstance(metrics, RegressionMetrics):
        lines.append("Regression Metrics:")
        lines.append(f"  MSE:      {metrics.mse:.6f}")
        lines.append(f"  RMSE:     {metrics.rmse:.6f}")
        lines.append(f"  MAE:      {metrics.mae:.6f}")
        lines.append(f"  R²:       {metrics.r_squared:.4f}")
        lines.append(f"  Spearman: {metrics.spearman_correlation:.4f}")
        lines.append(f"  Pearson:  {metrics.pearson_correlation:.4f}")
    
    elif isinstance(metrics, MultilabelMetrics):
        lines.append("Multi-label Metrics:")
        lines.append(f"  Micro AU-ROC: {metrics.micro_auroc:.4f}")
        lines.append(f"  Macro AU-ROC: {metrics.macro_auroc:.4f}")
        lines.append(f"  Micro AU-PRC: {metrics.micro_auprc:.4f}")
        lines.append(f"  Macro AU-PRC: {metrics.macro_auprc:.4f}")
        lines.append(f"  Micro F1:     {metrics.micro_f1:.4f}")
        lines.append(f"  Macro F1:     {metrics.macro_f1:.4f}")
    
    return '\n'.join(lines)


# =============================================================================
# Convenience functions for benchmarking
# =============================================================================

def compute_binary_metrics(
    y_true: Union[torch.Tensor, np.ndarray],
    y_pred: Union[torch.Tensor, np.ndarray],
    y_score: Optional[Union[torch.Tensor, np.ndarray]] = None,
) -> Dict[str, float]:
    """
    Compute binary classification metrics as a simple dictionary.
    
    Convenience function for benchmarking scripts.
    
    Args:
        y_true: True labels.
        y_pred: Predicted labels.
        y_score: Prediction scores/probabilities for positive class.
        
    Returns:
        Dictionary with accuracy, f1, auroc, auprc.
    """
    y_true = to_numpy(y_true)
    y_pred = to_numpy(y_pred)
    
    # Accuracy
    accuracy = compute_accuracy(y_true, y_pred)
    
    # Precision, Recall, F1
    prf = compute_precision_recall_f1(y_true, y_pred, average='binary')
    
    result = {
        'accuracy': accuracy,
        'precision': prf['precision'],
        'recall': prf['recall'],
        'f1': prf['f1'],
    }
    
    # AUROC and AUPRC if scores provided
    if y_score is not None:
        y_score = to_numpy(y_score)
        try:
            result['auroc'] = compute_auroc(y_true, y_score, average='binary')
            result['auprc'] = compute_auprc(y_true, y_score, average='binary')
        except Exception:
            pass
    
    return result


def compute_multiclass_metrics(
    y_true: Union[torch.Tensor, np.ndarray],
    y_pred: Union[torch.Tensor, np.ndarray],
    y_score: Optional[Union[torch.Tensor, np.ndarray]] = None,
    average: str = 'macro',
) -> Dict[str, float]:
    """
    Compute multi-class classification metrics as a simple dictionary.
    
    Convenience function for benchmarking scripts.
    
    Args:
        y_true: True labels.
        y_pred: Predicted labels.
        y_score: Prediction probabilities (n_samples, n_classes).
        average: Averaging method ('macro', 'micro', 'weighted').
        
    Returns:
        Dictionary with accuracy, f1, and optionally auroc.
    """
    y_true = to_numpy(y_true)
    y_pred = to_numpy(y_pred)
    
    num_classes = max(int(y_true.max()), int(y_pred.max())) + 1
    
    # Accuracy
    accuracy = compute_accuracy(y_true, y_pred)
    
    # Precision, Recall, F1 with macro averaging
    prf = compute_precision_recall_f1(y_true, y_pred, average=average, num_classes=num_classes)
    
    result = {
        'accuracy': accuracy,
        'precision': prf['precision'],
        'recall': prf['recall'],
        'f1': prf['f1'],
    }
    
    # AUROC if scores provided (one-vs-rest)
    if y_score is not None:
        y_score = to_numpy(y_score)
        try:
            from sklearn.metrics import roc_auc_score
            result['auroc'] = float(roc_auc_score(
                y_true, y_score, multi_class='ovr', average=average
            ))
        except Exception:
            pass
    
    return result
