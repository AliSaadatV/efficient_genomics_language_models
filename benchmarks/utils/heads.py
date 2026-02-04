"""
Shared classification heads for downstream benchmarks.

This module provides reusable classification head implementations that can be used
across different downstream tasks (promoter, enhancer, TF binding, etc.).

Classification Head Types:
- ClassificationHead: Generic head for binary/multiclass/multilabel classification
- SimpleClassificationHead: Single linear layer (e.g., for DeepSea's many outputs)
"""

from typing import Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


class ClassificationHead(nn.Module):
    """
    Generic classification head for DNA sequence tasks.
    
    Supports:
    - Binary classification (num_classes=2, use softmax)
    - Multiclass classification (num_classes>2, use softmax)
    - Multilabel classification (multilabel=True, use sigmoid)
    
    Architecture: Linear → ReLU → Dropout → Linear
    
    Args:
        hidden_size: Input dimension from the encoder.
        num_classes: Number of output classes/labels.
        dropout: Dropout probability.
        multilabel: If True, use sigmoid for independent binary predictions.
    """
    
    def __init__(
        self,
        hidden_size: int,
        num_classes: int,
        dropout: float = 0.1,
        multilabel: bool = False,
    ):
        super().__init__()
        
        self.hidden_size = hidden_size
        self.num_classes = num_classes
        self.multilabel = multilabel
        
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, num_classes),
        )
    
    def forward(self, pooled_output: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            pooled_output: Pooled representation from encoder (batch_size, hidden_size).
            
        Returns:
            Logits of shape (batch_size, num_classes).
        """
        return self.classifier(pooled_output)
    
    def predict(
        self,
        pooled_output: torch.Tensor,
        threshold: float = 0.5,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Predict class labels and probabilities.
        
        Args:
            pooled_output: Pooled representation from encoder.
            threshold: Threshold for multilabel prediction.
            
        Returns:
            Tuple of (predictions, probabilities).
        """
        logits = self.forward(pooled_output)
        
        if self.multilabel:
            probs = torch.sigmoid(logits)
            preds = (probs > threshold).long()
        else:
            probs = F.softmax(logits, dim=-1)
            preds = torch.argmax(logits, dim=-1)
        
        return preds, probs


class SimpleClassificationHead(nn.Module):
    """
    Simple classification head with single linear layer.
    
    Used for tasks with many output classes where a hidden layer
    would add too many parameters (e.g., DeepSea with 919 outputs).
    
    Architecture: Dropout → Linear
    
    Args:
        hidden_size: Input dimension from the encoder.
        num_classes: Number of output classes/labels.
        dropout: Dropout probability.
        multilabel: If True, use sigmoid for independent binary predictions.
    """
    
    def __init__(
        self,
        hidden_size: int,
        num_classes: int,
        dropout: float = 0.1,
        multilabel: bool = True,
    ):
        super().__init__()
        
        self.hidden_size = hidden_size
        self.num_classes = num_classes
        self.multilabel = multilabel
        
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, num_classes),
        )
    
    def forward(self, pooled_output: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            pooled_output: Pooled representation from encoder (batch_size, hidden_size).
            
        Returns:
            Logits of shape (batch_size, num_classes).
        """
        return self.classifier(pooled_output)
    
    def predict(
        self,
        pooled_output: torch.Tensor,
        threshold: float = 0.5,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Predict class labels and probabilities.
        
        Args:
            pooled_output: Pooled representation from encoder.
            threshold: Threshold for multilabel prediction.
            
        Returns:
            Tuple of (predictions, probabilities).
        """
        logits = self.forward(pooled_output)
        
        if self.multilabel:
            probs = torch.sigmoid(logits)
            preds = (probs > threshold).long()
        else:
            probs = F.softmax(logits, dim=-1)
            preds = torch.argmax(logits, dim=-1)
        
        return preds, probs


class SequenceClassificationModel(nn.Module):
    """
    Complete sequence classification model combining encoder and head.
    
    This is a convenience class that wraps an encoder (EfficientGENALM/EfficientNT)
    with a classification head. Use this when you want a simple unified model.
    
    Args:
        encoder: Pre-trained encoder model (EfficientGENALM or EfficientNT).
        hidden_size: Hidden dimension (should match encoder).
        num_classes: Number of output classes.
        dropout: Dropout probability.
        multilabel: If True, use sigmoid for independent binary predictions.
        simple_head: If True, use SimpleClassificationHead instead of ClassificationHead.
    """
    
    def __init__(
        self,
        encoder: nn.Module,
        hidden_size: int,
        num_classes: int,
        dropout: float = 0.1,
        multilabel: bool = False,
        simple_head: bool = False,
    ):
        super().__init__()
        
        self.encoder = encoder
        self.num_classes = num_classes
        self.multilabel = multilabel
        
        head_class = SimpleClassificationHead if simple_head else ClassificationHead
        self.head = head_class(
            hidden_size=hidden_size,
            num_classes=num_classes,
            dropout=dropout,
            multilabel=multilabel,
        )
    
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            input_ids: Token IDs (batch_size, seq_len).
            attention_mask: Attention mask.
            
        Returns:
            Logits of shape (batch_size, num_classes).
        """
        pooled = self.encoder.get_pooled_output(
            input_ids, attention_mask=attention_mask
        )
        return self.head(pooled)
    
    def predict(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        threshold: float = 0.5,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Predict class labels and probabilities.
        
        Args:
            input_ids: Token IDs.
            attention_mask: Attention mask.
            threshold: Threshold for multilabel prediction.
            
        Returns:
            Tuple of (predictions, probabilities).
        """
        pooled = self.encoder.get_pooled_output(
            input_ids, attention_mask=attention_mask
        )
        return self.head.predict(pooled, threshold=threshold)
