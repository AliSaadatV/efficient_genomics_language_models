"""
Pooling strategies for sequence representations.

This module provides various pooling methods to aggregate token-level
representations into sequence-level embeddings:
- CLSPooling: Extract [CLS] token representation
- MeanPooling: Average over sequence tokens
- AttentionPooling: Learnable attention-weighted pooling

These pooling strategies are useful for classification and regression tasks
where a single embedding per sequence is needed.
"""

from typing import Optional, Tuple, Union

import torch
from torch import nn, Tensor
import torch.nn.functional as F


class CLSPooling(nn.Module):
    """
    Extract [CLS] token (first token) representation.
    
    This is the standard pooling strategy for BERT-style models.
    Assumes the first token of each sequence is a special [CLS] token
    that aggregates sequence-level information during pre-training.
    
    Args:
        hidden_size: Model hidden dimension (optional, for compatibility).
        
    Example:
        >>> pooler = CLSPooling()
        >>> # Padded input: (batch_size, seq_len, hidden_size)
        >>> embeddings = torch.randn(4, 512, 768)
        >>> pooled = pooler(embeddings)  # (4, 768)
        >>> 
        >>> # Unpadded input with cu_seqlens
        >>> packed = torch.randn(2000, 768)  # Total tokens
        >>> cu_seqlens = torch.tensor([0, 500, 1200, 1700, 2000])
        >>> pooled = pooler(packed, cu_seqlens=cu_seqlens)  # (4, 768)
    """
    
    def __init__(self, hidden_size: Optional[int] = None):
        super().__init__()
        self.hidden_size = hidden_size
    
    def forward(
        self,
        hidden_states: Tensor,
        attention_mask: Optional[Tensor] = None,
        cu_seqlens: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Extract [CLS] token representations.
        
        Args:
            hidden_states: Token representations.
                - Padded: (batch_size, seq_len, hidden_size)
                - Unpadded: (total_tokens, hidden_size)
            attention_mask: Attention mask for padded input (unused, for compatibility).
            cu_seqlens: Cumulative sequence lengths for unpadded input.
            
        Returns:
            Pooled representations of shape (batch_size, hidden_size).
        """
        if cu_seqlens is not None:
            # Unpadded input: extract first token of each sequence
            batch_size = cu_seqlens.shape[0] - 1
            cls_indices = cu_seqlens[:-1]  # Start indices of each sequence
            return hidden_states[cls_indices]
        else:
            # Padded input: take first token
            return hidden_states[:, 0]
    
    def extra_repr(self) -> str:
        return f"hidden_size={self.hidden_size}"


class MeanPooling(nn.Module):
    """
    Average pooling over sequence tokens.
    
    Computes the mean of all non-padding token representations.
    This is often more robust than [CLS] pooling, especially for
    models that weren't specifically pre-trained with [CLS] objectives.
    
    Args:
        hidden_size: Model hidden dimension (optional, for compatibility).
        
    Example:
        >>> pooler = MeanPooling()
        >>> embeddings = torch.randn(4, 512, 768)
        >>> attention_mask = torch.ones(4, 512)
        >>> attention_mask[0, 100:] = 0  # Sequence 0 has length 100
        >>> pooled = pooler(embeddings, attention_mask=attention_mask)
    """
    
    def __init__(self, hidden_size: Optional[int] = None):
        super().__init__()
        self.hidden_size = hidden_size
    
    def forward(
        self,
        hidden_states: Tensor,
        attention_mask: Optional[Tensor] = None,
        cu_seqlens: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Compute mean over sequence tokens.
        
        Args:
            hidden_states: Token representations.
                - Padded: (batch_size, seq_len, hidden_size)
                - Unpadded: (total_tokens, hidden_size)
            attention_mask: Attention mask (1 for valid, 0 for padding).
                Required for padded input.
            cu_seqlens: Cumulative sequence lengths for unpadded input.
            
        Returns:
            Pooled representations of shape (batch_size, hidden_size).
        """
        if cu_seqlens is not None:
            # Unpadded input
            batch_size = cu_seqlens.shape[0] - 1
            device = hidden_states.device
            hidden_size = hidden_states.shape[-1]
            
            pooled = torch.zeros(batch_size, hidden_size, device=device, dtype=hidden_states.dtype)
            
            for i in range(batch_size):
                start = cu_seqlens[i].item()
                end = cu_seqlens[i + 1].item()
                if end > start:
                    pooled[i] = hidden_states[start:end].mean(dim=0)
            
            return pooled
        else:
            # Padded input
            if attention_mask is None:
                # No mask - average all tokens
                return hidden_states.mean(dim=1)
            
            # Expand mask to hidden dimension
            mask = attention_mask.unsqueeze(-1).float()  # (batch, seq, 1)
            
            # Masked mean
            masked_sum = (hidden_states * mask).sum(dim=1)
            mask_sum = mask.sum(dim=1).clamp(min=1e-9)
            
            return masked_sum / mask_sum
    
    def extra_repr(self) -> str:
        return f"hidden_size={self.hidden_size}"


class AttentionPooling(nn.Module):
    """
    Learnable attention-weighted pooling.
    
    Uses a learned attention mechanism to weight token contributions
    to the final sequence representation. This allows the model to
    learn which positions are most important for the downstream task.
    
    The attention score for each token is computed as:
        a_i = softmax(W @ h_i + b)
        pooled = sum(a_i * h_i)
    
    This implements the attention pooling from the ESME paper (Equation 7).
    
    Args:
        hidden_size: Model hidden dimension.
        num_heads: Number of attention heads for multi-head variant.
        dropout: Dropout probability on attention weights.
        
    Example:
        >>> pooler = AttentionPooling(hidden_size=768)
        >>> embeddings = torch.randn(4, 512, 768)
        >>> attention_mask = torch.ones(4, 512)
        >>> pooled = pooler(embeddings, attention_mask=attention_mask)
    """
    
    def __init__(
        self,
        hidden_size: int,
        num_heads: int = 1,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        
        # Attention query (learned)
        self.query = nn.Linear(hidden_size, num_heads, bias=True)
        
        # Optional projection for multi-head
        if num_heads > 1:
            self.projection = nn.Linear(hidden_size * num_heads, hidden_size)
        else:
            self.projection = None
        
        self.dropout = nn.Dropout(dropout) if dropout > 0 else None
        
        # Initialize with small values
        nn.init.xavier_uniform_(self.query.weight)
        nn.init.zeros_(self.query.bias)
    
    def forward(
        self,
        hidden_states: Tensor,
        attention_mask: Optional[Tensor] = None,
        cu_seqlens: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Compute attention-weighted pooling.
        
        Args:
            hidden_states: Token representations.
                - Padded: (batch_size, seq_len, hidden_size)
                - Unpadded: (total_tokens, hidden_size)
            attention_mask: Attention mask (1 for valid, 0 for padding).
            cu_seqlens: Cumulative sequence lengths for unpadded input.
            
        Returns:
            Pooled representations of shape (batch_size, hidden_size).
        """
        if cu_seqlens is not None:
            # Unpadded input
            return self._forward_unpadded(hidden_states, cu_seqlens)
        else:
            # Padded input
            return self._forward_padded(hidden_states, attention_mask)
    
    def _forward_padded(
        self,
        hidden_states: Tensor,
        attention_mask: Optional[Tensor],
    ) -> Tensor:
        """Forward for padded input."""
        batch_size, seq_len, _ = hidden_states.shape
        
        # Compute attention scores: (batch, seq, num_heads)
        attn_scores = self.query(hidden_states)
        
        # Apply mask (set padding to -inf before softmax)
        if attention_mask is not None:
            mask = attention_mask.unsqueeze(-1)  # (batch, seq, 1)
            attn_scores = attn_scores.masked_fill(mask == 0, float('-inf'))
        
        # Softmax over sequence dimension
        attn_weights = F.softmax(attn_scores, dim=1)  # (batch, seq, num_heads)
        
        if self.dropout is not None:
            attn_weights = self.dropout(attn_weights)
        
        # Handle -inf from empty sequences (all padding)
        attn_weights = torch.nan_to_num(attn_weights, nan=0.0)
        
        if self.num_heads == 1:
            # Single head: weighted average
            pooled = (attn_weights * hidden_states).sum(dim=1)
        else:
            # Multi-head: compute weighted sum per head, then project
            # attn_weights: (batch, seq, heads), hidden: (batch, seq, hidden)
            # Compute per-head weighted sum
            multi_head_pooled = []
            for h in range(self.num_heads):
                weights_h = attn_weights[:, :, h:h+1]  # (batch, seq, 1)
                pooled_h = (weights_h * hidden_states).sum(dim=1)  # (batch, hidden)
                multi_head_pooled.append(pooled_h)
            
            # Concatenate and project
            pooled = torch.cat(multi_head_pooled, dim=-1)  # (batch, hidden * heads)
            pooled = self.projection(pooled)  # (batch, hidden)
        
        return pooled
    
    def _forward_unpadded(
        self,
        hidden_states: Tensor,
        cu_seqlens: Tensor,
    ) -> Tensor:
        """Forward for unpadded (packed) input."""
        batch_size = cu_seqlens.shape[0] - 1
        device = hidden_states.device
        hidden_size = hidden_states.shape[-1]
        
        pooled = torch.zeros(batch_size, hidden_size, device=device, dtype=hidden_states.dtype)
        
        for i in range(batch_size):
            start = cu_seqlens[i].item()
            end = cu_seqlens[i + 1].item()
            
            if end <= start:
                continue
            
            seq_hidden = hidden_states[start:end]  # (seq_len, hidden)
            
            # Compute attention scores
            attn_scores = self.query(seq_hidden)  # (seq_len, num_heads)
            attn_weights = F.softmax(attn_scores, dim=0)  # (seq_len, num_heads)
            
            if self.dropout is not None and self.training:
                attn_weights = self.dropout(attn_weights)
            
            if self.num_heads == 1:
                pooled[i] = (attn_weights * seq_hidden).sum(dim=0)
            else:
                multi_head_pooled = []
                for h in range(self.num_heads):
                    weights_h = attn_weights[:, h:h+1]
                    pooled_h = (weights_h * seq_hidden).sum(dim=0)
                    multi_head_pooled.append(pooled_h)
                
                pooled_cat = torch.cat(multi_head_pooled, dim=-1)
                pooled[i] = self.projection(pooled_cat)
        
        return pooled
    
    def extra_repr(self) -> str:
        return f"hidden_size={self.hidden_size}, num_heads={self.num_heads}"


class MaxPooling(nn.Module):
    """
    Max pooling over sequence tokens.
    
    Takes the element-wise maximum across all tokens.
    Can be useful for tasks where specific features at any position
    are important (e.g., detecting presence of motifs).
    
    Args:
        hidden_size: Model hidden dimension (optional).
    """
    
    def __init__(self, hidden_size: Optional[int] = None):
        super().__init__()
        self.hidden_size = hidden_size
    
    def forward(
        self,
        hidden_states: Tensor,
        attention_mask: Optional[Tensor] = None,
        cu_seqlens: Optional[Tensor] = None,
    ) -> Tensor:
        """Compute max pooling."""
        if cu_seqlens is not None:
            # Unpadded input
            batch_size = cu_seqlens.shape[0] - 1
            device = hidden_states.device
            hidden_size = hidden_states.shape[-1]
            
            pooled = torch.zeros(batch_size, hidden_size, device=device, dtype=hidden_states.dtype)
            
            for i in range(batch_size):
                start = cu_seqlens[i].item()
                end = cu_seqlens[i + 1].item()
                if end > start:
                    pooled[i] = hidden_states[start:end].max(dim=0)[0]
            
            return pooled
        else:
            # Padded input
            if attention_mask is None:
                return hidden_states.max(dim=1)[0]
            
            # Mask out padding with large negative value
            mask = attention_mask.unsqueeze(-1).float()
            masked = hidden_states.masked_fill(mask == 0, float('-inf'))
            return masked.max(dim=1)[0]


class WeightedLayerPooling(nn.Module):
    """
    Learnable weighted combination of hidden layers.
    
    Combines representations from multiple transformer layers using
    learned weights. This can capture information at different
    levels of abstraction.
    
    This is similar to the approach used in ELMo and some BERT variants.
    
    Args:
        num_layers: Number of layers to combine.
        layer_weights_init: Initial weights (default: uniform).
        
    Example:
        >>> pooler = WeightedLayerPooling(num_layers=12)
        >>> # all_hidden_states: list of 12 tensors, each (batch, seq, hidden)
        >>> combined = pooler(all_hidden_states)
    """
    
    def __init__(
        self,
        num_layers: int,
        layer_weights_init: Optional[Tensor] = None,
    ):
        super().__init__()
        self.num_layers = num_layers
        
        if layer_weights_init is None:
            # Uniform initialization
            layer_weights_init = torch.ones(num_layers) / num_layers
        
        self.layer_weights = nn.Parameter(layer_weights_init)
    
    def forward(
        self,
        all_hidden_states: Tuple[Tensor, ...],
    ) -> Tensor:
        """
        Combine hidden states from multiple layers.
        
        Args:
            all_hidden_states: Tuple of tensors, one per layer.
                Each tensor has shape (batch, seq, hidden) or (total_tokens, hidden).
            
        Returns:
            Weighted combination with same shape as input tensors.
        """
        # Normalize weights
        weights = F.softmax(self.layer_weights, dim=0)
        
        # Stack and compute weighted sum
        stacked = torch.stack(all_hidden_states[:self.num_layers], dim=0)
        # stacked: (num_layers, batch, seq, hidden) or (num_layers, total, hidden)
        
        # Expand weights for broadcasting
        weight_shape = [self.num_layers] + [1] * (stacked.dim() - 1)
        weights = weights.view(*weight_shape)
        
        return (weights * stacked).sum(dim=0)


def get_pooling(
    pooling_type: str,
    hidden_size: int,
    **kwargs
) -> nn.Module:
    """
    Factory function to create a pooling module.
    
    Args:
        pooling_type: Type of pooling ('cls', 'mean', 'attention', 'max').
        hidden_size: Model hidden dimension.
        **kwargs: Additional arguments for specific pooling types.
        
    Returns:
        Pooling module.
        
    Example:
        >>> pooler = get_pooling('attention', hidden_size=768, num_heads=4)
    """
    pooling_type = pooling_type.lower()
    
    if pooling_type == 'cls':
        return CLSPooling(hidden_size)
    elif pooling_type == 'mean':
        return MeanPooling(hidden_size)
    elif pooling_type == 'attention':
        return AttentionPooling(hidden_size, **kwargs)
    elif pooling_type == 'max':
        return MaxPooling(hidden_size)
    else:
        raise ValueError(
            f"Unknown pooling type: {pooling_type}. "
            f"Supported: 'cls', 'mean', 'attention', 'max'"
        )
