"""
FlashAttention-based transformer layers for Efficient GENA-LM.

Replaces standard O(n²) attention with FlashAttention for:
- O(n) memory usage
- 3-16x faster inference
- Support for variable-length sequences via Partition-Attention
"""

from typing import Optional, Tuple, List

import torch
from torch import nn, Tensor
import torch.nn.functional as F

try:
    from flash_attn import flash_attn_varlen_func
    from flash_attn.bert_padding import pad_input, unpad_input
    FLASH_ATTN_AVAILABLE = True
except ImportError:
    FLASH_ATTN_AVAILABLE = False
    flash_attn_varlen_func = None
    pad_input = None
    unpad_input = None

from einops import rearrange

from .lora import LoRA


class FlashBertSelfAttention(nn.Module):
    """
    FlashAttention-based self-attention for BERT models.
    
    Supports:
    - Variable-length sequences via cumulative sequence lengths
    - Standard padded batches (auto-converts to unpadded)
    - LoRA adapters on Q, K, V projections
    
    Args:
        hidden_size: Model hidden dimension (768 for BERT-base).
        num_attention_heads: Number of attention heads (12 for BERT-base).
        attention_probs_dropout_prob: Dropout probability for attention (default: 0.0).
        dtype: Data type for parameters (default: torch.float32).
    """
    
    def __init__(
        self,
        hidden_size: int = 768,
        num_attention_heads: int = 12,
        attention_probs_dropout_prob: float = 0.0,
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        
        if not FLASH_ATTN_AVAILABLE:
            raise ImportError(
                "FlashAttention is required but not installed. "
                "Install with: pip install flash-attn --no-build-isolation"
            )
        
        self.hidden_size = hidden_size
        self.num_attention_heads = num_attention_heads
        self.attention_head_size = hidden_size // num_attention_heads
        self.all_head_size = self.num_attention_heads * self.attention_head_size
        self.dropout_p = attention_probs_dropout_prob
        
        assert hidden_size % num_attention_heads == 0, \
            f"hidden_size ({hidden_size}) must be divisible by num_attention_heads ({num_attention_heads})"
        
        # Query, Key, Value projections
        self.query = nn.Linear(hidden_size, self.all_head_size, dtype=dtype)
        self.key = nn.Linear(hidden_size, self.all_head_size, dtype=dtype)
        self.value = nn.Linear(hidden_size, self.all_head_size, dtype=dtype)
    
    def _qkv(
        self, 
        hidden_states: Tensor,
        lora_names: Optional[List[str]] = None
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """
        Compute Q, K, V from hidden states.
        
        Args:
            hidden_states: Input tensor of shape (total_tokens, hidden_size)
                          or (batch, seq_len, hidden_size).
            lora_names: Names of LoRA adapters to apply.
            
        Returns:
            Tuple of (Q, K, V) each of shape (total_tokens, num_heads, head_dim).
        """
        # Apply projections (with optional LoRA)
        if lora_names is not None and isinstance(self.query, LoRA):
            q = self.query(hidden_states, lora_names)
        else:
            q = self.query(hidden_states)
        
        if lora_names is not None and isinstance(self.key, LoRA):
            k = self.key(hidden_states, lora_names)
        else:
            k = self.key(hidden_states)
        
        if lora_names is not None and isinstance(self.value, LoRA):
            v = self.value(hidden_states, lora_names)
        else:
            v = self.value(hidden_states)
        
        # Reshape to (total_tokens, num_heads, head_dim)
        q = rearrange(q, '... (h d) -> ... h d', h=self.num_attention_heads)
        k = rearrange(k, '... (h d) -> ... h d', h=self.num_attention_heads)
        v = rearrange(v, '... (h d) -> ... h d', h=self.num_attention_heads)
        
        return q, k, v
    
    def forward(
        self,
        hidden_states: Tensor,
        cu_seqlens: Optional[Tensor] = None,
        max_seqlen: Optional[int] = None,
        attention_mask: Optional[Tensor] = None,
        lora_names: Optional[List[str]] = None,
    ) -> Tensor:
        """
        Forward pass with FlashAttention.
        
        Args:
            hidden_states: Input tensor.
                - If cu_seqlens provided: shape (total_tokens, hidden_size)
                - Otherwise: shape (batch_size, seq_len, hidden_size)
            cu_seqlens: Cumulative sequence lengths of shape (batch_size + 1,).
                       Required for variable-length sequences.
            max_seqlen: Maximum sequence length in the batch.
            attention_mask: Attention mask (used to compute cu_seqlens if not provided).
            lora_names: Names of LoRA adapters to apply.
            
        Returns:
            Output tensor of same shape as input hidden_states.
        """
        # Handle padded input
        pad_indices = None
        batch_size = None
        
        if cu_seqlens is None:
            # Standard padded batch - convert to unpadded
            if attention_mask is None:
                batch_size, seq_len, _ = hidden_states.shape
                # Assume all positions are valid
                attention_mask = torch.ones(
                    batch_size, seq_len, 
                    dtype=torch.bool, 
                    device=hidden_states.device
                )
            else:
                batch_size = hidden_states.shape[0]
            
            # Unpad sequences for efficient attention
            hidden_states, pad_indices, cu_seqlens, max_seqlen, _ = unpad_input(
                hidden_states=hidden_states,
                attention_mask=attention_mask.bool()
            )
        
        # Compute Q, K, V
        q, k, v = self._qkv(hidden_states, lora_names)
        
        # Apply FlashAttention
        attn_output = flash_attn_varlen_func(
            q, k, v,
            cu_seqlens_q=cu_seqlens,
            cu_seqlens_k=cu_seqlens,
            max_seqlen_q=max_seqlen,
            max_seqlen_k=max_seqlen,
            dropout_p=self.dropout_p if self.training else 0.0,
            causal=False,  # BERT uses bidirectional attention
        )
        
        # Reshape back to (total_tokens, hidden_size)
        attn_output = rearrange(attn_output, '... h d -> ... (h d)')
        
        # Re-pad if necessary
        if pad_indices is not None:
            attn_output = pad_input(attn_output, pad_indices, batch_size, max_seqlen)
        
        return attn_output


class FlashBertAttention(nn.Module):
    """
    Complete BERT attention block with FlashAttention.
    
    Includes self-attention and output projection with residual connection.
    
    Args:
        hidden_size: Model hidden dimension.
        num_attention_heads: Number of attention heads.
        attention_probs_dropout_prob: Dropout for attention weights.
        hidden_dropout_prob: Dropout for output projection.
        pre_layer_norm: If True, use Pre-LN (GENA-LM style).
        dtype: Data type for parameters.
    """
    
    def __init__(
        self,
        hidden_size: int = 768,
        num_attention_heads: int = 12,
        attention_probs_dropout_prob: float = 0.0,
        hidden_dropout_prob: float = 0.1,
        pre_layer_norm: bool = True,
        layer_norm_eps: float = 1e-12,
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        
        self.pre_layer_norm = pre_layer_norm
        
        # Pre-attention LayerNorm (for Pre-LN)
        if pre_layer_norm:
            self.attention_norm = nn.LayerNorm(hidden_size, eps=layer_norm_eps, dtype=dtype)
        
        # Self-attention
        self.self = FlashBertSelfAttention(
            hidden_size=hidden_size,
            num_attention_heads=num_attention_heads,
            attention_probs_dropout_prob=attention_probs_dropout_prob,
            dtype=dtype,
        )
        
        # Output projection
        self.output = nn.Linear(hidden_size, hidden_size, dtype=dtype)
        self.dropout = nn.Dropout(hidden_dropout_prob)
        
        # Post-attention LayerNorm (for Post-LN)
        if not pre_layer_norm:
            self.LayerNorm = nn.LayerNorm(hidden_size, eps=layer_norm_eps, dtype=dtype)
    
    def forward(
        self,
        hidden_states: Tensor,
        cu_seqlens: Optional[Tensor] = None,
        max_seqlen: Optional[int] = None,
        attention_mask: Optional[Tensor] = None,
        lora_names: Optional[List[str]] = None,
    ) -> Tensor:
        """
        Forward pass for attention block.
        
        Args:
            hidden_states: Input tensor.
            cu_seqlens: Cumulative sequence lengths.
            max_seqlen: Maximum sequence length.
            attention_mask: Attention mask.
            lora_names: LoRA adapter names.
            
        Returns:
            Output tensor with residual connection applied.
        """
        residual = hidden_states
        
        # Pre-LN: normalize before attention
        if self.pre_layer_norm:
            hidden_states = self.attention_norm(hidden_states)
        
        # Self-attention
        attn_output = self.self(
            hidden_states,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
            attention_mask=attention_mask,
            lora_names=lora_names,
        )
        
        # Output projection
        attn_output = self.output(attn_output)
        attn_output = self.dropout(attn_output)
        
        # Residual connection
        if self.pre_layer_norm:
            # Pre-LN: add residual after projection
            hidden_states = residual + attn_output
        else:
            # Post-LN: add residual then normalize
            hidden_states = self.LayerNorm(residual + attn_output)
        
        return hidden_states


class FlashBertIntermediate(nn.Module):
    """
    BERT intermediate (feed-forward) layer.
    
    Args:
        hidden_size: Model hidden dimension.
        intermediate_size: FFN intermediate dimension (4x hidden for BERT).
        hidden_act: Activation function ('gelu' for BERT).
        dtype: Data type for parameters.
    """
    
    def __init__(
        self,
        hidden_size: int = 768,
        intermediate_size: int = 3072,
        hidden_act: str = 'gelu',
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        
        self.dense = nn.Linear(hidden_size, intermediate_size, dtype=dtype)
        
        if hidden_act == 'gelu':
            self.act_fn = F.gelu
        elif hidden_act == 'relu':
            self.act_fn = F.relu
        else:
            raise ValueError(f"Unsupported activation: {hidden_act}")
    
    def forward(self, hidden_states: Tensor) -> Tensor:
        hidden_states = self.dense(hidden_states)
        hidden_states = self.act_fn(hidden_states)
        return hidden_states


class FlashBertOutput(nn.Module):
    """
    BERT output layer (second part of FFN).
    
    Args:
        hidden_size: Model hidden dimension.
        intermediate_size: FFN intermediate dimension.
        hidden_dropout_prob: Dropout probability.
        pre_layer_norm: If True, uses Pre-LN architecture.
        dtype: Data type for parameters.
    """
    
    def __init__(
        self,
        hidden_size: int = 768,
        intermediate_size: int = 3072,
        hidden_dropout_prob: float = 0.1,
        pre_layer_norm: bool = True,
        layer_norm_eps: float = 1e-12,
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        
        self.pre_layer_norm = pre_layer_norm
        
        self.dense = nn.Linear(intermediate_size, hidden_size, dtype=dtype)
        self.dropout = nn.Dropout(hidden_dropout_prob)
        
        if not pre_layer_norm:
            self.LayerNorm = nn.LayerNorm(hidden_size, eps=layer_norm_eps, dtype=dtype)
    
    def forward(self, hidden_states: Tensor, input_tensor: Tensor) -> Tensor:
        hidden_states = self.dense(hidden_states)
        hidden_states = self.dropout(hidden_states)
        
        if self.pre_layer_norm:
            hidden_states = input_tensor + hidden_states
        else:
            hidden_states = self.LayerNorm(input_tensor + hidden_states)
        
        return hidden_states


class FlashBertLayer(nn.Module):
    """
    Complete BERT transformer layer with FlashAttention.
    
    Combines:
    - FlashAttention-based self-attention
    - Feed-forward network
    - Residual connections and layer normalization
    
    Args:
        hidden_size: Model hidden dimension (768 for BERT-base).
        num_attention_heads: Number of attention heads (12 for BERT-base).
        intermediate_size: FFN intermediate size (3072 for BERT-base).
        hidden_act: Activation function ('gelu' for BERT).
        attention_probs_dropout_prob: Dropout for attention.
        hidden_dropout_prob: Dropout for other layers.
        pre_layer_norm: If True, use Pre-LN architecture (GENA-LM default).
        layer_norm_eps: LayerNorm epsilon.
        dtype: Data type for parameters.
    """
    
    def __init__(
        self,
        hidden_size: int = 768,
        num_attention_heads: int = 12,
        intermediate_size: int = 3072,
        hidden_act: str = 'gelu',
        attention_probs_dropout_prob: float = 0.0,
        hidden_dropout_prob: float = 0.1,
        pre_layer_norm: bool = True,
        layer_norm_eps: float = 1e-12,
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        
        self.pre_layer_norm = pre_layer_norm
        
        # Attention block
        self.attention = FlashBertAttention(
            hidden_size=hidden_size,
            num_attention_heads=num_attention_heads,
            attention_probs_dropout_prob=attention_probs_dropout_prob,
            hidden_dropout_prob=hidden_dropout_prob,
            pre_layer_norm=pre_layer_norm,
            layer_norm_eps=layer_norm_eps,
            dtype=dtype,
        )
        
        # FFN block
        if pre_layer_norm:
            self.ffn_norm = nn.LayerNorm(hidden_size, eps=layer_norm_eps, dtype=dtype)
        
        self.intermediate = FlashBertIntermediate(
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            hidden_act=hidden_act,
            dtype=dtype,
        )
        
        self.output = FlashBertOutput(
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            hidden_dropout_prob=hidden_dropout_prob,
            pre_layer_norm=pre_layer_norm,
            layer_norm_eps=layer_norm_eps,
            dtype=dtype,
        )
    
    def forward(
        self,
        hidden_states: Tensor,
        cu_seqlens: Optional[Tensor] = None,
        max_seqlen: Optional[int] = None,
        attention_mask: Optional[Tensor] = None,
        lora_names: Optional[List[str]] = None,
    ) -> Tensor:
        """
        Forward pass for transformer layer.
        
        Args:
            hidden_states: Input tensor.
            cu_seqlens: Cumulative sequence lengths for Partition-Attention.
            max_seqlen: Maximum sequence length.
            attention_mask: Attention mask (for padded batches).
            lora_names: LoRA adapter names to apply.
            
        Returns:
            Output tensor of same shape as input.
        """
        # Attention block
        attention_output = self.attention(
            hidden_states,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
            attention_mask=attention_mask,
            lora_names=lora_names,
        )
        
        # FFN block
        if self.pre_layer_norm:
            ffn_input = self.ffn_norm(attention_output)
        else:
            ffn_input = attention_output
        
        intermediate_output = self.intermediate(ffn_input)
        layer_output = self.output(intermediate_output, attention_output)
        
        return layer_output


class FlashBertEncoder(nn.Module):
    """
    Stack of FlashBert transformer layers.
    
    Args:
        num_hidden_layers: Number of transformer layers.
        hidden_size: Model hidden dimension.
        num_attention_heads: Number of attention heads.
        intermediate_size: FFN intermediate size.
        hidden_act: Activation function.
        attention_probs_dropout_prob: Attention dropout.
        hidden_dropout_prob: Hidden dropout.
        pre_layer_norm: Use Pre-LN architecture.
        last_layer_norm: Apply final LayerNorm.
        layer_norm_eps: LayerNorm epsilon.
        dtype: Data type.
    """
    
    def __init__(
        self,
        num_hidden_layers: int = 12,
        hidden_size: int = 768,
        num_attention_heads: int = 12,
        intermediate_size: int = 3072,
        hidden_act: str = 'gelu',
        attention_probs_dropout_prob: float = 0.0,
        hidden_dropout_prob: float = 0.1,
        pre_layer_norm: bool = True,
        last_layer_norm: bool = True,
        layer_norm_eps: float = 1e-12,
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        
        self.pre_layer_norm = pre_layer_norm
        self.last_layer_norm = last_layer_norm
        
        # Transformer layers
        self.layer = nn.ModuleList([
            FlashBertLayer(
                hidden_size=hidden_size,
                num_attention_heads=num_attention_heads,
                intermediate_size=intermediate_size,
                hidden_act=hidden_act,
                attention_probs_dropout_prob=attention_probs_dropout_prob,
                hidden_dropout_prob=hidden_dropout_prob,
                pre_layer_norm=pre_layer_norm,
                layer_norm_eps=layer_norm_eps,
                dtype=dtype,
            )
            for _ in range(num_hidden_layers)
        ])
        
        # Final LayerNorm (for Pre-LN)
        if pre_layer_norm and last_layer_norm:
            self.final_layer_norm = nn.LayerNorm(hidden_size, eps=layer_norm_eps, dtype=dtype)
    
    def forward(
        self,
        hidden_states: Tensor,
        cu_seqlens: Optional[Tensor] = None,
        max_seqlen: Optional[int] = None,
        attention_mask: Optional[Tensor] = None,
        lora_names: Optional[List[str]] = None,
        output_hidden_states: bool = False,
        checkpointing: bool = False,
        checkpoint_fn=None,
    ) -> Tuple[Tensor, Optional[Tuple[Tensor, ...]]]:
        """
        Forward pass through all transformer layers.
        
        Args:
            hidden_states: Input embeddings.
            cu_seqlens: Cumulative sequence lengths.
            max_seqlen: Maximum sequence length.
            attention_mask: Attention mask.
            lora_names: LoRA adapter names.
            output_hidden_states: Return all hidden states.
            checkpointing: Use activation checkpointing.
            checkpoint_fn: Custom checkpoint function.
            
        Returns:
            Tuple of (final_hidden_states, all_hidden_states if requested).
        """
        all_hidden_states = () if output_hidden_states else None
        
        for layer_module in self.layer:
            if output_hidden_states:
                all_hidden_states = all_hidden_states + (hidden_states,)
            
            if checkpointing and self.training:
                if checkpoint_fn is None:
                    from torch.utils.checkpoint import checkpoint
                    checkpoint_fn = lambda *args: checkpoint(*args, use_reentrant=False)
                
                hidden_states = checkpoint_fn(
                    layer_module,
                    hidden_states,
                    cu_seqlens,
                    max_seqlen,
                    attention_mask,
                    lora_names,
                )
            else:
                hidden_states = layer_module(
                    hidden_states,
                    cu_seqlens=cu_seqlens,
                    max_seqlen=max_seqlen,
                    attention_mask=attention_mask,
                    lora_names=lora_names,
                )
        
        # Apply final LayerNorm
        if self.pre_layer_norm and self.last_layer_norm:
            hidden_states = self.final_layer_norm(hidden_states)
        
        if output_hidden_states:
            all_hidden_states = all_hidden_states + (hidden_states,)
        
        return hidden_states, all_hidden_states
