"""
FlashAttention-based transformer layers for Nucleotide Transformer models.

Supports:
- Rotary Position Embeddings (RoPE) for NT-v2 models
- SwiGLU activation (gated linear unit with swish)
- FlashAttention for O(n) memory
- Partition-Attention for variable-length sequences
"""

from typing import Optional, Tuple, List

import torch
from torch import nn, Tensor
import torch.nn.functional as F
import math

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


def compute_unpadded_position_ids(cu_seqlens: Tensor) -> Tensor:
    """
    Compute position IDs for unpadded sequences - VECTORIZED implementation.
    
    This function should be called ONCE before the encoder, not in each layer.
    Uses vectorized operations instead of Python for-loop for efficiency.
    
    Args:
        cu_seqlens: Cumulative sequence lengths of shape (batch_size + 1,).
        
    Returns:
        Position IDs of shape (total_tokens,).
    """
    device = cu_seqlens.device
    total_tokens = cu_seqlens[-1].item()
    batch_size = len(cu_seqlens) - 1
    
    # Vectorized implementation using segment operations
    # Create position IDs using a single vectorized operation
    
    # Get sequence lengths
    seq_lengths = cu_seqlens[1:] - cu_seqlens[:-1]  # Shape: (batch_size,)
    max_len = seq_lengths.max().item()
    
    # Create a range tensor and broadcast
    # positions[i, j] = j if j < seq_lengths[i] else 0
    positions = torch.arange(max_len, device=device).unsqueeze(0).expand(batch_size, -1)
    mask = positions < seq_lengths.unsqueeze(1)
    
    # Flatten valid positions
    position_ids = positions[mask]
    
    return position_ids


class RotaryEmbedding(nn.Module):
    """
    Rotary Position Embedding (RoPE) for transformer attention.
    
    RoPE encodes absolute position information by rotating the query and key
    vectors based on their position in the sequence. This allows the model
    to capture relative position information through the dot product.
    
    Args:
        dim: Dimension of the embedding (typically head_dim).
        max_position_embeddings: Maximum sequence length.
        base: Base for the frequency computation (default: 10000.0).
    """
    
    def __init__(
        self,
        dim: int,
        max_position_embeddings: int = 4096,
        base: float = 10000.0,
    ):
        super().__init__()
        self.dim = dim
        self.max_position_embeddings = max_position_embeddings
        self.base = base
        
        # Compute inverse frequencies
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer('inv_freq', inv_freq, persistent=False)
        
        # Pre-compute cos and sin for common sequence lengths
        self._set_cos_sin_cache(max_position_embeddings)
    
    def _set_cos_sin_cache(self, seq_len: int):
        """Pre-compute cos and sin values for given sequence length."""
        self.max_seq_len_cached = seq_len
        t = torch.arange(seq_len, device=self.inv_freq.device, dtype=self.inv_freq.dtype)
        freqs = torch.outer(t, self.inv_freq)
        # Interleave frequencies for proper rotation
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer('cos_cached', emb.cos(), persistent=False)
        self.register_buffer('sin_cached', emb.sin(), persistent=False)
    
    def forward(self, x: Tensor, seq_len: Optional[int] = None) -> Tuple[Tensor, Tensor]:
        """
        Get cos and sin values for the given sequence length.
        
        Args:
            x: Input tensor (used for device/dtype).
            seq_len: Sequence length (optional, defaults to x.shape[-2]).
            
        Returns:
            Tuple of (cos, sin) tensors of shape (seq_len, dim).
        """
        if seq_len is None:
            seq_len = x.shape[-2]
        
        # Extend cache if needed
        if seq_len > self.max_seq_len_cached:
            self._set_cos_sin_cache(seq_len)
        
        return (
            self.cos_cached[:seq_len].to(dtype=x.dtype),
            self.sin_cached[:seq_len].to(dtype=x.dtype),
        )


def rotate_half(x: Tensor) -> Tensor:
    """Rotate half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(
    q: Tensor,
    k: Tensor,
    cos: Tensor,
    sin: Tensor,
    position_ids: Optional[Tensor] = None,
    unsqueeze_dim: int = 1,
) -> Tuple[Tensor, Tensor]:
    """
    Apply rotary position embedding to query and key tensors.
    
    Args:
        q: Query tensor of shape (..., seq_len, head_dim).
        k: Key tensor of shape (..., seq_len, head_dim).
        cos: Cosine values of shape (seq_len, head_dim).
        sin: Sine values of shape (seq_len, head_dim).
        position_ids: Optional position indices for gathering.
        unsqueeze_dim: Dimension to unsqueeze cos/sin for broadcasting.
        
    Returns:
        Tuple of rotated (q, k) tensors.
    """
    if position_ids is not None:
        # Gather cos/sin for specific positions
        cos = cos[position_ids]
        sin = sin[position_ids]
    
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    
    return q_embed, k_embed


class FlashNTSelfAttention(nn.Module):
    """
    FlashAttention-based self-attention for Nucleotide Transformer with RoPE.
    
    Supports:
    - Rotary Position Embeddings (RoPE)
    - Variable-length sequences via cumulative sequence lengths
    - LoRA adapters on Q, K, V projections
    
    Args:
        hidden_size: Model hidden dimension.
        num_attention_heads: Number of attention heads.
        attention_probs_dropout_prob: Dropout probability for attention.
        max_position_embeddings: Maximum sequence length for RoPE.
        rope_base: Base for RoPE frequency computation.
        use_bias: Whether to use bias in projections (NT-v2 has no bias).
        dtype: Data type for parameters.
    """
    
    def __init__(
        self,
        hidden_size: int = 1024,
        num_attention_heads: int = 16,
        attention_probs_dropout_prob: float = 0.0,
        max_position_embeddings: int = 4096,
        rope_base: float = 10000.0,
        use_bias: bool = False,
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
        
        # Query, Key, Value projections (no bias for NT-v2)
        self.query = nn.Linear(hidden_size, self.all_head_size, bias=use_bias, dtype=dtype)
        self.key = nn.Linear(hidden_size, self.all_head_size, bias=use_bias, dtype=dtype)
        self.value = nn.Linear(hidden_size, self.all_head_size, bias=use_bias, dtype=dtype)
        
        # Rotary Position Embedding
        self.rotary_emb = RotaryEmbedding(
            dim=self.attention_head_size,
            max_position_embeddings=max_position_embeddings,
            base=rope_base,
        )
    
    def _qkv(
        self, 
        hidden_states: Tensor,
        position_ids: Optional[Tensor] = None,
        lora_names: Optional[List[str]] = None,
        max_seqlen: Optional[int] = None,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """
        Compute Q, K, V with RoPE applied.
        
        Args:
            hidden_states: Input tensor of shape (total_tokens, hidden_size)
                          or (batch, seq_len, hidden_size).
            position_ids: Position IDs for RoPE (optional).
            lora_names: Names of LoRA adapters to apply.
            max_seqlen: Maximum sequence length for RoPE (required for unpadded input).
            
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
        
        # Reshape to (total_tokens, num_heads, head_dim) or (batch, seq_len, num_heads, head_dim)
        q = rearrange(q, '... (h d) -> ... h d', h=self.num_attention_heads)
        k = rearrange(k, '... (h d) -> ... h d', h=self.num_attention_heads)
        v = rearrange(v, '... (h d) -> ... h d', h=self.num_attention_heads)
        
        # Compute seq_len for RoPE
        # For 4D batched input (batch, seq_len, heads, head_dim): use seq_len dimension
        # For 3D unpadded input (total_tokens, heads, head_dim): use max_seqlen or position_ids.max()
        if q.ndim == 4:
            seq_len = q.shape[-3]  # seq_len dimension in 4D tensor
        elif max_seqlen is not None:
            seq_len = max_seqlen
        elif position_ids is not None:
            seq_len = position_ids.max().item() + 1
        else:
            seq_len = q.shape[0]  # total_tokens as fallback
        
        cos, sin = self.rotary_emb(q, seq_len=seq_len)
        
        # For unpadded input (total_tokens, h, d), we need position_ids
        if q.ndim == 3 and position_ids is not None:
            # Apply RoPE with position_ids for unpadded sequences
            q, k = apply_rotary_pos_emb(q, k, cos, sin, position_ids, unsqueeze_dim=1)
        else:
            # Standard batched input
            q, k = apply_rotary_pos_emb(q, k, cos, sin, position_ids, unsqueeze_dim=1)
        
        return q, k, v
    
    def forward(
        self,
        hidden_states: Tensor,
        cu_seqlens: Optional[Tensor] = None,
        max_seqlen: Optional[int] = None,
        attention_mask: Optional[Tensor] = None,
        position_ids: Optional[Tensor] = None,
        lora_names: Optional[List[str]] = None,
    ) -> Tensor:
        """
        Forward pass with FlashAttention and RoPE.
        
        Args:
            hidden_states: Input tensor.
                - If cu_seqlens provided: shape (total_tokens, hidden_size)
                - Otherwise: shape (batch_size, seq_len, hidden_size)
            cu_seqlens: Cumulative sequence lengths of shape (batch_size + 1,).
            max_seqlen: Maximum sequence length in the batch.
            attention_mask: Attention mask (used to compute cu_seqlens if not provided).
            position_ids: Position IDs for RoPE.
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
            
            # Compute position_ids for unpadded sequences
            if position_ids is None:
                position_ids = self._compute_unpadded_position_ids(cu_seqlens)
        elif position_ids is None:
            # Compute position_ids for pre-unpadded input
            position_ids = self._compute_unpadded_position_ids(cu_seqlens)
        
        # Compute Q, K, V with RoPE
        q, k, v = self._qkv(hidden_states, position_ids, lora_names, max_seqlen)
        
        # Apply FlashAttention
        attn_output = flash_attn_varlen_func(
            q, k, v,
            cu_seqlens_q=cu_seqlens,
            cu_seqlens_k=cu_seqlens,
            max_seqlen_q=max_seqlen,
            max_seqlen_k=max_seqlen,
            dropout_p=self.dropout_p if self.training else 0.0,
            causal=False,  # Bidirectional attention
        )
        
        # Reshape back to (total_tokens, hidden_size)
        attn_output = rearrange(attn_output, '... h d -> ... (h d)')
        
        # Re-pad if necessary
        if pad_indices is not None:
            attn_output = pad_input(attn_output, pad_indices, batch_size, max_seqlen)
        
        return attn_output
    
    def _compute_unpadded_position_ids(self, cu_seqlens: Tensor) -> Tensor:
        """Compute position IDs for unpadded sequences.
        
        Note: This is a fallback. Position IDs should ideally be computed ONCE
        in forward_representation and passed through to avoid repeated computation.
        This uses the vectorized implementation for efficiency.
        """
        return compute_unpadded_position_ids(cu_seqlens)


class FlashNTAttention(nn.Module):
    """
    Complete NT attention block with FlashAttention and RoPE.
    
    Includes self-attention and output projection with residual connection.
    Uses Pre-LN architecture (LayerNorm before attention).
    
    Args:
        hidden_size: Model hidden dimension.
        num_attention_heads: Number of attention heads.
        attention_probs_dropout_prob: Dropout for attention weights.
        hidden_dropout_prob: Dropout for output projection.
        max_position_embeddings: Maximum sequence length for RoPE.
        rope_base: Base for RoPE frequency computation.
        use_bias: Whether to use bias in projections.
        layer_norm_eps: LayerNorm epsilon.
        dtype: Data type for parameters.
    """
    
    def __init__(
        self,
        hidden_size: int = 1024,
        num_attention_heads: int = 16,
        attention_probs_dropout_prob: float = 0.0,
        hidden_dropout_prob: float = 0.0,
        max_position_embeddings: int = 4096,
        rope_base: float = 10000.0,
        use_bias: bool = False,
        layer_norm_eps: float = 1e-5,
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        
        # Pre-attention LayerNorm
        self.attention_norm = nn.LayerNorm(hidden_size, eps=layer_norm_eps, dtype=dtype)
        
        # Self-attention with RoPE
        self.self = FlashNTSelfAttention(
            hidden_size=hidden_size,
            num_attention_heads=num_attention_heads,
            attention_probs_dropout_prob=attention_probs_dropout_prob,
            max_position_embeddings=max_position_embeddings,
            rope_base=rope_base,
            use_bias=use_bias,
            dtype=dtype,
        )
        
        # Output projection (no bias for NT-v2)
        self.output = nn.Linear(hidden_size, hidden_size, bias=use_bias, dtype=dtype)
        self.dropout = nn.Dropout(hidden_dropout_prob)
    
    def forward(
        self,
        hidden_states: Tensor,
        cu_seqlens: Optional[Tensor] = None,
        max_seqlen: Optional[int] = None,
        attention_mask: Optional[Tensor] = None,
        position_ids: Optional[Tensor] = None,
        lora_names: Optional[List[str]] = None,
    ) -> Tensor:
        """
        Forward pass for attention block.
        
        Args:
            hidden_states: Input tensor.
            cu_seqlens: Cumulative sequence lengths.
            max_seqlen: Maximum sequence length.
            attention_mask: Attention mask.
            position_ids: Position IDs for RoPE.
            lora_names: LoRA adapter names.
            
        Returns:
            Output tensor with residual connection applied.
        """
        residual = hidden_states
        
        # Pre-LN: normalize before attention
        hidden_states = self.attention_norm(hidden_states)
        
        # Self-attention with RoPE
        attn_output = self.self(
            hidden_states,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
            attention_mask=attention_mask,
            position_ids=position_ids,
            lora_names=lora_names,
        )
        
        # Output projection
        attn_output = self.output(attn_output)
        attn_output = self.dropout(attn_output)
        
        # Residual connection
        hidden_states = residual + attn_output
        
        return hidden_states


class SwiGLU(nn.Module):
    """
    SwiGLU activation function for feed-forward networks.
    
    SwiGLU combines a gated linear unit with the swish (SiLU) activation:
    output = swish(gate(x)) * linear(x)
    
    This provides better performance than standard GELU/ReLU activations.
    
    Note: NT models use SwiGLU without bias in the FFN layers, regardless of
    whether attention layers have bias. This is hardcoded to False.
    
    Args:
        hidden_size: Input/output dimension.
        intermediate_size: Intermediate dimension (the actual FFN dimension).
        use_bias: Ignored - always False for NT SwiGLU FFN (kept for API compatibility).
        dtype: Data type for parameters.
    """
    
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        use_bias: bool = False,  # Ignored - NT SwiGLU has no bias
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        
        # NT models don't use bias in SwiGLU FFN layers
        # Gate projection (with swish activation)
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False, dtype=dtype)
        # Up projection (linear)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False, dtype=dtype)
        # Down projection
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False, dtype=dtype)
    
    def forward(self, hidden_states: Tensor) -> Tensor:
        """
        Forward pass: swish(gate(x)) * up(x), then down projection.
        
        Args:
            hidden_states: Input tensor of shape (..., hidden_size).
            
        Returns:
            Output tensor of shape (..., hidden_size).
        """
        # SwiGLU: swish(gate(x)) * up(x)
        gate = F.silu(self.gate_proj(hidden_states))
        up = self.up_proj(hidden_states)
        hidden_states = gate * up
        
        # Down projection
        hidden_states = self.down_proj(hidden_states)
        
        return hidden_states


class FlashNTLayer(nn.Module):
    """
    Complete NT transformer layer with FlashAttention, RoPE, and SwiGLU.
    
    Uses Pre-LN architecture:
    - LayerNorm -> Attention -> Residual
    - LayerNorm -> SwiGLU FFN -> Residual
    
    Args:
        hidden_size: Model hidden dimension.
        num_attention_heads: Number of attention heads.
        intermediate_size: FFN intermediate size.
        attention_probs_dropout_prob: Dropout for attention.
        hidden_dropout_prob: Dropout for other layers.
        max_position_embeddings: Maximum sequence length for RoPE.
        rope_base: Base for RoPE frequency computation.
        use_bias: Whether to use bias in projections.
        layer_norm_eps: LayerNorm epsilon.
        dtype: Data type for parameters.
    """
    
    def __init__(
        self,
        hidden_size: int = 1024,
        num_attention_heads: int = 16,
        intermediate_size: int = 4096,
        attention_probs_dropout_prob: float = 0.0,
        hidden_dropout_prob: float = 0.0,
        max_position_embeddings: int = 4096,
        rope_base: float = 10000.0,
        use_bias: bool = False,
        layer_norm_eps: float = 1e-5,
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        
        # Attention block
        self.attention = FlashNTAttention(
            hidden_size=hidden_size,
            num_attention_heads=num_attention_heads,
            attention_probs_dropout_prob=attention_probs_dropout_prob,
            hidden_dropout_prob=hidden_dropout_prob,
            max_position_embeddings=max_position_embeddings,
            rope_base=rope_base,
            use_bias=use_bias,
            layer_norm_eps=layer_norm_eps,
            dtype=dtype,
        )
        
        # FFN block with Pre-LN
        self.ffn_norm = nn.LayerNorm(hidden_size, eps=layer_norm_eps, dtype=dtype)
        
        # SwiGLU FFN
        self.mlp = SwiGLU(
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            use_bias=use_bias,
            dtype=dtype,
        )
        
        self.dropout = nn.Dropout(hidden_dropout_prob)
    
    def forward(
        self,
        hidden_states: Tensor,
        cu_seqlens: Optional[Tensor] = None,
        max_seqlen: Optional[int] = None,
        attention_mask: Optional[Tensor] = None,
        position_ids: Optional[Tensor] = None,
        lora_names: Optional[List[str]] = None,
    ) -> Tensor:
        """
        Forward pass for transformer layer.
        
        Args:
            hidden_states: Input tensor.
            cu_seqlens: Cumulative sequence lengths for Partition-Attention.
            max_seqlen: Maximum sequence length.
            attention_mask: Attention mask (for padded batches).
            position_ids: Position IDs for RoPE.
            lora_names: LoRA adapter names to apply.
            
        Returns:
            Output tensor of same shape as input.
        """
        # Attention block
        hidden_states = self.attention(
            hidden_states,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
            attention_mask=attention_mask,
            position_ids=position_ids,
            lora_names=lora_names,
        )
        
        # FFN block
        residual = hidden_states
        hidden_states = self.ffn_norm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = self.dropout(hidden_states)
        hidden_states = residual + hidden_states
        
        return hidden_states


class FlashNTEncoder(nn.Module):
    """
    Stack of FlashNT transformer layers.
    
    Args:
        num_hidden_layers: Number of transformer layers.
        hidden_size: Model hidden dimension.
        num_attention_heads: Number of attention heads.
        intermediate_size: FFN intermediate size.
        attention_probs_dropout_prob: Attention dropout.
        hidden_dropout_prob: Hidden dropout.
        max_position_embeddings: Maximum sequence length for RoPE.
        rope_base: Base for RoPE frequency computation.
        use_bias: Whether to use bias in projections.
        layer_norm_eps: LayerNorm epsilon.
        dtype: Data type.
    """
    
    def __init__(
        self,
        num_hidden_layers: int = 22,
        hidden_size: int = 1024,
        num_attention_heads: int = 16,
        intermediate_size: int = 4096,
        attention_probs_dropout_prob: float = 0.0,
        hidden_dropout_prob: float = 0.0,
        max_position_embeddings: int = 4096,
        rope_base: float = 10000.0,
        use_bias: bool = False,
        layer_norm_eps: float = 1e-5,
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        
        # Transformer layers
        self.layer = nn.ModuleList([
            FlashNTLayer(
                hidden_size=hidden_size,
                num_attention_heads=num_attention_heads,
                intermediate_size=intermediate_size,
                attention_probs_dropout_prob=attention_probs_dropout_prob,
                hidden_dropout_prob=hidden_dropout_prob,
                max_position_embeddings=max_position_embeddings,
                rope_base=rope_base,
                use_bias=use_bias,
                layer_norm_eps=layer_norm_eps,
                dtype=dtype,
            )
            for _ in range(num_hidden_layers)
        ])
        
        # Final LayerNorm
        self.final_layer_norm = nn.LayerNorm(hidden_size, eps=layer_norm_eps, dtype=dtype)
    
    def forward(
        self,
        hidden_states: Tensor,
        cu_seqlens: Optional[Tensor] = None,
        max_seqlen: Optional[int] = None,
        attention_mask: Optional[Tensor] = None,
        position_ids: Optional[Tensor] = None,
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
            position_ids: Position IDs for RoPE.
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
                    position_ids,
                    lora_names,
                )
            else:
                hidden_states = layer_module(
                    hidden_states,
                    cu_seqlens=cu_seqlens,
                    max_seqlen=max_seqlen,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    lora_names=lora_names,
                )
        
        # Apply final LayerNorm
        hidden_states = self.final_layer_norm(hidden_states)
        
        if output_hidden_states:
            all_hidden_states = all_hidden_states + (hidden_states,)
        
        return hidden_states, all_hidden_states
