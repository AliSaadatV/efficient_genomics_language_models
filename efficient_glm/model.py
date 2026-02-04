"""
Efficient GENA-LM model implementation.

Wraps the GENA-LM DNA language model with optimizations:
- FlashAttention for O(n) memory
- Partition-Attention for variable-length sequences
- LoRA adapters for parameter-efficient fine-tuning
- 4-bit/8-bit quantization
- Activation checkpointing
"""

from typing import Optional, Tuple, List, Dict, Any, Union

import torch
from torch import nn, Tensor
import torch.nn.functional as F
from tqdm import tqdm

try:
    import safetensors.torch as safetensors
    SAFETENSORS_AVAILABLE = True
except ImportError:
    safetensors = None
    SAFETENSORS_AVAILABLE = False

try:
    from flash_attn.bert_padding import pad_input, unpad_input
    FLASH_ATTN_AVAILABLE = True
except ImportError:
    FLASH_ATTN_AVAILABLE = False
    pad_input = None
    unpad_input = None

from .attention import FlashBertEncoder
from .lora import (
    LoRA, 
    mark_only_lora_as_trainable, 
    lora_state_dict,
    save_lora as _save_lora,
    load_lora as _load_lora,
)
from .utils import import_checkpointing, count_parameters


class BertEmbeddings(nn.Module):
    """
    BERT embeddings: word + position + token_type embeddings.
    
    Compatible with GENA-LM which uses absolute positional embeddings.
    """
    
    def __init__(
        self,
        vocab_size: int,
        hidden_size: int,
        max_position_embeddings: int = 512,
        type_vocab_size: int = 2,
        pad_token_id: int = 0,
        layer_norm_eps: float = 1e-12,
        hidden_dropout_prob: float = 0.1,
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        
        self.word_embeddings = nn.Embedding(
            vocab_size, hidden_size, padding_idx=pad_token_id, dtype=dtype
        )
        self.position_embeddings = nn.Embedding(
            max_position_embeddings, hidden_size, dtype=dtype
        )
        self.token_type_embeddings = nn.Embedding(
            type_vocab_size, hidden_size, dtype=dtype
        )
        
        self.LayerNorm = nn.LayerNorm(hidden_size, eps=layer_norm_eps, dtype=dtype)
        self.dropout = nn.Dropout(hidden_dropout_prob)
        
        # Register position_ids buffer
        self.register_buffer(
            'position_ids',
            torch.arange(max_position_embeddings).expand((1, -1)),
            persistent=False
        )
        self.register_buffer(
            'token_type_ids',
            torch.zeros((1, max_position_embeddings), dtype=torch.long),
            persistent=False
        )
    
    def forward(
        self,
        input_ids: Tensor,
        position_ids: Optional[Tensor] = None,
        token_type_ids: Optional[Tensor] = None,
        cu_seqlens: Optional[Tensor] = None,
        max_seqlen: Optional[int] = None,
    ) -> Tensor:
        """
        Compute embeddings for input tokens.
        
        Args:
            input_ids: Token IDs.
                - Padded: (batch_size, seq_len)
                - Unpadded: (total_tokens,)
            position_ids: Position IDs (optional).
            token_type_ids: Token type IDs (optional).
            cu_seqlens: Cumulative lengths for unpadded input.
            max_seqlen: Max sequence length for unpadded input.
            
        Returns:
            Embeddings tensor.
        """
        # Handle unpadded input (for Partition-Attention)
        if input_ids.ndim == 1:
            assert cu_seqlens is not None, \
                "cu_seqlens required for unpadded input"
            
            # Validate and clamp token IDs to valid range
            vocab_size = self.word_embeddings.num_embeddings
            if input_ids.max() >= vocab_size or input_ids.min() < 0:
                import warnings
                max_id = input_ids.max().item()
                min_id = input_ids.min().item()
                warnings.warn(
                    f"Token IDs out of bounds: min={min_id}, max={max_id}, vocab_size={vocab_size}. "
                    f"Clamping to valid range [0, {vocab_size-1}]. "
                    f"This may indicate a tokenizer/model vocabulary mismatch.",
                    UserWarning
                )
                # Clamp out-of-bounds token IDs
                input_ids = torch.clamp(input_ids, min=0, max=vocab_size - 1)
            
            # Word embeddings
            embeddings = self.word_embeddings(input_ids)
            
            # Compute position IDs for each sequence
            if position_ids is None:
                position_ids = self._compute_unpadded_position_ids(cu_seqlens)
            
            embeddings = embeddings + self.position_embeddings(position_ids)
            
            # Token type embeddings (all zeros for single sequence)
            if token_type_ids is None:
                token_type_ids = torch.zeros_like(input_ids)
            embeddings = embeddings + self.token_type_embeddings(token_type_ids)
            
        else:
            # Standard padded input
            batch_size, seq_len = input_ids.shape
            
            # Validate and clamp token IDs to valid range
            vocab_size = self.word_embeddings.num_embeddings
            if input_ids.max() >= vocab_size or input_ids.min() < 0:
                import warnings
                max_id = input_ids.max().item()
                min_id = input_ids.min().item()
                warnings.warn(
                    f"Token IDs out of bounds: min={min_id}, max={max_id}, vocab_size={vocab_size}. "
                    f"Clamping to valid range [0, {vocab_size-1}]. "
                    f"This may indicate a tokenizer/model vocabulary mismatch.",
                    UserWarning
                )
                # Clamp out-of-bounds token IDs
                input_ids = torch.clamp(input_ids, min=0, max=vocab_size - 1)
            
            if position_ids is None:
                position_ids = self.position_ids[:, :seq_len]
            
            if token_type_ids is None:
                token_type_ids = self.token_type_ids[:, :seq_len].expand(batch_size, -1)
            
            embeddings = self.word_embeddings(input_ids)
            embeddings = embeddings + self.position_embeddings(position_ids)
            embeddings = embeddings + self.token_type_embeddings(token_type_ids)
        
        embeddings = self.LayerNorm(embeddings)
        embeddings = self.dropout(embeddings)
        
        return embeddings
    
    def _compute_unpadded_position_ids(self, cu_seqlens: Tensor) -> Tensor:
        """Compute position IDs for unpadded sequences."""
        device = cu_seqlens.device
        total_tokens = cu_seqlens[-1].item()
        
        position_ids = torch.zeros(total_tokens, dtype=torch.long, device=device)
        
        for i in range(len(cu_seqlens) - 1):
            start = cu_seqlens[i].item()
            end = cu_seqlens[i + 1].item()
            position_ids[start:end] = torch.arange(end - start, device=device)
        
        return position_ids


class BertPooler(nn.Module):
    """BERT pooler that takes [CLS] token representation."""
    
    def __init__(self, hidden_size: int, dtype: torch.dtype = torch.float32):
        super().__init__()
        self.dense = nn.Linear(hidden_size, hidden_size, dtype=dtype)
        self.activation = nn.Tanh()
    
    def forward(self, hidden_states: Tensor) -> Tensor:
        """Pool by taking first token ([CLS])."""
        first_token = hidden_states[:, 0] if hidden_states.ndim == 3 else hidden_states[0]
        pooled = self.dense(first_token)
        pooled = self.activation(pooled)
        return pooled


class BertLMHead(nn.Module):
    """BERT language model head for masked token prediction."""
    
    def __init__(
        self,
        hidden_size: int,
        vocab_size: int,
        layer_norm_eps: float = 1e-12,
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        
        self.dense = nn.Linear(hidden_size, hidden_size, dtype=dtype)
        self.layer_norm = nn.LayerNorm(hidden_size, eps=layer_norm_eps, dtype=dtype)
        self.decoder = nn.Linear(hidden_size, vocab_size, bias=True, dtype=dtype)
        self.activation = F.gelu
    
    def forward(self, hidden_states: Tensor) -> Tensor:
        """Predict vocabulary logits."""
        hidden_states = self.dense(hidden_states)
        hidden_states = self.activation(hidden_states)
        hidden_states = self.layer_norm(hidden_states)
        logits = self.decoder(hidden_states)
        return logits


class EfficientGENALM(nn.Module):
    """
    Efficient implementation of GENA-LM DNA language model.
    
    Features:
    - FlashAttention for O(n) memory attention
    - Partition-Attention for variable-length sequences
    - LoRA adapters for parameter-efficient fine-tuning
    - 4-bit/8-bit quantization support
    - Activation checkpointing for training
    
    Args:
        vocab_size: Vocabulary size (32000 for GENA-LM).
        hidden_size: Hidden dimension (768 for base model).
        num_hidden_layers: Number of transformer layers (12 for base).
        num_attention_heads: Number of attention heads (12 for base).
        intermediate_size: FFN intermediate size (3072 for base).
        max_position_embeddings: Maximum sequence length (512 for GENA-LM).
        type_vocab_size: Token type vocabulary size.
        hidden_dropout_prob: Dropout probability.
        attention_probs_dropout_prob: Attention dropout.
        pad_token_id: Padding token ID.
        pre_layer_norm: Use Pre-LN architecture.
        last_layer_norm: Apply final LayerNorm.
        checkpointing: Enable activation checkpointing.
        dtype: Data type for parameters.
        
    Example:
        >>> model = EfficientGENALM.from_pretrained(
        ...     'AIRI-Institute/gena-lm-bert-base-t2t-multi',
        ...     quantization='4bit',
        ...     device='cuda'
        ... )
        >>> tokens, cu_lens, max_len = tokenize_unpad(['ATCGATCG'])
        >>> embeddings = model.forward_representation(tokens, (cu_lens, max_len))
    """
    
    def __init__(
        self,
        vocab_size: int = 32000,
        hidden_size: int = 768,
        num_hidden_layers: int = 12,
        num_attention_heads: int = 12,
        intermediate_size: int = 3072,
        max_position_embeddings: int = 512,
        type_vocab_size: int = 2,
        hidden_dropout_prob: float = 0.1,
        attention_probs_dropout_prob: float = 0.0,
        pad_token_id: int = 0,
        pre_layer_norm: bool = True,
        last_layer_norm: bool = True,
        layer_norm_eps: float = 1e-12,
        checkpointing: bool = False,
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.intermediate_size = intermediate_size
        self.max_position_embeddings = max_position_embeddings
        self.pad_token_id = pad_token_id
        self.pre_layer_norm = pre_layer_norm
        self.checkpointing = checkpointing
        
        # Embeddings
        self.embeddings = BertEmbeddings(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            max_position_embeddings=max_position_embeddings,
            type_vocab_size=type_vocab_size,
            pad_token_id=pad_token_id,
            layer_norm_eps=layer_norm_eps,
            hidden_dropout_prob=hidden_dropout_prob,
            dtype=dtype,
        )
        
        # Encoder with FlashAttention
        self.encoder = FlashBertEncoder(
            num_hidden_layers=num_hidden_layers,
            hidden_size=hidden_size,
            num_attention_heads=num_attention_heads,
            intermediate_size=intermediate_size,
            hidden_act='gelu',
            attention_probs_dropout_prob=attention_probs_dropout_prob,
            hidden_dropout_prob=hidden_dropout_prob,
            pre_layer_norm=pre_layer_norm,
            last_layer_norm=last_layer_norm,
            layer_norm_eps=layer_norm_eps,
            dtype=dtype,
        )
        
        # Pooler
        self.pooler = BertPooler(hidden_size, dtype=dtype)
        
        # LM Head
        self.lm_head = BertLMHead(
            hidden_size=hidden_size,
            vocab_size=vocab_size,
            layer_norm_eps=layer_norm_eps,
            dtype=dtype,
        )
        
        # Checkpointing
        if checkpointing:
            if isinstance(checkpointing, str) and checkpointing == 'deepspeed':
                self.checkpoint_fn = import_checkpointing(deepspeed=True)
            else:
                self.checkpoint_fn = import_checkpointing(deepspeed=False)
        else:
            self.checkpoint_fn = None
        
        # LoRA config storage
        self.lora_config = None
        
        # Model configuration tracking (set by from_pretrained)
        self._model_config = None
        self._model_name_or_path = None
        self._quantization = None
        self._device_str = 'cpu'
        
        # Track whether pooler weights were loaded from pretrained model
        # If not, get_pooled_output will use raw CLS token instead of pooler
        self._pooler_loaded = False
    
    def forward_representation(
        self,
        input_ids: Tensor,
        pad_args: Optional[Tuple[Tensor, int]] = None,
        attention_mask: Optional[Tensor] = None,
        token_type_ids: Optional[Tensor] = None,
        position_ids: Optional[Tensor] = None,
        lora_names: Optional[List[str]] = None,
        output_hidden_states: bool = False,
        pad_output: bool = False,
    ) -> Union[Tensor, Tuple[Tensor, Tuple[Tensor, ...]]]:
        """
        Get hidden representations for all tokens.
        
        Args:
            input_ids: Token IDs.
                - Padded: (batch_size, seq_len)
                - Unpadded: (total_tokens,) with pad_args provided
            pad_args: Tuple of (cu_seqlens, max_seqlen) for unpadded input.
            attention_mask: Attention mask for padded input.
            token_type_ids: Token type IDs.
            position_ids: Position IDs.
            lora_names: LoRA adapter names to apply.
            output_hidden_states: Return all hidden states.
            pad_output: Re-pad output for unpadded input.
            
        Returns:
            Hidden states tensor, optionally with all hidden states.
        """
        # Handle unpadded input
        cu_seqlens = None
        max_seqlen = None
        pad_indices = None
        batch_size = None
        original_seq_len = None  # Store original padded sequence length for re-padding
        
        if pad_args is not None:
            cu_seqlens, max_seqlen = pad_args
            # Embeddings for unpadded input
            embeddings = self.embeddings(
                input_ids,
                position_ids=position_ids,
                token_type_ids=token_type_ids,
                cu_seqlens=cu_seqlens,
                max_seqlen=max_seqlen,
            )
        else:
            # Standard padded input
            if attention_mask is None:
                attention_mask = input_ids.ne(self.pad_token_id)
            
            batch_size = input_ids.shape[0]
            original_seq_len = input_ids.shape[1]  # Store original padded length
            
            # Get embeddings
            embeddings = self.embeddings(
                input_ids,
                position_ids=position_ids,
                token_type_ids=token_type_ids,
            )
            
            # Unpad for FlashAttention
            if FLASH_ATTN_AVAILABLE:
                embeddings, pad_indices, cu_seqlens, max_seqlen, _ = unpad_input(
                    hidden_states=embeddings,
                    attention_mask=attention_mask.bool()
                )
        
        # Encode
        hidden_states, all_hidden_states = self.encoder(
            embeddings,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
            attention_mask=None,  # Already handled via cu_seqlens
            lora_names=lora_names,
            output_hidden_states=output_hidden_states,
            checkpointing=self.checkpointing,
            checkpoint_fn=self.checkpoint_fn,
        )
        
        # Re-pad output if needed
        # Use original_seq_len (not max_seqlen) to restore to original padded shape
        if (pad_args is None or pad_output) and pad_indices is not None:
            hidden_states = pad_input(hidden_states, pad_indices, batch_size, original_seq_len)
        
        if output_hidden_states:
            return hidden_states, all_hidden_states
        return hidden_states
    
    def forward(
        self,
        input_ids: Tensor,
        pad_args: Optional[Tuple[Tensor, int]] = None,
        attention_mask: Optional[Tensor] = None,
        token_type_ids: Optional[Tensor] = None,
        position_ids: Optional[Tensor] = None,
        lora_names: Optional[List[str]] = None,
        pad_output: bool = False,
    ) -> Tensor:
        """
        Forward pass returning vocabulary logits.
        
        Args:
            input_ids: Token IDs.
            pad_args: (cu_seqlens, max_seqlen) for unpadded input.
            attention_mask: Attention mask.
            token_type_ids: Token type IDs.
            position_ids: Position IDs.
            lora_names: LoRA adapter names.
            pad_output: Re-pad output.
            
        Returns:
            Vocabulary logits tensor.
        """
        hidden_states = self.forward_representation(
            input_ids,
            pad_args=pad_args,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            lora_names=lora_names,
            pad_output=pad_output,
        )
        
        return self.lm_head(hidden_states)
    
    def predict_log_prob(
        self,
        input_ids: Tensor,
        pad_args: Optional[Tuple[Tensor, int]] = None,
        attention_mask: Optional[Tensor] = None,
        lora_names: Optional[List[str]] = None,
        pad_output: bool = False,
    ) -> Tensor:
        """
        Predict log probabilities for each token position.
        
        Args:
            input_ids: Token IDs.
            pad_args: (cu_seqlens, max_seqlen) for unpadded input.
            attention_mask: Attention mask.
            lora_names: LoRA adapter names.
            pad_output: Re-pad output.
            
        Returns:
            Log probability tensor of shape (..., vocab_size).
        """
        logits = self.forward(
            input_ids,
            pad_args=pad_args,
            attention_mask=attention_mask,
            lora_names=lora_names,
            pad_output=pad_output,
        )
        return F.log_softmax(logits, dim=-1)
    
    def predict_prob(
        self,
        input_ids: Tensor,
        pad_args: Optional[Tuple[Tensor, int]] = None,
        attention_mask: Optional[Tensor] = None,
        lora_names: Optional[List[str]] = None,
        pad_output: bool = False,
    ) -> Tensor:
        """
        Predict probabilities for each token position.
        
        Args:
            input_ids: Token IDs.
            pad_args: (cu_seqlens, max_seqlen) for unpadded input.
            attention_mask: Attention mask.
            lora_names: LoRA adapter names.
            pad_output: Re-pad output.
            
        Returns:
            Probability tensor of shape (..., vocab_size).
        """
        logits = self.forward(
            input_ids,
            pad_args=pad_args,
            attention_mask=attention_mask,
            lora_names=lora_names,
            pad_output=pad_output,
        )
        return F.softmax(logits, dim=-1)
    
    def get_pooled_output(
        self,
        input_ids: Tensor,
        pad_args: Optional[Tuple[Tensor, int]] = None,
        attention_mask: Optional[Tensor] = None,
        lora_names: Optional[List[str]] = None,
    ) -> Tensor:
        """
        Get pooled ([CLS]) representation.
        
        Note: For unpadded input, extracts [CLS] from each sequence.
        
        If pooler weights were not loaded from the pretrained model (e.g., GENA-LM
        models without a pooler), this method returns the raw [CLS] token embedding
        instead of applying the pooler layer. This matches the behavior of 
        HuggingFace's AutoModel for such models.
        
        Args:
            input_ids: Token IDs.
            pad_args: (cu_seqlens, max_seqlen) for unpadded input.
            attention_mask: Attention mask.
            lora_names: LoRA adapter names.
            
        Returns:
            Pooled representation of shape (batch_size, hidden_size).
        """
        hidden_states = self.forward_representation(
            input_ids,
            pad_args=pad_args,
            attention_mask=attention_mask,
            lora_names=lora_names,
            pad_output=True,  # Need padded output for pooling
        )
        
        # If pooler weights weren't loaded, return raw CLS token
        # This matches HuggingFace baseline behavior for models without pooler
        if not self._pooler_loaded:
            # Return CLS token (first token of each sequence)
            return hidden_states[:, 0]
        
        return self.pooler(hidden_states)
    
    # ==================== LoRA Methods ====================
    
    def add_lora(
        self,
        rank: int = 16,
        alpha: Optional[float] = None,
        layers: Tuple[str, ...] = ('query', 'key', 'value'),
        dropout_p: float = 0.0,
        adapter_names: Optional[List[str]] = None,
    ) -> 'EfficientGENALM':
        """
        Add LoRA adapters to attention layers.
        
        Args:
            rank: LoRA rank (default: 16).
            alpha: LoRA alpha scaling factor. If None, defaults to 2*rank
                  (matching PEFT library convention). The scaling applied to
                  LoRA outputs is alpha/rank.
            layers: Which layers to add LoRA to ('query', 'key', 'value', 'output').
            dropout_p: LoRA dropout probability.
            adapter_names: Names for multiple adapters.
            
        Returns:
            self for chaining.
        """
        # Default alpha to 2*rank (PEFT convention)
        if alpha is None:
            alpha = rank * 2
        
        self.lora_config = {
            'rank': rank,
            'alpha': alpha,
            'layers': list(layers),
            'dropout_p': dropout_p,
            'adapter_names': adapter_names,
        }
        
        # Map layer names to attributes
        layer_map = {
            'query': 'query',
            'key': 'key',
            'value': 'value',
            'output': 'output',
        }
        
        target_modules = [layer_map[l] for l in layers if l in layer_map]
        
        for encoder_layer in tqdm(self.encoder.layer, desc='Adding LoRA adapters'):
            attn = encoder_layer.attention.self
            
            for module_name in target_modules:
                if module_name == 'output':
                    # Output is on the attention block, not self
                    module = encoder_layer.attention.output
                else:
                    module = getattr(attn, module_name)
                
                lora_module = LoRA(
                    module,
                    rank=rank,
                    alpha=alpha,
                    dropout_p=dropout_p,
                    names=adapter_names,
                )
                
                if module_name == 'output':
                    encoder_layer.attention.output = lora_module
                else:
                    setattr(attn, module_name, lora_module)
        
        self.mark_only_lora_as_trainable(adapter_names)
        return self
    
    def mark_only_lora_as_trainable(
        self, 
        adapter_names: Optional[List[str]] = None
    ) -> 'EfficientGENALM':
        """
        Freeze all parameters except LoRA adapters.
        
        Args:
            adapter_names: Names of adapters to keep trainable.
            
        Returns:
            self for chaining.
        """
        mark_only_lora_as_trainable(self, adapter_names)
        return self
    
    def lora_state_dict(
        self, 
        adapter_names: Optional[List[str]] = None
    ) -> Dict[str, Tensor]:
        """
        Get state dict containing only LoRA parameters.
        
        Args:
            adapter_names: Names of adapters to include.
            
        Returns:
            Dictionary of LoRA parameters.
        """
        return lora_state_dict(self, adapter_names)
    
    def save_lora(
        self, 
        path: str, 
        adapter_names: Optional[List[str]] = None
    ) -> 'EfficientGENALM':
        """
        Save LoRA weights to a safetensors file.
        
        Args:
            path: Path to save file.
            adapter_names: Names of adapters to save.
            
        Returns:
            self for chaining.
        """
        state = self.lora_state_dict(adapter_names)
        
        if len(state) == 0:
            raise ValueError("No LoRA parameters found to save")
        
        # Build metadata
        metadata = {
            'format': 'pt',
        }
        if self.lora_config:
            metadata['rank'] = str(self.lora_config['rank'])
            metadata['alpha'] = str(self.lora_config['alpha'])
            metadata['dropout_p'] = str(self.lora_config['dropout_p'])
            metadata['layers'] = ','.join(self.lora_config['layers'])
            if adapter_names:
                metadata['names'] = ','.join(adapter_names)
            elif self.lora_config.get('adapter_names'):
                metadata['names'] = ','.join(self.lora_config['adapter_names'])
        
        safetensors.save_file(state, path, metadata)
        return self
    
    def load_lora(
        self, 
        path: str, 
        adapter_names: Optional[List[str]] = None
    ) -> 'EfficientGENALM':
        """
        Load LoRA weights from a safetensors file.
        
        Args:
            path: Path to safetensors file.
            adapter_names: Override adapter names.
            
        Returns:
            self for chaining.
        """
        with safetensors.safe_open(path, 'pt') as f:
            metadata = f.metadata() or {}
        
        # Add LoRA if not already present
        if self.lora_config is None:
            rank = int(metadata.get('rank', 16))
            alpha = float(metadata.get('alpha', 16))
            dropout_p = float(metadata.get('dropout_p', 0.0))
            layers = metadata.get('layers', 'query,key,value').split(',')
            names = adapter_names or metadata.get('names', 'default').split(',')
            
            self.add_lora(
                rank=rank,
                alpha=alpha,
                layers=tuple(layers),
                dropout_p=dropout_p,
                adapter_names=names,
            )
        
        _load_lora(self, path, strict=False)
        return self
    
    def mark_lm_head_trainable(self, trainable: bool = True) -> 'EfficientGENALM':
        """
        Mark LM head as trainable/frozen.
        
        Args:
            trainable: Whether to make head trainable.
            
        Returns:
            self for chaining.
        """
        for param in self.lm_head.parameters():
            param.requires_grad_(trainable)
        return self
    
    # ==================== Loading Methods ====================
    
    @classmethod
    def from_pretrained(
        cls,
        model_name_or_path: str = 'AIRI-Institute/gena-lm-bert-base-t2t-multi',
        quantization: Optional[str] = None,
        checkpointing: bool = False,
        device: str = 'cpu',
        dtype: torch.dtype = torch.bfloat16,
        trust_remote_code: bool = True,
        verbose: bool = True,
    ) -> 'EfficientGENALM':
        """
        Load pretrained GENA-LM model with efficient implementation.
        
        Args:
            model_name_or_path: HuggingFace model name or local path.
            quantization: Quantization mode ('4bit', '8bit', or None).
            checkpointing: Enable activation checkpointing.
            device: Device to load model to.
            dtype: Data type for model parameters (default: bf16).
            trust_remote_code: Allow custom model code.
            verbose: Print model configuration on load.
            
        Returns:
            EfficientGENALM model instance.
            
        Example:
            >>> model = EfficientGENALM.from_pretrained(
            ...     'AIRI-Institute/gena-lm-bert-base-t2t-multi',
            ...     quantization='4bit',
            ...     device='cuda'
            ... )
        """
        from transformers import AutoConfig, AutoModel
        
        # Validate quantization
        assert quantization in {None, '4bit', '8bit'}, \
            f"quantization must be None, '4bit', or '8bit', got {quantization}"
        
        if quantization is not None and device == 'cpu':
            raise ValueError("Quantization requires CUDA device")
        
        # Load config
        config = AutoConfig.from_pretrained(
            model_name_or_path, 
            trust_remote_code=trust_remote_code
        )
        
        # Create efficient model
        model = cls(
            vocab_size=config.vocab_size,
            hidden_size=config.hidden_size,
            num_hidden_layers=config.num_hidden_layers,
            num_attention_heads=config.num_attention_heads,
            intermediate_size=config.intermediate_size,
            max_position_embeddings=config.max_position_embeddings,
            type_vocab_size=getattr(config, 'type_vocab_size', 2),
            hidden_dropout_prob=config.hidden_dropout_prob,
            attention_probs_dropout_prob=config.attention_probs_dropout_prob,
            pad_token_id=config.pad_token_id,
            pre_layer_norm=getattr(config, 'pre_layer_norm', True),
            last_layer_norm=getattr(config, 'last_layer_norm', True),
            layer_norm_eps=getattr(config, 'layer_norm_eps', 1e-12),
            checkpointing=checkpointing,
            dtype=dtype,
        )
        
        # Load original model to get weights
        if quantization == '4bit':
            from .quantization import load_model_4bit
            model = load_model_4bit(model, model_name_or_path, device, trust_remote_code)
        elif quantization == '8bit':
            from .quantization import load_model_8bit
            model = load_model_8bit(model, model_name_or_path, device, trust_remote_code)
        else:
            # Load weights from HuggingFace model (use safetensors to avoid torch.load vulnerability CVE-2025-32434)
            hf_model = AutoModel.from_pretrained(
                model_name_or_path,
                trust_remote_code=trust_remote_code,
                use_safetensors=True,
            )
            
            # Transfer weights
            model = cls._load_weights_from_hf(model, hf_model, dtype)
            del hf_model
            
            model = model.to(device)
        
        # Store configuration for get_config()
        model._model_name_or_path = model_name_or_path
        model._quantization = quantization
        model._device_str = str(device)
        
        # Log configuration if verbose
        if verbose:
            config = model.get_config()
            from . import _log_model_config
            _log_model_config(config, verbose=True)
        
        return model
    
    @classmethod
    def _load_weights_from_hf(
        cls,
        model: 'EfficientGENALM',
        hf_model: nn.Module,
        dtype: torch.dtype,
    ) -> 'EfficientGENALM':
        """
        Transfer weights from HuggingFace model to efficient model.
        """
        hf_state = hf_model.state_dict()
        
        # Map HF keys to efficient model keys
        with torch.no_grad():
            # Embeddings
            model.embeddings.word_embeddings.weight.copy_(
                hf_state['bert.embeddings.word_embeddings.weight'].to(dtype)
            )
            model.embeddings.position_embeddings.weight.copy_(
                hf_state['bert.embeddings.position_embeddings.weight'].to(dtype)
            )
            model.embeddings.token_type_embeddings.weight.copy_(
                hf_state['bert.embeddings.token_type_embeddings.weight'].to(dtype)
            )
            model.embeddings.LayerNorm.weight.copy_(
                hf_state['bert.embeddings.LayerNorm.weight'].to(dtype)
            )
            model.embeddings.LayerNorm.bias.copy_(
                hf_state['bert.embeddings.LayerNorm.bias'].to(dtype)
            )
            
            # Encoder layers
            for i, layer in enumerate(model.encoder.layer):
                prefix = f'bert.encoder.layer.{i}'
                
                # Attention
                if model.pre_layer_norm:
                    # Pre-LN attention norm
                    if f'{prefix}.attention.self.pre_attention_ln.weight' in hf_state:
                        norm_key = f'{prefix}.attention.self.pre_attention_ln'
                    else:
                        norm_key = f'{prefix}.pre_attention_ln'
                    
                    if f'{norm_key}.weight' in hf_state:
                        layer.attention.attention_norm.weight.copy_(
                            hf_state[f'{norm_key}.weight'].to(dtype)
                        )
                        layer.attention.attention_norm.bias.copy_(
                            hf_state[f'{norm_key}.bias'].to(dtype)
                        )
                
                # Q, K, V projections
                layer.attention.self.query.weight.copy_(
                    hf_state[f'{prefix}.attention.self.query.weight'].to(dtype)
                )
                layer.attention.self.query.bias.copy_(
                    hf_state[f'{prefix}.attention.self.query.bias'].to(dtype)
                )
                layer.attention.self.key.weight.copy_(
                    hf_state[f'{prefix}.attention.self.key.weight'].to(dtype)
                )
                layer.attention.self.key.bias.copy_(
                    hf_state[f'{prefix}.attention.self.key.bias'].to(dtype)
                )
                layer.attention.self.value.weight.copy_(
                    hf_state[f'{prefix}.attention.self.value.weight'].to(dtype)
                )
                layer.attention.self.value.bias.copy_(
                    hf_state[f'{prefix}.attention.self.value.bias'].to(dtype)
                )
                
                # Output projection
                layer.attention.output.weight.copy_(
                    hf_state[f'{prefix}.attention.output.dense.weight'].to(dtype)
                )
                layer.attention.output.bias.copy_(
                    hf_state[f'{prefix}.attention.output.dense.bias'].to(dtype)
                )
                
                # Post-LN for attention
                if not model.pre_layer_norm:
                    layer.attention.LayerNorm.weight.copy_(
                        hf_state[f'{prefix}.attention.output.LayerNorm.weight'].to(dtype)
                    )
                    layer.attention.LayerNorm.bias.copy_(
                        hf_state[f'{prefix}.attention.output.LayerNorm.bias'].to(dtype)
                    )
                
                # FFN norm (Pre-LN)
                if model.pre_layer_norm:
                    if f'{prefix}.post_attention_ln.weight' in hf_state:
                        layer.ffn_norm.weight.copy_(
                            hf_state[f'{prefix}.post_attention_ln.weight'].to(dtype)
                        )
                        layer.ffn_norm.bias.copy_(
                            hf_state[f'{prefix}.post_attention_ln.bias'].to(dtype)
                        )
                
                # FFN
                layer.intermediate.dense.weight.copy_(
                    hf_state[f'{prefix}.intermediate.dense.weight'].to(dtype)
                )
                layer.intermediate.dense.bias.copy_(
                    hf_state[f'{prefix}.intermediate.dense.bias'].to(dtype)
                )
                layer.output.dense.weight.copy_(
                    hf_state[f'{prefix}.output.dense.weight'].to(dtype)
                )
                layer.output.dense.bias.copy_(
                    hf_state[f'{prefix}.output.dense.bias'].to(dtype)
                )
                
                # Post-LN for FFN
                if not model.pre_layer_norm:
                    layer.output.LayerNorm.weight.copy_(
                        hf_state[f'{prefix}.output.LayerNorm.weight'].to(dtype)
                    )
                    layer.output.LayerNorm.bias.copy_(
                        hf_state[f'{prefix}.output.LayerNorm.bias'].to(dtype)
                    )
            
            # Final LayerNorm (Pre-LN)
            if model.pre_layer_norm and hasattr(model.encoder, 'final_layer_norm'):
                if 'bert.encoder.last_layer_ln.weight' in hf_state:
                    model.encoder.final_layer_norm.weight.copy_(
                        hf_state['bert.encoder.last_layer_ln.weight'].to(dtype)
                    )
                    model.encoder.final_layer_norm.bias.copy_(
                        hf_state['bert.encoder.last_layer_ln.bias'].to(dtype)
                    )
            
            # Pooler
            if 'bert.pooler.dense.weight' in hf_state:
                model.pooler.dense.weight.copy_(
                    hf_state['bert.pooler.dense.weight'].to(dtype)
                )
                model.pooler.dense.bias.copy_(
                    hf_state['bert.pooler.dense.bias'].to(dtype)
                )
                model._pooler_loaded = True
            else:
                # Pooler weights not found - get_pooled_output will use raw CLS token
                import warnings
                warnings.warn(
                    f"Pooler weights not found in pretrained model. "
                    f"get_pooled_output() will return raw CLS token instead of pooled output. "
                    f"This is expected for models without a pooler (e.g., GENA-LM MLM models).",
                    UserWarning
                )
            
            # LM Head
            if 'cls.predictions.transform.dense.weight' in hf_state:
                model.lm_head.dense.weight.copy_(
                    hf_state['cls.predictions.transform.dense.weight'].to(dtype)
                )
                model.lm_head.dense.bias.copy_(
                    hf_state['cls.predictions.transform.dense.bias'].to(dtype)
                )
                model.lm_head.layer_norm.weight.copy_(
                    hf_state['cls.predictions.transform.LayerNorm.weight'].to(dtype)
                )
                model.lm_head.layer_norm.bias.copy_(
                    hf_state['cls.predictions.transform.LayerNorm.bias'].to(dtype)
                )
                model.lm_head.decoder.weight.copy_(
                    hf_state['cls.predictions.decoder.weight'].to(dtype)
                )
                model.lm_head.decoder.bias.copy_(
                    hf_state['cls.predictions.decoder.bias'].to(dtype)
                )
        
        return model
    
    # ==================== Head-Only Fine-Tuning Methods ====================
    
    def freeze_backbone(self) -> 'EfficientGENALM':
        """
        Freeze all backbone parameters (embeddings + encoder).
        
        Only the LM head, pooler, and any added classification/regression heads
        remain trainable. This is useful for head-only fine-tuning.
        
        Returns:
            self for chaining.
            
        Example:
            >>> model = EfficientGENALM.from_pretrained(...)
            >>> model.freeze_backbone()
            >>> model.add_classification_head(num_classes=2)
            >>> # Only the head is trainable
        """
        # Freeze embeddings
        for param in self.embeddings.parameters():
            param.requires_grad_(False)
        
        # Freeze encoder
        for param in self.encoder.parameters():
            param.requires_grad_(False)
        
        return self
    
    def unfreeze_backbone(self) -> 'EfficientGENALM':
        """
        Unfreeze all backbone parameters.
        
        Returns:
            self for chaining.
        """
        for param in self.embeddings.parameters():
            param.requires_grad_(True)
        
        for param in self.encoder.parameters():
            param.requires_grad_(True)
        
        return self
    
    def add_classification_head(
        self,
        num_classes: int,
        pooling: str = 'cls',
        hidden_dropout: float = 0.1,
        hidden_size: Optional[int] = None,
    ) -> 'EfficientGENALM':
        """
        Add a classification head for downstream tasks.
        
        Args:
            num_classes: Number of output classes.
            pooling: Pooling strategy ('cls', 'mean', 'attention').
            hidden_dropout: Dropout probability before classifier.
            hidden_size: Optional intermediate hidden size. If None, uses model hidden size.
            
        Returns:
            self for chaining.
            
        Example:
            >>> model = EfficientGENALM.from_pretrained(...)
            >>> model.freeze_backbone()
            >>> model.add_classification_head(num_classes=2)
        """
        from .pooling import get_pooling
        
        if not hasattr(self, 'task_pooler') or self.task_pooler is None:
            self.task_pooler = get_pooling(pooling, self.hidden_size)
        
        intermediate_size = hidden_size or self.hidden_size
        
        self.classifier = nn.Sequential(
            nn.Dropout(hidden_dropout),
            nn.Linear(self.hidden_size, intermediate_size),
            nn.Tanh(),
            nn.Dropout(hidden_dropout),
            nn.Linear(intermediate_size, num_classes),
        )
        
        # Move to same device as model
        device = next(self.parameters()).device
        self.task_pooler = self.task_pooler.to(device)
        self.classifier = self.classifier.to(device)
        
        return self
    
    def add_regression_head(
        self,
        num_outputs: int = 1,
        pooling: str = 'cls',
        hidden_dropout: float = 0.1,
        hidden_size: Optional[int] = None,
    ) -> 'EfficientGENALM':
        """
        Add a regression head for downstream tasks.
        
        Args:
            num_outputs: Number of output values.
            pooling: Pooling strategy ('cls', 'mean', 'attention').
            hidden_dropout: Dropout probability before regressor.
            hidden_size: Optional intermediate hidden size.
            
        Returns:
            self for chaining.
        """
        from .pooling import get_pooling
        
        if not hasattr(self, 'task_pooler') or self.task_pooler is None:
            self.task_pooler = get_pooling(pooling, self.hidden_size)
        
        intermediate_size = hidden_size or self.hidden_size
        
        self.regressor = nn.Sequential(
            nn.Dropout(hidden_dropout),
            nn.Linear(self.hidden_size, intermediate_size),
            nn.Tanh(),
            nn.Dropout(hidden_dropout),
            nn.Linear(intermediate_size, num_outputs),
        )
        
        device = next(self.parameters()).device
        self.task_pooler = self.task_pooler.to(device)
        self.regressor = self.regressor.to(device)
        
        return self
    
    def forward_classification(
        self,
        input_ids: Tensor,
        pad_args: Optional[Tuple[Tensor, int]] = None,
        attention_mask: Optional[Tensor] = None,
        lora_names: Optional[List[str]] = None,
    ) -> Tensor:
        """
        Forward pass for classification task.
        
        Args:
            input_ids: Token IDs.
            pad_args: (cu_seqlens, max_seqlen) for unpadded input.
            attention_mask: Attention mask.
            lora_names: LoRA adapter names.
            
        Returns:
            Classification logits of shape (batch_size, num_classes).
        """
        if not hasattr(self, 'classifier'):
            raise RuntimeError("Call add_classification_head() first")
        
        hidden_states = self.forward_representation(
            input_ids,
            pad_args=pad_args,
            attention_mask=attention_mask,
            lora_names=lora_names,
            pad_output=True,
        )
        
        # Pool to sequence level
        if pad_args is not None:
            cu_seqlens, _ = pad_args
            pooled = self.task_pooler(hidden_states, cu_seqlens=cu_seqlens)
        else:
            pooled = self.task_pooler(hidden_states, attention_mask=attention_mask)
        
        return self.classifier(pooled)
    
    def forward_regression(
        self,
        input_ids: Tensor,
        pad_args: Optional[Tuple[Tensor, int]] = None,
        attention_mask: Optional[Tensor] = None,
        lora_names: Optional[List[str]] = None,
    ) -> Tensor:
        """
        Forward pass for regression task.
        
        Args:
            input_ids: Token IDs.
            pad_args: (cu_seqlens, max_seqlen) for unpadded input.
            attention_mask: Attention mask.
            lora_names: LoRA adapter names.
            
        Returns:
            Regression outputs of shape (batch_size, num_outputs).
        """
        if not hasattr(self, 'regressor'):
            raise RuntimeError("Call add_regression_head() first")
        
        hidden_states = self.forward_representation(
            input_ids,
            pad_args=pad_args,
            attention_mask=attention_mask,
            lora_names=lora_names,
            pad_output=True,
        )
        
        if pad_args is not None:
            cu_seqlens, _ = pad_args
            pooled = self.task_pooler(hidden_states, cu_seqlens=cu_seqlens)
        else:
            pooled = self.task_pooler(hidden_states, attention_mask=attention_mask)
        
        return self.regressor(pooled)
    
    def trainable_parameters(self) -> int:
        """Return number of trainable parameters."""
        return count_parameters(self, trainable_only=True)
    
    def total_parameters(self) -> int:
        """Return total number of parameters."""
        return count_parameters(self, trainable_only=False)
    
    def get_config(self) -> 'ModelConfig':
        """
        Get the current model configuration.
        
        Returns:
            ModelConfig dataclass with all configuration details.
            
        Example:
            >>> model = EfficientGENALM.from_pretrained('genalm-110m', device='cuda')
            >>> config = model.get_config()
            >>> print(config)
            ModelConfig:
              Model: genalm-110m (genalm)
              Precision: bf16
              FlashAttention: True
              ...
        """
        # Import here to avoid circular imports
        from . import ModelConfig
        
        # Determine model alias from model name
        model_alias = 'genalm-unknown'
        if self._model_name_or_path:
            if 'bert-base' in self._model_name_or_path.lower():
                model_alias = 'genalm-110m'
            elif 'bert-large' in self._model_name_or_path.lower():
                model_alias = 'genalm-336m'
        
        # Determine precision
        if self._quantization == '4bit':
            precision = '4bit'
        elif self._quantization == '8bit':
            precision = '8bit'
        else:
            # Check dtype of a parameter
            sample_param = next(self.parameters(), None)
            if sample_param is not None:
                if sample_param.dtype == torch.bfloat16:
                    precision = 'bf16'
                elif sample_param.dtype == torch.float16:
                    precision = 'fp16'
                else:
                    precision = 'fp32'
            else:
                precision = 'bf16'
        
        return ModelConfig(
            model_alias=model_alias,
            model_name=self._model_name_or_path or 'unknown',
            model_type='genalm',
            precision=precision,
            quantization_strategy=None,  # GENALM doesn't use conservative/aggressive
            use_flash_attention=True,  # EfficientGENALM always uses FlashAttention
            use_checkpointing=self.checkpointing,
            use_lora=self.lora_config is not None,
            lora_rank=self.lora_config.get('rank') if self.lora_config else None,
            device=self._device_str,
            num_parameters=self.total_parameters(),
            trainable_parameters=self.trainable_parameters(),
        )


# =============================================================================
# VanillaGENALM - Standard PyTorch implementation for benchmarking
# =============================================================================

class VanillaGENALMSelfAttention(nn.Module):
    """
    Standard PyTorch self-attention for GENA-LM.
    Uses PyTorch's scaled_dot_product_attention for efficiency.
    """
    
    def __init__(
        self,
        hidden_size: int,
        num_attention_heads: int,
        attention_probs_dropout_prob: float = 0.0,
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        self.num_attention_heads = num_attention_heads
        self.attention_head_size = hidden_size // num_attention_heads
        self.all_head_size = self.num_attention_heads * self.attention_head_size
        
        self.query = nn.Linear(hidden_size, self.all_head_size, dtype=dtype)
        self.key = nn.Linear(hidden_size, self.all_head_size, dtype=dtype)
        self.value = nn.Linear(hidden_size, self.all_head_size, dtype=dtype)
        
        self.dropout_p = attention_probs_dropout_prob
    
    def transpose_for_scores(self, x: Tensor) -> Tensor:
        """Reshape for multi-head attention: (B, L, H) -> (B, heads, L, head_size)"""
        new_shape = x.size()[:-1] + (self.num_attention_heads, self.attention_head_size)
        x = x.view(new_shape)
        return x.permute(0, 2, 1, 3)
    
    def forward(
        self,
        hidden_states: Tensor,
        attention_mask: Optional[Tensor] = None,
    ) -> Tensor:
        query_layer = self.transpose_for_scores(self.query(hidden_states))
        key_layer = self.transpose_for_scores(self.key(hidden_states))
        value_layer = self.transpose_for_scores(self.value(hidden_states))
        
        # Use PyTorch's efficient SDPA
        dropout_p = self.dropout_p if self.training else 0.0
        
        # Convert attention mask to additive mask for SDPA
        attn_mask = None
        if attention_mask is not None:
            # attention_mask: (B, L) -> (B, 1, 1, L) additive mask
            attn_mask = attention_mask.unsqueeze(1).unsqueeze(2)
            attn_mask = (1.0 - attn_mask.float()) * torch.finfo(hidden_states.dtype).min
            attn_mask = attn_mask.to(hidden_states.dtype)
        
        context_layer = F.scaled_dot_product_attention(
            query_layer, key_layer, value_layer,
            attn_mask=attn_mask,
            dropout_p=dropout_p,
            is_causal=False,
        )
        
        # Reshape back: (B, heads, L, head_size) -> (B, L, H)
        context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
        new_shape = context_layer.size()[:-2] + (self.all_head_size,)
        context_layer = context_layer.view(new_shape)
        
        return context_layer


class VanillaGENALMAttention(nn.Module):
    """
    GENA-LM attention block with Pre-LN support.
    """
    
    def __init__(
        self,
        hidden_size: int,
        num_attention_heads: int,
        attention_probs_dropout_prob: float = 0.0,
        hidden_dropout_prob: float = 0.1,
        layer_norm_eps: float = 1e-12,
        pre_layer_norm: bool = True,
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        self.pre_layer_norm = pre_layer_norm
        
        # Pre-LN: LayerNorm before attention
        if pre_layer_norm:
            self.attention_norm = nn.LayerNorm(hidden_size, eps=layer_norm_eps, dtype=dtype)
        
        self.self = VanillaGENALMSelfAttention(
            hidden_size=hidden_size,
            num_attention_heads=num_attention_heads,
            attention_probs_dropout_prob=attention_probs_dropout_prob,
            dtype=dtype,
        )
        
        self.output = nn.Linear(hidden_size, hidden_size, dtype=dtype)
        self.dropout = nn.Dropout(hidden_dropout_prob)
        
        # Post-LN: LayerNorm after attention
        if not pre_layer_norm:
            self.LayerNorm = nn.LayerNorm(hidden_size, eps=layer_norm_eps, dtype=dtype)
    
    def forward(
        self,
        hidden_states: Tensor,
        attention_mask: Optional[Tensor] = None,
    ) -> Tensor:
        residual = hidden_states
        
        # Pre-LN: normalize before attention
        if self.pre_layer_norm:
            hidden_states = self.attention_norm(hidden_states)
        
        # Self-attention
        attn_output = self.self(hidden_states, attention_mask)
        
        # Output projection
        attn_output = self.output(attn_output)
        attn_output = self.dropout(attn_output)
        
        # Residual connection
        if self.pre_layer_norm:
            hidden_states = residual + attn_output
        else:
            hidden_states = self.LayerNorm(residual + attn_output)
        
        return hidden_states


class VanillaGENALMLayer(nn.Module):
    """
    Single GENA-LM transformer layer with Pre-LN support.
    """
    
    def __init__(
        self,
        hidden_size: int,
        num_attention_heads: int,
        intermediate_size: int,
        attention_probs_dropout_prob: float = 0.0,
        hidden_dropout_prob: float = 0.1,
        layer_norm_eps: float = 1e-12,
        pre_layer_norm: bool = True,
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        self.pre_layer_norm = pre_layer_norm
        
        self.attention = VanillaGENALMAttention(
            hidden_size=hidden_size,
            num_attention_heads=num_attention_heads,
            attention_probs_dropout_prob=attention_probs_dropout_prob,
            hidden_dropout_prob=hidden_dropout_prob,
            layer_norm_eps=layer_norm_eps,
            pre_layer_norm=pre_layer_norm,
            dtype=dtype,
        )
        
        # Pre-LN: FFN norm before FFN
        if pre_layer_norm:
            self.ffn_norm = nn.LayerNorm(hidden_size, eps=layer_norm_eps, dtype=dtype)
        
        # FFN
        self.intermediate = nn.Linear(hidden_size, intermediate_size, dtype=dtype)
        self.output_dense = nn.Linear(intermediate_size, hidden_size, dtype=dtype)
        self.output_dropout = nn.Dropout(hidden_dropout_prob)
        
        # Post-LN: LayerNorm after FFN
        if not pre_layer_norm:
            self.output_LayerNorm = nn.LayerNorm(hidden_size, eps=layer_norm_eps, dtype=dtype)
    
    def forward(
        self,
        hidden_states: Tensor,
        attention_mask: Optional[Tensor] = None,
    ) -> Tensor:
        # Attention
        hidden_states = self.attention(hidden_states, attention_mask)
        
        # FFN
        residual = hidden_states
        
        if self.pre_layer_norm:
            hidden_states = self.ffn_norm(hidden_states)
        
        hidden_states = self.intermediate(hidden_states)
        hidden_states = F.gelu(hidden_states)
        hidden_states = self.output_dense(hidden_states)
        hidden_states = self.output_dropout(hidden_states)
        
        if self.pre_layer_norm:
            hidden_states = residual + hidden_states
        else:
            hidden_states = self.output_LayerNorm(residual + hidden_states)
        
        return hidden_states


class VanillaGENALMEncoder(nn.Module):
    """
    GENA-LM encoder with Pre-LN support.
    """
    
    def __init__(
        self,
        num_hidden_layers: int,
        hidden_size: int,
        num_attention_heads: int,
        intermediate_size: int,
        attention_probs_dropout_prob: float = 0.0,
        hidden_dropout_prob: float = 0.1,
        layer_norm_eps: float = 1e-12,
        pre_layer_norm: bool = True,
        last_layer_norm: bool = True,
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        self.pre_layer_norm = pre_layer_norm
        
        self.layer = nn.ModuleList([
            VanillaGENALMLayer(
                hidden_size=hidden_size,
                num_attention_heads=num_attention_heads,
                intermediate_size=intermediate_size,
                attention_probs_dropout_prob=attention_probs_dropout_prob,
                hidden_dropout_prob=hidden_dropout_prob,
                layer_norm_eps=layer_norm_eps,
                pre_layer_norm=pre_layer_norm,
                dtype=dtype,
            )
            for _ in range(num_hidden_layers)
        ])
        
        # Final LayerNorm for Pre-LN
        if pre_layer_norm and last_layer_norm:
            self.final_layer_norm = nn.LayerNorm(hidden_size, eps=layer_norm_eps, dtype=dtype)
        else:
            self.final_layer_norm = None
    
    def forward(
        self,
        hidden_states: Tensor,
        attention_mask: Optional[Tensor] = None,
    ) -> Tensor:
        for layer_module in self.layer:
            hidden_states = layer_module(hidden_states, attention_mask)
        
        if self.final_layer_norm is not None:
            hidden_states = self.final_layer_norm(hidden_states)
        
        return hidden_states


class VanillaGENALM(nn.Module):
    """
    Standard PyTorch implementation of GENA-LM (without FlashAttention).
    
    This serves as a baseline for benchmarking against EfficientGENALM.
    Uses standard PyTorch SDPA attention with proper Pre-LN architecture.
    
    Note: Model is created in the specified dtype directly.
    """
    
    def __init__(
        self,
        vocab_size: int = 32000,
        hidden_size: int = 768,
        num_hidden_layers: int = 12,
        num_attention_heads: int = 12,
        intermediate_size: int = 3072,
        max_position_embeddings: int = 512,
        type_vocab_size: int = 2,
        hidden_dropout_prob: float = 0.1,
        attention_probs_dropout_prob: float = 0.0,
        pad_token_id: int = 0,
        pre_layer_norm: bool = True,
        last_layer_norm: bool = True,
        layer_norm_eps: float = 1e-12,
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.intermediate_size = intermediate_size
        self.max_position_embeddings = max_position_embeddings
        self.pad_token_id = pad_token_id
        self.pre_layer_norm = pre_layer_norm
        
        # Embeddings
        self.embeddings = BertEmbeddings(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            max_position_embeddings=max_position_embeddings,
            type_vocab_size=type_vocab_size,
            pad_token_id=pad_token_id,
            layer_norm_eps=layer_norm_eps,
            hidden_dropout_prob=hidden_dropout_prob,
            dtype=dtype,
        )
        
        # Encoder
        self.encoder = VanillaGENALMEncoder(
            num_hidden_layers=num_hidden_layers,
            hidden_size=hidden_size,
            num_attention_heads=num_attention_heads,
            intermediate_size=intermediate_size,
            attention_probs_dropout_prob=attention_probs_dropout_prob,
            hidden_dropout_prob=hidden_dropout_prob,
            layer_norm_eps=layer_norm_eps,
            pre_layer_norm=pre_layer_norm,
            last_layer_norm=last_layer_norm,
            dtype=dtype,
        )
        
        # Pooler
        self.pooler = BertPooler(hidden_size, dtype=dtype)
        
        # LM Head
        self.lm_head = BertLMHead(
            hidden_size=hidden_size,
            vocab_size=vocab_size,
            layer_norm_eps=layer_norm_eps,
            dtype=dtype,
        )
    
    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Optional[Tensor] = None,
        token_type_ids: Optional[Tensor] = None,
        position_ids: Optional[Tensor] = None,
        output_hidden_states: bool = False,
    ) -> Any:
        """
        Forward pass compatible with HuggingFace API.
        
        Args:
            input_ids: Token IDs of shape (batch_size, seq_len).
            attention_mask: Attention mask of shape (batch_size, seq_len).
            token_type_ids: Token type IDs.
            position_ids: Position IDs.
            output_hidden_states: Whether to return hidden states (ignored).
            
        Returns:
            Object with logits, last_hidden_state, and pooler_output attributes.
        """
        if attention_mask is None:
            attention_mask = input_ids.ne(self.pad_token_id).float()
        
        # Embeddings
        hidden_states = self.embeddings(
            input_ids,
            position_ids=position_ids,
            token_type_ids=token_type_ids,
        )
        
        # Encoder
        hidden_states = self.encoder(hidden_states, attention_mask)
        
        # Pooler
        pooler_output = self.pooler(hidden_states)
        
        # LM Head
        logits = self.lm_head(hidden_states)
        
        # Return HF-compatible output
        class Output:
            pass
        
        output = Output()
        output.last_hidden_state = hidden_states
        output.pooler_output = pooler_output
        output.logits = logits
        
        return output
    
    def forward_representation(
        self,
        input_ids: Tensor,
        attention_mask: Optional[Tensor] = None,
        position_ids: Optional[Tensor] = None,
    ) -> Tensor:
        """Get sequence representations (same interface as EfficientGENALM)."""
        if attention_mask is None:
            attention_mask = input_ids.ne(self.pad_token_id).float()
        
        hidden_states = self.embeddings(input_ids, position_ids=position_ids)
        hidden_states = self.encoder(hidden_states, attention_mask)
        return hidden_states
    
    def total_parameters(self) -> int:
        """Return total number of parameters."""
        return count_parameters(self, trainable_only=False)
    
    @classmethod
    def from_pretrained(
        cls,
        model_name_or_path: str = 'AIRI-Institute/gena-lm-bert-base-t2t-multi',
        device: str = 'cpu',
        dtype: torch.dtype = torch.bfloat16,
        trust_remote_code: bool = True,
    ) -> 'VanillaGENALM':
        """
        Load pretrained GENA-LM model with standard PyTorch attention.
        
        Properly handles GENA-LM's Pre-LN architecture by loading weights
        from the correct checkpoint keys.
        
        Supported models:
        - AIRI-Institute/gena-lm-bert-base-t2t-multi (110M)
        - AIRI-Institute/gena-lm-bert-large-t2t (336M)
        
        Args:
            model_name_or_path: HuggingFace model name or local path.
            device: Device to load model to.
            dtype: Data type for model parameters.
            trust_remote_code: Allow custom model code.
            
        Returns:
            VanillaGENALM model instance.
        """
        from transformers import AutoConfig, AutoModel
        
        # Load config
        config = AutoConfig.from_pretrained(
            model_name_or_path, 
            trust_remote_code=trust_remote_code
        )
        
        # Create model with correct architecture
        model = cls(
            vocab_size=config.vocab_size,
            hidden_size=config.hidden_size,
            num_hidden_layers=config.num_hidden_layers,
            num_attention_heads=config.num_attention_heads,
            intermediate_size=config.intermediate_size,
            max_position_embeddings=config.max_position_embeddings,
            type_vocab_size=getattr(config, 'type_vocab_size', 2),
            hidden_dropout_prob=config.hidden_dropout_prob,
            attention_probs_dropout_prob=config.attention_probs_dropout_prob,
            pad_token_id=config.pad_token_id,
            pre_layer_norm=getattr(config, 'pre_layer_norm', True),
            last_layer_norm=getattr(config, 'last_layer_norm', True),
            layer_norm_eps=getattr(config, 'layer_norm_eps', 1e-12),
            dtype=dtype,
        )
        
        # Load HuggingFace model to get weights (use safetensors)
        hf_model = AutoModel.from_pretrained(
            model_name_or_path,
            trust_remote_code=trust_remote_code,
            use_safetensors=True,
        )
        
        # Transfer weights
        model = cls._load_weights_from_hf(model, hf_model, dtype)
        del hf_model
        
        # Move to device
        model = model.to(device)
        
        return model
    
    @classmethod
    def _load_weights_from_hf(
        cls,
        model: 'VanillaGENALM',
        hf_model: nn.Module,
        dtype: torch.dtype,
    ) -> 'VanillaGENALM':
        """
        Transfer weights from HuggingFace model to VanillaGENALM.
        Properly handles Pre-LN architecture weight mapping.
        """
        hf_state = hf_model.state_dict()
        
        with torch.no_grad():
            # Embeddings
            model.embeddings.word_embeddings.weight.copy_(
                hf_state['bert.embeddings.word_embeddings.weight'].to(dtype)
            )
            model.embeddings.position_embeddings.weight.copy_(
                hf_state['bert.embeddings.position_embeddings.weight'].to(dtype)
            )
            model.embeddings.token_type_embeddings.weight.copy_(
                hf_state['bert.embeddings.token_type_embeddings.weight'].to(dtype)
            )
            model.embeddings.LayerNorm.weight.copy_(
                hf_state['bert.embeddings.LayerNorm.weight'].to(dtype)
            )
            model.embeddings.LayerNorm.bias.copy_(
                hf_state['bert.embeddings.LayerNorm.bias'].to(dtype)
            )
            
            # Encoder layers
            for i, layer in enumerate(model.encoder.layer):
                prefix = f'bert.encoder.layer.{i}'
                
                # Pre-LN attention norm
                if model.pre_layer_norm:
                    # Try both possible key formats
                    if f'{prefix}.attention.self.pre_attention_ln.weight' in hf_state:
                        norm_key = f'{prefix}.attention.self.pre_attention_ln'
                    else:
                        norm_key = f'{prefix}.pre_attention_ln'
                    
                    if f'{norm_key}.weight' in hf_state:
                        layer.attention.attention_norm.weight.copy_(
                            hf_state[f'{norm_key}.weight'].to(dtype)
                        )
                        layer.attention.attention_norm.bias.copy_(
                            hf_state[f'{norm_key}.bias'].to(dtype)
                        )
                
                # Q, K, V projections
                layer.attention.self.query.weight.copy_(
                    hf_state[f'{prefix}.attention.self.query.weight'].to(dtype)
                )
                layer.attention.self.query.bias.copy_(
                    hf_state[f'{prefix}.attention.self.query.bias'].to(dtype)
                )
                layer.attention.self.key.weight.copy_(
                    hf_state[f'{prefix}.attention.self.key.weight'].to(dtype)
                )
                layer.attention.self.key.bias.copy_(
                    hf_state[f'{prefix}.attention.self.key.bias'].to(dtype)
                )
                layer.attention.self.value.weight.copy_(
                    hf_state[f'{prefix}.attention.self.value.weight'].to(dtype)
                )
                layer.attention.self.value.bias.copy_(
                    hf_state[f'{prefix}.attention.self.value.bias'].to(dtype)
                )
                
                # Output projection
                layer.attention.output.weight.copy_(
                    hf_state[f'{prefix}.attention.output.dense.weight'].to(dtype)
                )
                layer.attention.output.bias.copy_(
                    hf_state[f'{prefix}.attention.output.dense.bias'].to(dtype)
                )
                
                # Post-LN for attention (only for Post-LN models)
                if not model.pre_layer_norm:
                    layer.attention.LayerNorm.weight.copy_(
                        hf_state[f'{prefix}.attention.output.LayerNorm.weight'].to(dtype)
                    )
                    layer.attention.LayerNorm.bias.copy_(
                        hf_state[f'{prefix}.attention.output.LayerNorm.bias'].to(dtype)
                    )
                
                # Pre-LN FFN norm
                if model.pre_layer_norm:
                    if f'{prefix}.post_attention_ln.weight' in hf_state:
                        layer.ffn_norm.weight.copy_(
                            hf_state[f'{prefix}.post_attention_ln.weight'].to(dtype)
                        )
                        layer.ffn_norm.bias.copy_(
                            hf_state[f'{prefix}.post_attention_ln.bias'].to(dtype)
                        )
                
                # FFN
                layer.intermediate.weight.copy_(
                    hf_state[f'{prefix}.intermediate.dense.weight'].to(dtype)
                )
                layer.intermediate.bias.copy_(
                    hf_state[f'{prefix}.intermediate.dense.bias'].to(dtype)
                )
                layer.output_dense.weight.copy_(
                    hf_state[f'{prefix}.output.dense.weight'].to(dtype)
                )
                layer.output_dense.bias.copy_(
                    hf_state[f'{prefix}.output.dense.bias'].to(dtype)
                )
                
                # Post-LN for FFN (only for Post-LN models)
                if not model.pre_layer_norm:
                    layer.output_LayerNorm.weight.copy_(
                        hf_state[f'{prefix}.output.LayerNorm.weight'].to(dtype)
                    )
                    layer.output_LayerNorm.bias.copy_(
                        hf_state[f'{prefix}.output.LayerNorm.bias'].to(dtype)
                    )
            
            # Final LayerNorm (Pre-LN)
            if model.pre_layer_norm and model.encoder.final_layer_norm is not None:
                if 'bert.encoder.last_layer_ln.weight' in hf_state:
                    model.encoder.final_layer_norm.weight.copy_(
                        hf_state['bert.encoder.last_layer_ln.weight'].to(dtype)
                    )
                    model.encoder.final_layer_norm.bias.copy_(
                        hf_state['bert.encoder.last_layer_ln.bias'].to(dtype)
                    )
            
            # Pooler
            if 'bert.pooler.dense.weight' in hf_state:
                model.pooler.dense.weight.copy_(
                    hf_state['bert.pooler.dense.weight'].to(dtype)
                )
                model.pooler.dense.bias.copy_(
                    hf_state['bert.pooler.dense.bias'].to(dtype)
                )
            
            # LM Head
            if 'cls.predictions.transform.dense.weight' in hf_state:
                model.lm_head.dense.weight.copy_(
                    hf_state['cls.predictions.transform.dense.weight'].to(dtype)
                )
                model.lm_head.dense.bias.copy_(
                    hf_state['cls.predictions.transform.dense.bias'].to(dtype)
                )
                model.lm_head.layer_norm.weight.copy_(
                    hf_state['cls.predictions.transform.LayerNorm.weight'].to(dtype)
                )
                model.lm_head.layer_norm.bias.copy_(
                    hf_state['cls.predictions.transform.LayerNorm.bias'].to(dtype)
                )
                model.lm_head.decoder.weight.copy_(
                    hf_state['cls.predictions.decoder.weight'].to(dtype)
                )
                model.lm_head.decoder.bias.copy_(
                    hf_state['cls.predictions.decoder.bias'].to(dtype)
                )
        
        return model
