"""
Efficient Nucleotide Transformer (NT) model implementation.

Wraps the Nucleotide Transformer DNA language models with optimizations:
- FlashAttention for O(n) memory
- Rotary Position Embeddings (RoPE)
- SwiGLU activation
- Partition-Attention for variable-length sequences
- LoRA adapters for parameter-efficient fine-tuning
- 4-bit/8-bit quantization
- Activation checkpointing

Supported Models:
- InstaDeepAI/nucleotide-transformer-500m-human-ref (NT-v1, recommended)
- InstaDeepAI/nucleotide-transformer-2.5b-multi-species (NT 2.5B)
"""

from typing import Optional, Tuple, List, Dict, Any, Union
import math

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

from .nt_attention import FlashNTEncoder, compute_unpadded_position_ids
from .lora import (
    LoRA, 
    mark_only_lora_as_trainable, 
    lora_state_dict,
    save_lora as _save_lora,
    load_lora as _load_lora,
)
from .utils import import_checkpointing, count_parameters
from .model_utils import load_hf_weights


class NTEmbeddings(nn.Module):
    """
    Nucleotide Transformer embeddings: word embeddings only.
    
    NT models use RoPE instead of absolute positional embeddings,
    so we only need word embeddings here.
    
    Args:
        vocab_size: Size of vocabulary (4096 for NT-v1 500m, 4105 for NT 2.5B).
        hidden_size: Model hidden dimension.
        pad_token_id: Padding token ID.
        layer_norm_eps: LayerNorm epsilon.
        hidden_dropout_prob: Dropout probability.
        dtype: Data type for parameters.
    """
    
    def __init__(
        self,
        vocab_size: int,
        hidden_size: int,
        pad_token_id: int = 1,
        layer_norm_eps: float = 1e-5,
        hidden_dropout_prob: float = 0.0,
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        
        self.word_embeddings = nn.Embedding(
            vocab_size, hidden_size, padding_idx=pad_token_id, dtype=dtype
        )
        
        # Note: NT-v2 doesn't have embedding LayerNorm in the same place as BERT
        # The LayerNorm is typically part of the encoder layers (Pre-LN)
        self.dropout = nn.Dropout(hidden_dropout_prob)
    
    def forward(
        self,
        input_ids: Tensor,
    ) -> Tensor:
        """
        Compute embeddings for input tokens.
        
        Args:
            input_ids: Token IDs.
                - Padded: (batch_size, seq_len)
                - Unpadded: (total_tokens,)
            
        Returns:
            Embeddings tensor.
        """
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
            input_ids = torch.clamp(input_ids, min=0, max=vocab_size - 1)
        
        embeddings = self.word_embeddings(input_ids)
        embeddings = self.dropout(embeddings)
        
        return embeddings


class NTPooler(nn.Module):
    """NT pooler that takes [CLS] token representation."""
    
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


class NTLMHead(nn.Module):
    """NT language model head for masked token prediction."""
    
    def __init__(
        self,
        hidden_size: int,
        vocab_size: int,
        layer_norm_eps: float = 1e-5,
        use_bias: bool = False,
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        
        self.dense = nn.Linear(hidden_size, hidden_size, bias=use_bias, dtype=dtype)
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


class EfficientNT(nn.Module):
    """
    Efficient implementation of Nucleotide Transformer DNA language model.
    
    Features:
    - FlashAttention for O(n) memory attention
    - Rotary Position Embeddings (RoPE)
    - SwiGLU activation
    - Partition-Attention for variable-length sequences
    - LoRA adapters for parameter-efficient fine-tuning
    - 4-bit/8-bit quantization support
    - Activation checkpointing for training
    
    Supported Models:
    - InstaDeepAI/nucleotide-transformer-500m-human-ref (NT-v1, recommended)
    - InstaDeepAI/nucleotide-transformer-2.5b-multi-species (NT 2.5B)
    
    Args:
        vocab_size: Vocabulary size (4096 for NT-v1 500m, 4105 for 2.5B).
        hidden_size: Hidden dimension.
        num_hidden_layers: Number of transformer layers.
        num_attention_heads: Number of attention heads.
        intermediate_size: FFN intermediate size.
        max_position_embeddings: Maximum sequence length.
        hidden_dropout_prob: Dropout probability.
        attention_probs_dropout_prob: Attention dropout.
        pad_token_id: Padding token ID.
        layer_norm_eps: LayerNorm epsilon.
        rope_base: Base for RoPE frequency computation.
        use_bias: Whether to use bias in projections.
        checkpointing: Enable activation checkpointing.
        dtype: Data type for parameters.
        
    Example:
        >>> model = EfficientNT.from_pretrained(
        ...     'InstaDeepAI/nucleotide-transformer-500m-human-ref',
        ...     quantization='4bit',
        ...     device='cuda'
        ... )
        >>> tokens, cu_lens, max_len = tokenize_nt_unpad(['ATCGATCG'])
        >>> embeddings = model.forward_representation(tokens, (cu_lens, max_len))
    """
    
    def __init__(
        self,
        vocab_size: int = 4107,
        hidden_size: int = 1024,
        num_hidden_layers: int = 22,
        num_attention_heads: int = 16,
        intermediate_size: int = 4096,
        max_position_embeddings: int = 4096,
        hidden_dropout_prob: float = 0.0,
        attention_probs_dropout_prob: float = 0.0,
        pad_token_id: int = 1,
        layer_norm_eps: float = 1e-5,
        rope_base: float = 10000.0,
        use_bias: bool = False,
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
        self.checkpointing = checkpointing
        
        # Embeddings (word only, no positional since we use RoPE)
        self.embeddings = NTEmbeddings(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            pad_token_id=pad_token_id,
            layer_norm_eps=layer_norm_eps,
            hidden_dropout_prob=hidden_dropout_prob,
            dtype=dtype,
        )
        
        # Encoder with FlashAttention and RoPE
        self.encoder = FlashNTEncoder(
            num_hidden_layers=num_hidden_layers,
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
        
        # Pooler
        self.pooler = NTPooler(hidden_size, dtype=dtype)
        
        # LM Head
        self.lm_head = NTLMHead(
            hidden_size=hidden_size,
            vocab_size=vocab_size,
            layer_norm_eps=layer_norm_eps,
            use_bias=use_bias,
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
        self._quant_strategy = None
        self._device_str = 'cpu'
        
        # Track whether pooler weights were loaded from pretrained model
        # If not, get_pooled_output will use raw CLS token instead of pooler
        self._pooler_loaded = False
    
    def debug_parameters(self) -> Dict[str, int]:
        """
        Return parameter count breakdown by component for debugging.
        
        Use this to investigate parameter count differences between
        efficient and baseline implementations.
        """
        breakdown = {}
        for name, module in self.named_children():
            params = sum(p.numel() for p in module.parameters())
            breakdown[name] = params
        
        breakdown['total'] = sum(p.numel() for p in self.parameters())
        breakdown['trainable'] = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        return breakdown
    
    def forward_representation(
        self,
        input_ids: Tensor,
        pad_args: Optional[Tuple[Tensor, int]] = None,
        attention_mask: Optional[Tensor] = None,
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
            position_ids: Position IDs for RoPE.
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
        original_seq_len = None
        
        if pad_args is not None:
            cu_seqlens, max_seqlen = pad_args
            # Embeddings for unpadded input
            embeddings = self.embeddings(input_ids)
            
            # CRITICAL: Compute position_ids ONCE here using vectorized implementation
            # This avoids recomputing in every attention layer (22+ times)
            if position_ids is None:
                position_ids = compute_unpadded_position_ids(cu_seqlens)
        else:
            # Standard padded input
            if attention_mask is None:
                attention_mask = input_ids.ne(self.pad_token_id)
            
            batch_size = input_ids.shape[0]
            original_seq_len = input_ids.shape[1]
            
            # Get embeddings
            embeddings = self.embeddings(input_ids)
            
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
            position_ids=position_ids,
            lora_names=lora_names,
            output_hidden_states=output_hidden_states,
            checkpointing=self.checkpointing,
            checkpoint_fn=self.checkpoint_fn,
        )
        
        # Re-pad output if needed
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
            position_ids: Position IDs for RoPE.
            lora_names: LoRA adapter names.
            pad_output: Re-pad output.
            
        Returns:
            Vocabulary logits tensor.
        """
        hidden_states = self.forward_representation(
            input_ids,
            pad_args=pad_args,
            attention_mask=attention_mask,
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
        
        If pooler weights were not loaded from the pretrained model,
        this method returns the raw [CLS] token embedding instead of
        applying the pooler layer.
        """
        hidden_states = self.forward_representation(
            input_ids,
            pad_args=pad_args,
            attention_mask=attention_mask,
            lora_names=lora_names,
            pad_output=True,  # Need padded output for pooling
        )
        
        # If pooler weights weren't loaded, return raw CLS token
        if not self._pooler_loaded:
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
    ) -> 'EfficientNT':
        """
        Add LoRA adapters to attention layers.
        
        Args:
            rank: LoRA rank (default: 16).
            alpha: LoRA alpha scaling factor. If None, defaults to 2*rank
                  (matching PEFT library convention).
            layers: Which layers to add LoRA to.
            dropout_p: LoRA dropout probability.
            adapter_names: Names for multiple adapters.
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
    ) -> 'EfficientNT':
        """Freeze all parameters except LoRA adapters."""
        mark_only_lora_as_trainable(self, adapter_names)
        return self
    
    def lora_state_dict(
        self, 
        adapter_names: Optional[List[str]] = None
    ) -> Dict[str, Tensor]:
        """Get state dict containing only LoRA parameters."""
        return lora_state_dict(self, adapter_names)
    
    def save_lora(
        self, 
        path: str, 
        adapter_names: Optional[List[str]] = None
    ) -> 'EfficientNT':
        """Save LoRA weights to a safetensors file."""
        state = self.lora_state_dict(adapter_names)
        
        if len(state) == 0:
            raise ValueError("No LoRA parameters found to save")
        
        metadata = {'format': 'pt'}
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
    ) -> 'EfficientNT':
        """Load LoRA weights from a safetensors file."""
        with safetensors.safe_open(path, 'pt') as f:
            metadata = f.metadata() or {}
        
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
    
    def mark_lm_head_trainable(self, trainable: bool = True) -> 'EfficientNT':
        """Mark LM head as trainable/frozen."""
        for param in self.lm_head.parameters():
            param.requires_grad_(trainable)
        return self
    
    # ==================== Loading Methods ====================
    
    @classmethod
    def from_pretrained(
        cls,
        model_name_or_path: str = 'InstaDeepAI/nucleotide-transformer-500m-human-ref',
        quantization: Optional[str] = None,
        quant_strategy: str = 'conservative',
        checkpointing: bool = False,
        device: str = 'cpu',
        dtype: torch.dtype = torch.bfloat16,
        trust_remote_code: bool = True,
        verbose: bool = True,
    ) -> 'EfficientNT':
        """
        Load pretrained Nucleotide Transformer model with efficient implementation.
        
        Supported models:
        - InstaDeepAI/nucleotide-transformer-500m-human-ref (NT-v1, recommended)
        - InstaDeepAI/nucleotide-transformer-2.5b-multi-species (NT 2.5B)
        
        Args:
            model_name_or_path: HuggingFace model name or local path.
            quantization: Quantization mode ('4bit', '8bit', or None).
            quant_strategy: Quantization strategy for NT models:
                - 'conservative': Keep SwiGLU layers in FP16 (recommended, better accuracy)
                - 'aggressive': Quantize all layers (max memory savings, lower accuracy)
            checkpointing: Enable activation checkpointing.
            device: Device to load model to.
            dtype: Data type for model parameters (default: bf16).
            trust_remote_code: Allow custom model code.
            verbose: Print model configuration on load.
            
        Returns:
            EfficientNT model instance.
        """
        from transformers import AutoConfig, AutoModel
        
        # Validate quantization
        assert quantization in {None, '4bit', '8bit'}, \
            f"quantization must be None, '4bit', or '8bit', got {quantization}"
        
        assert quant_strategy in {'conservative', 'aggressive'}, \
            f"quant_strategy must be 'conservative' or 'aggressive', got {quant_strategy}"
        
        if quantization is not None and device == 'cpu':
            raise ValueError("Quantization requires CUDA device")
        
        # Load config
        config = AutoConfig.from_pretrained(
            model_name_or_path, 
            trust_remote_code=trust_remote_code
        )
        
        # Determine model parameters from config
        # NT models use ESM-style config
        vocab_size = getattr(config, 'vocab_size', 4107)
        hidden_size = getattr(config, 'hidden_size', 1024)
        num_hidden_layers = getattr(config, 'num_hidden_layers', 22)
        num_attention_heads = getattr(config, 'num_attention_heads', 16)
        intermediate_size = getattr(config, 'intermediate_size', 4096)
        max_position_embeddings = getattr(config, 'max_position_embeddings', 4096)
        hidden_dropout_prob = getattr(config, 'hidden_dropout_prob', 0.0)
        attention_probs_dropout_prob = getattr(config, 'attention_probs_dropout_prob', 0.0)
        pad_token_id = getattr(config, 'pad_token_id', 1)
        layer_norm_eps = getattr(config, 'layer_norm_eps', 1e-5)
        
        # For non-quantized loading, pre-load the weights
        # Supports safetensors (preferred) and pytorch_model.bin formats
        hf_state = None
        if quantization is None:
            try:
                hf_state = load_hf_weights(model_name_or_path)
            except Exception as e:
                # Log the error but continue - will try AutoModel fallback
                import warnings
                warnings.warn(
                    f"Could not load weights directly for {model_name_or_path}: {e}. "
                    f"Will attempt AutoModel.from_pretrained fallback"
                )
                hf_state = None
        
        # Detect if model uses bias by checking the checkpoint
        # NT-v2 models DO have bias in attention layers (despite what some docs say)
        use_bias = True  # Default to True for NT models - they have bias
        if hf_state is not None:
            # Check if any bias keys exist
            has_bias = any('bias' in k and 'LayerNorm' not in k for k in hf_state.keys())
            use_bias = has_bias
        
        # Create efficient model with corrected parameters
        model = cls(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            num_hidden_layers=num_hidden_layers,
            num_attention_heads=num_attention_heads,
            intermediate_size=intermediate_size,
            max_position_embeddings=max_position_embeddings,
            hidden_dropout_prob=hidden_dropout_prob,
            attention_probs_dropout_prob=attention_probs_dropout_prob,
            pad_token_id=pad_token_id,
            layer_norm_eps=layer_norm_eps,
            use_bias=use_bias,  # NT-v2 models have bias in attention
            checkpointing=checkpointing,
            dtype=dtype,
        )
        
        # Load weights
        if quantization == '4bit':
            from .quantization import load_nt_model_4bit
            model = load_nt_model_4bit(
                model, model_name_or_path, device, trust_remote_code, 
                strategy=quant_strategy
            )
        elif quantization == '8bit':
            from .quantization import load_nt_model_8bit
            model = load_nt_model_8bit(
                model, model_name_or_path, device, trust_remote_code,
                strategy=quant_strategy
            )
        else:
            if hf_state is not None:
                # We already loaded the state dict above
                model = cls._load_weights_from_state_dict(model, hf_state, dtype)
                del hf_state
            else:
                # Fallback to AutoModel - explicitly use safetensors to avoid torch.load issues
                try:
                    hf_model = AutoModel.from_pretrained(
                        model_name_or_path,
                        trust_remote_code=trust_remote_code,
                        use_safetensors=True,  # Force safetensors to avoid torch.load restrictions
                    )
                    model = cls._load_weights_from_hf(model, hf_model, dtype)
                    del hf_model
                except Exception as e:
                    raise RuntimeError(
                        f"Failed to load model weights for {model_name_or_path}. "
                        f"This may be due to a config/weight mismatch or PyTorch version issues. "
                        f"Try upgrading PyTorch to >=2.6 or ensure safetensors files are available. "
                        f"Original error: {e}"
                    )
            
            model = model.to(device)
        
        # Store configuration for get_config()
        model._model_name_or_path = model_name_or_path
        model._quantization = quantization
        model._quant_strategy = quant_strategy if quantization else None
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
        model: 'EfficientNT',
        hf_model: nn.Module,
        dtype: torch.dtype,
    ) -> 'EfficientNT':
        """
        Transfer weights from HuggingFace NT model to efficient model.
        
        NT models use ESM-style architecture with different key naming.
        """
        hf_state = hf_model.state_dict()
        return cls._load_weights_from_state_dict(model, hf_state, dtype)
    
    @classmethod
    def _load_weights_from_state_dict(
        cls,
        model: 'EfficientNT',
        hf_state: dict,
        dtype: torch.dtype,
    ) -> 'EfficientNT':
        """
        Transfer weights from a state dict to efficient model.
        
        NT models use ESM-style architecture with different key naming.
        Handles both separate gate/up weights and combined fc1 weights.
        """
        
        # Debug: print available keys to understand structure
        # print("HF state dict keys:", list(hf_state.keys())[:20])
        
        with torch.no_grad():
            # Embeddings - NT uses 'esm.embeddings' prefix
            emb_key = None
            for key in ['esm.embeddings.word_embeddings.weight', 
                       'embeddings.word_embeddings.weight',
                       'transformer.wte.weight']:
                if key in hf_state:
                    emb_key = key
                    break
            
            if emb_key:
                model.embeddings.word_embeddings.weight.copy_(
                    hf_state[emb_key].to(dtype)
                )
            
            # Encoder layers - try different possible prefixes
            layer_prefix = None
            for prefix in ['esm.encoder.layer', 'encoder.layer', 'transformer.h']:
                test_key = f'{prefix}.0.attention.self.query.weight'
                if test_key in hf_state:
                    layer_prefix = prefix
                    break
            
            if layer_prefix is None:
                # Try to find the prefix dynamically
                for key in hf_state.keys():
                    if 'attention.self.query.weight' in key:
                        layer_prefix = key.rsplit('.', 5)[0]
                        break
            
            if layer_prefix:
                for i, layer in enumerate(model.encoder.layer):
                    prefix = f'{layer_prefix}.{i}'
                    
                    # Attention LayerNorm (Pre-LN)
                    ln_key = f'{prefix}.attention.LayerNorm.weight'
                    if ln_key not in hf_state:
                        ln_key = f'{prefix}.attention.output.LayerNorm.weight'
                    if ln_key in hf_state:
                        layer.attention.attention_norm.weight.copy_(
                            hf_state[ln_key].to(dtype)
                        )
                        bias_key = ln_key.replace('.weight', '.bias')
                        if bias_key in hf_state:
                            layer.attention.attention_norm.bias.copy_(
                                hf_state[bias_key].to(dtype)
                            )
                    
                    # Q, K, V projections
                    q_key = f'{prefix}.attention.self.query.weight'
                    if q_key in hf_state:
                        layer.attention.self.query.weight.copy_(
                            hf_state[q_key].to(dtype)
                        )
                    q_bias_key = f'{prefix}.attention.self.query.bias'
                    if q_bias_key in hf_state and hasattr(layer.attention.self.query, 'bias') and layer.attention.self.query.bias is not None:
                        layer.attention.self.query.bias.copy_(
                            hf_state[q_bias_key].to(dtype)
                        )
                    
                    k_key = f'{prefix}.attention.self.key.weight'
                    if k_key in hf_state:
                        layer.attention.self.key.weight.copy_(
                            hf_state[k_key].to(dtype)
                        )
                    k_bias_key = f'{prefix}.attention.self.key.bias'
                    if k_bias_key in hf_state and hasattr(layer.attention.self.key, 'bias') and layer.attention.self.key.bias is not None:
                        layer.attention.self.key.bias.copy_(
                            hf_state[k_bias_key].to(dtype)
                        )
                    
                    v_key = f'{prefix}.attention.self.value.weight'
                    if v_key in hf_state:
                        layer.attention.self.value.weight.copy_(
                            hf_state[v_key].to(dtype)
                        )
                    v_bias_key = f'{prefix}.attention.self.value.bias'
                    if v_bias_key in hf_state and hasattr(layer.attention.self.value, 'bias') and layer.attention.self.value.bias is not None:
                        layer.attention.self.value.bias.copy_(
                            hf_state[v_bias_key].to(dtype)
                        )
                    
                    # Output projection
                    out_key = f'{prefix}.attention.output.dense.weight'
                    if out_key in hf_state:
                        layer.attention.output.weight.copy_(
                            hf_state[out_key].to(dtype)
                        )
                    out_bias_key = f'{prefix}.attention.output.dense.bias'
                    if out_bias_key in hf_state and hasattr(layer.attention.output, 'bias') and layer.attention.output.bias is not None:
                        layer.attention.output.bias.copy_(
                            hf_state[out_bias_key].to(dtype)
                        )
                    
                    # FFN LayerNorm
                    ffn_ln_key = f'{prefix}.LayerNorm.weight'
                    if ffn_ln_key not in hf_state:
                        ffn_ln_key = f'{prefix}.output.LayerNorm.weight'
                    if ffn_ln_key in hf_state:
                        layer.ffn_norm.weight.copy_(
                            hf_state[ffn_ln_key].to(dtype)
                        )
                        bias_key = ffn_ln_key.replace('.weight', '.bias')
                        if bias_key in hf_state:
                            layer.ffn_norm.bias.copy_(
                                hf_state[bias_key].to(dtype)
                            )
                    
                    # SwiGLU FFN - NT uses different naming conventions
                    # Try gate_proj / up_proj / down_proj naming first
                    gate_key = f'{prefix}.intermediate.gate_proj.weight'
                    up_key = f'{prefix}.intermediate.up_proj.weight'
                    down_key = f'{prefix}.output.dense.weight'
                    
                    if gate_key in hf_state:
                        # Explicit SwiGLU naming found
                        layer.mlp.gate_proj.weight.copy_(
                            hf_state[gate_key].to(dtype)
                        )
                        if up_key in hf_state:
                            layer.mlp.up_proj.weight.copy_(
                                hf_state[up_key].to(dtype)
                            )
                        if down_key in hf_state:
                            layer.mlp.down_proj.weight.copy_(
                                hf_state[down_key].to(dtype)
                            )
                    else:
                        # Try fc1/fc2 naming (ESM style)
                        fc1_key = f'{prefix}.intermediate.dense.weight'
                        if fc1_key in hf_state:
                            fc1_weight = hf_state[fc1_key]
                            expected_intermediate_size = layer.mlp.gate_proj.weight.shape[0]
                            
                            # Debug logging for layer 0
                            import os
                            if i == 0 and os.environ.get('EFFICIENT_GLM_DEBUG'):
                                print(f"[DEBUG] Layer {i} FFN fc1_weight shape: {fc1_weight.shape}")
                                print(f"[DEBUG] Layer {i} expected_intermediate_size: {expected_intermediate_size}")
                                print(f"[DEBUG] Layer {i} gate_proj target shape: {layer.mlp.gate_proj.weight.shape}")
                            
                            if fc1_weight.shape[0] == 2 * expected_intermediate_size:
                                # Combined gate+up weights - split them
                                # Shape: [2*intermediate_size, hidden_size] -> 2x [intermediate_size, hidden_size]
                                gate_weight, up_weight = fc1_weight.chunk(2, dim=0)
                                layer.mlp.gate_proj.weight.copy_(gate_weight.to(dtype))
                                layer.mlp.up_proj.weight.copy_(up_weight.to(dtype))
                                if i == 0 and os.environ.get('EFFICIENT_GLM_DEBUG'):
                                    print(f"[DEBUG] Layer {i} split fc1 into gate {gate_weight.shape} and up {up_weight.shape}")
                            elif fc1_weight.shape[0] == expected_intermediate_size:
                                # Standard FFN with same size - copy to both (GELU-style)
                                layer.mlp.gate_proj.weight.copy_(fc1_weight.to(dtype))
                                layer.mlp.up_proj.weight.copy_(fc1_weight.to(dtype))
                                if i == 0 and os.environ.get('EFFICIENT_GLM_DEBUG'):
                                    print(f"[DEBUG] Layer {i} copied fc1 to both gate and up (GELU-style)")
                            else:
                                raise ValueError(
                                    f"FFN weight shape mismatch: expected {expected_intermediate_size} or "
                                    f"{2*expected_intermediate_size}, got {fc1_weight.shape[0]}"
                                )
                        
                        fc2_key = f'{prefix}.output.dense.weight'
                        if fc2_key in hf_state:
                            fc2_weight = hf_state[fc2_key]
                            expected_intermediate_size = layer.mlp.down_proj.weight.shape[1]
                            
                            # Debug logging for layer 0
                            if i == 0 and os.environ.get('EFFICIENT_GLM_DEBUG'):
                                print(f"[DEBUG] Layer {i} FFN fc2_weight shape: {fc2_weight.shape}")
                                print(f"[DEBUG] Layer {i} down_proj target shape: {layer.mlp.down_proj.weight.shape}")
                            
                            if fc2_weight.shape[1] == 2 * expected_intermediate_size:
                                # Combined weight - use first half (matches gate output)
                                fc2_weight = fc2_weight[:, :expected_intermediate_size]
                                if i == 0 and os.environ.get('EFFICIENT_GLM_DEBUG'):
                                    print(f"[DEBUG] Layer {i} truncated fc2 to shape {fc2_weight.shape}")
                            
                            layer.mlp.down_proj.weight.copy_(fc2_weight.to(dtype))
            
            # Final LayerNorm
            final_ln_key = None
            for key in ['esm.encoder.emb_layer_norm_after.weight',
                       'encoder.layer_norm.weight',
                       'transformer.ln_f.weight']:
                if key in hf_state:
                    final_ln_key = key
                    break
            
            if final_ln_key:
                model.encoder.final_layer_norm.weight.copy_(
                    hf_state[final_ln_key].to(dtype)
                )
                bias_key = final_ln_key.replace('.weight', '.bias')
                if bias_key in hf_state:
                    model.encoder.final_layer_norm.bias.copy_(
                        hf_state[bias_key].to(dtype)
                    )
            
            # Pooler (if exists)
            pooler_key = 'esm.pooler.dense.weight'
            if pooler_key in hf_state:
                model.pooler.dense.weight.copy_(
                    hf_state[pooler_key].to(dtype)
                )
                bias_key = pooler_key.replace('.weight', '.bias')
                if bias_key in hf_state:
                    model.pooler.dense.bias.copy_(
                        hf_state[bias_key].to(dtype)
                    )
                model._pooler_loaded = True
            else:
                # Pooler weights not found - get_pooled_output will use raw CLS token
                import warnings
                warnings.warn(
                    f"Pooler weights not found in pretrained model. "
                    f"get_pooled_output() will return raw CLS token instead of pooled output.",
                    UserWarning
                )
            
            # LM Head
            lm_dense_key = None
            for key in ['lm_head.dense.weight', 'cls.predictions.transform.dense.weight']:
                if key in hf_state:
                    lm_dense_key = key
                    break
            
            if lm_dense_key:
                model.lm_head.dense.weight.copy_(
                    hf_state[lm_dense_key].to(dtype)
                )
                # Load dense bias
                dense_bias_key = lm_dense_key.replace('.weight', '.bias')
                if dense_bias_key in hf_state and model.lm_head.dense.bias is not None:
                    model.lm_head.dense.bias.copy_(
                        hf_state[dense_bias_key].to(dtype)
                    )
            
            lm_ln_key = None
            for key in ['lm_head.layer_norm.weight', 'cls.predictions.transform.LayerNorm.weight']:
                if key in hf_state:
                    lm_ln_key = key
                    break
            
            if lm_ln_key:
                model.lm_head.layer_norm.weight.copy_(
                    hf_state[lm_ln_key].to(dtype)
                )
                bias_key = lm_ln_key.replace('.weight', '.bias')
                if bias_key in hf_state:
                    model.lm_head.layer_norm.bias.copy_(
                        hf_state[bias_key].to(dtype)
                    )
            
            decoder_key = None
            for key in ['lm_head.decoder.weight', 'cls.predictions.decoder.weight']:
                if key in hf_state:
                    decoder_key = key
                    break
            
            if decoder_key:
                model.lm_head.decoder.weight.copy_(
                    hf_state[decoder_key].to(dtype)
                )
                # Try both decoder.bias and the standalone lm_head.bias
                decoder_bias_key = decoder_key.replace('.weight', '.bias')
                if decoder_bias_key in hf_state:
                    model.lm_head.decoder.bias.copy_(
                        hf_state[decoder_bias_key].to(dtype)
                    )
                elif 'lm_head.bias' in hf_state:
                    # NT models have a separate lm_head.bias key
                    model.lm_head.decoder.bias.copy_(
                        hf_state['lm_head.bias'].to(dtype)
                    )
        
        return model
    
    # ==================== Head-Only Fine-Tuning Methods ====================
    
    def freeze_backbone(self) -> 'EfficientNT':
        """
        Freeze all backbone parameters (embeddings + encoder).
        
        Only the LM head, pooler, and any added classification/regression heads
        remain trainable. This is useful for head-only fine-tuning.
        
        Returns:
            self for chaining.
            
        Example:
            >>> model = EfficientNT.from_pretrained(...)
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
    
    def unfreeze_backbone(self) -> 'EfficientNT':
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
    ) -> 'EfficientNT':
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
            >>> model = EfficientNT.from_pretrained(...)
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
    ) -> 'EfficientNT':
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
            >>> model = EfficientNT.from_pretrained('nt-500m', device='cuda')
            >>> config = model.get_config()
            >>> print(config)
            ModelConfig:
              Model: nt-500m (nt)
              Precision: bf16
              Quantization Strategy: conservative
              FlashAttention: True
              ...
        """
        # Import here to avoid circular imports
        from . import ModelConfig
        
        # Determine model alias from model name
        model_alias = 'nt-unknown'
        if self._model_name_or_path:
            if '500m' in self._model_name_or_path.lower():
                model_alias = 'nt-500m'
            elif '2.5b' in self._model_name_or_path.lower():
                model_alias = 'nt-2.5b'
        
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
            model_type='nt',
            precision=precision,
            quantization_strategy=self._quant_strategy,
            use_flash_attention=True,  # EfficientNT always uses FlashAttention
            use_checkpointing=self.checkpointing,
            use_lora=self.lora_config is not None,
            lora_rank=self.lora_config.get('rank') if self.lora_config else None,
            device=self._device_str,
            num_parameters=self.total_parameters(),
            trainable_parameters=self.trainable_parameters(),
        )


def is_nt_model(model_name: str) -> bool:
    """Check if a model name corresponds to a Nucleotide Transformer model."""
    nt_identifiers = [
        'nucleotide-transformer',
        'InstaDeepAI/nucleotide',
    ]
    return any(identifier in model_name for identifier in nt_identifiers)


# =============================================================================
# VanillaNT: Standard PyTorch implementation without FlashAttention
# =============================================================================

class RotaryEmbedding(nn.Module):
    """
    Rotary Position Embedding (RoPE) for transformer attention.
    
    RoPE encodes absolute position information by rotating the query and key
    vectors based on their position in the sequence.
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
        
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer('inv_freq', inv_freq, persistent=False)
        
        self._set_cos_sin_cache(max_position_embeddings)
    
    def _set_cos_sin_cache(self, seq_len: int):
        """Pre-compute cos and sin values for given sequence length."""
        self.max_seq_len_cached = seq_len
        t = torch.arange(seq_len, device=self.inv_freq.device, dtype=self.inv_freq.dtype)
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer('cos_cached', emb.cos(), persistent=False)
        self.register_buffer('sin_cached', emb.sin(), persistent=False)
    
    def forward(self, x: Tensor, seq_len: Optional[int] = None) -> Tuple[Tensor, Tensor]:
        """Get cos and sin values for the given sequence length."""
        if seq_len is None:
            seq_len = x.shape[-2]
        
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
) -> Tuple[Tensor, Tensor]:
    """Apply rotary position embedding to query and key tensors."""
    if position_ids is not None:
        cos = cos[position_ids]
        sin = sin[position_ids]
    
    # Add dimensions for broadcasting: (seq_len, dim) -> (1, 1, seq_len, dim)
    while cos.dim() < q.dim():
        cos = cos.unsqueeze(0)
        sin = sin.unsqueeze(0)
    
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    
    return q_embed, k_embed


class VanillaSwiGLU(nn.Module):
    """SwiGLU FFN for VanillaNT (same as in nt_attention but defined here for independence)."""
    
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        use_bias: bool = False,
    ):
        super().__init__()
        # Note: No bias in SwiGLU FFN for NT models
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)
    
    def forward(self, hidden_states: Tensor) -> Tensor:
        gate = F.silu(self.gate_proj(hidden_states))
        up = self.up_proj(hidden_states)
        hidden_states = gate * up
        hidden_states = self.down_proj(hidden_states)
        return hidden_states


class VanillaNTSelfAttention(nn.Module):
    """
    Standard PyTorch self-attention with RoPE for Nucleotide Transformer.
    
    Uses F.scaled_dot_product_attention instead of FlashAttention.
    This serves as a baseline for comparison with EfficientNT.
    """
    
    def __init__(
        self,
        hidden_size: int = 1024,
        num_attention_heads: int = 16,
        attention_probs_dropout_prob: float = 0.0,
        max_position_embeddings: int = 4096,
        rope_base: float = 10000.0,
        use_bias: bool = False,
    ):
        super().__init__()
        
        self.hidden_size = hidden_size
        self.num_attention_heads = num_attention_heads
        self.attention_head_size = hidden_size // num_attention_heads
        self.all_head_size = self.num_attention_heads * self.attention_head_size
        self.dropout_p = attention_probs_dropout_prob
        
        assert hidden_size % num_attention_heads == 0
        
        # Create Linear layers without dtype - will be converted after loading
        self.query = nn.Linear(hidden_size, self.all_head_size, bias=use_bias)
        self.key = nn.Linear(hidden_size, self.all_head_size, bias=use_bias)
        self.value = nn.Linear(hidden_size, self.all_head_size, bias=use_bias)
        
        self.rotary_emb = RotaryEmbedding(
            dim=self.attention_head_size,
            max_position_embeddings=max_position_embeddings,
            base=rope_base,
        )
    
    def forward(
        self,
        hidden_states: Tensor,
        attention_mask: Optional[Tensor] = None,
        position_ids: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Forward pass with standard (non-FlashAttention) attention.
        
        Uses manual attention computation to ensure fair comparison with
        FlashAttention-based EfficientNT. PyTorch's SDPA would automatically
        use FlashAttention which would defeat the purpose of the comparison.
        
        Args:
            hidden_states: Input tensor of shape (batch_size, seq_len, hidden_size).
            attention_mask: Attention mask of shape (batch_size, seq_len).
            position_ids: Position IDs for RoPE.
            
        Returns:
            Output tensor of shape (batch_size, seq_len, hidden_size).
        """
        batch_size, seq_len, _ = hidden_states.shape
        
        # Compute Q, K, V
        q = self.query(hidden_states)
        k = self.key(hidden_states)
        v = self.value(hidden_states)
        
        # Reshape to (batch, heads, seq_len, head_dim)
        q = q.view(batch_size, seq_len, self.num_attention_heads, self.attention_head_size).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.num_attention_heads, self.attention_head_size).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.num_attention_heads, self.attention_head_size).transpose(1, 2)
        
        # Apply RoPE
        cos, sin = self.rotary_emb(q, seq_len)
        if position_ids is None:
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
        else:
            q, k = apply_rotary_pos_emb(q, k, cos, sin, position_ids)
        
        # Manual attention computation (not SDPA, to avoid automatic FlashAttention)
        # This is O(n^2) memory and compute, which is what we want to compare against
        scale = 1.0 / math.sqrt(self.attention_head_size)
        
        # Compute attention scores: (batch, heads, seq_len, seq_len)
        attn_weights = torch.matmul(q, k.transpose(-2, -1)) * scale
        
        # Apply attention mask if provided
        if attention_mask is not None:
            # Convert (batch, seq_len) mask to (batch, 1, 1, seq_len) for broadcasting
            # mask is 1 for valid tokens, 0 for padding
            mask = attention_mask[:, None, None, :].bool()
            # Apply mask: set padded positions to -inf before softmax
            attn_weights = attn_weights.masked_fill(~mask, float('-inf'))
        
        # Softmax to get attention probabilities
        attn_weights = F.softmax(attn_weights, dim=-1)
        
        # Apply dropout during training
        if self.training and self.dropout_p > 0:
            attn_weights = F.dropout(attn_weights, p=self.dropout_p)
        
        # Compute attention output: (batch, heads, seq_len, head_dim)
        attn_output = torch.matmul(attn_weights, v)
        
        # Reshape back to (batch, seq_len, hidden_size)
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, seq_len, self.hidden_size)
        
        return attn_output


class VanillaNTAttention(nn.Module):
    """Complete NT attention block with standard SDPA and RoPE."""
    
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
    ):
        super().__init__()
        
        self.attention_norm = nn.LayerNorm(hidden_size, eps=layer_norm_eps)
        
        self.self = VanillaNTSelfAttention(
            hidden_size=hidden_size,
            num_attention_heads=num_attention_heads,
            attention_probs_dropout_prob=attention_probs_dropout_prob,
            max_position_embeddings=max_position_embeddings,
            rope_base=rope_base,
            use_bias=use_bias,
        )
        
        self.output = nn.Linear(hidden_size, hidden_size, bias=use_bias)
        self.dropout = nn.Dropout(hidden_dropout_prob)
    
    def forward(
        self,
        hidden_states: Tensor,
        attention_mask: Optional[Tensor] = None,
        position_ids: Optional[Tensor] = None,
    ) -> Tensor:
        residual = hidden_states
        hidden_states = self.attention_norm(hidden_states)
        
        attn_output = self.self(
            hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
        )
        
        attn_output = self.output(attn_output)
        attn_output = self.dropout(attn_output)
        
        hidden_states = residual + attn_output
        return hidden_states


class VanillaNTLayer(nn.Module):
    """Complete NT transformer layer with standard attention, RoPE, and SwiGLU."""
    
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
    ):
        super().__init__()
        
        self.attention = VanillaNTAttention(
            hidden_size=hidden_size,
            num_attention_heads=num_attention_heads,
            attention_probs_dropout_prob=attention_probs_dropout_prob,
            hidden_dropout_prob=hidden_dropout_prob,
            max_position_embeddings=max_position_embeddings,
            rope_base=rope_base,
            use_bias=use_bias,
            layer_norm_eps=layer_norm_eps,
        )
        
        self.ffn_norm = nn.LayerNorm(hidden_size, eps=layer_norm_eps)
        self.mlp = VanillaSwiGLU(
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            use_bias=use_bias,
        )
        self.dropout = nn.Dropout(hidden_dropout_prob)
    
    def forward(
        self,
        hidden_states: Tensor,
        attention_mask: Optional[Tensor] = None,
        position_ids: Optional[Tensor] = None,
    ) -> Tensor:
        hidden_states = self.attention(
            hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
        )
        
        residual = hidden_states
        hidden_states = self.ffn_norm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = self.dropout(hidden_states)
        hidden_states = residual + hidden_states
        
        return hidden_states


class VanillaNTEncoder(nn.Module):
    """Stack of VanillaNTLayer transformer layers."""
    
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
    ):
        super().__init__()
        
        self.layer = nn.ModuleList([
            VanillaNTLayer(
                hidden_size=hidden_size,
                num_attention_heads=num_attention_heads,
                intermediate_size=intermediate_size,
                attention_probs_dropout_prob=attention_probs_dropout_prob,
                hidden_dropout_prob=hidden_dropout_prob,
                max_position_embeddings=max_position_embeddings,
                rope_base=rope_base,
                use_bias=use_bias,
                layer_norm_eps=layer_norm_eps,
            )
            for _ in range(num_hidden_layers)
        ])
        
        self.final_norm = nn.LayerNorm(hidden_size, eps=layer_norm_eps)
    
    def forward(
        self,
        hidden_states: Tensor,
        attention_mask: Optional[Tensor] = None,
        position_ids: Optional[Tensor] = None,
    ) -> Tensor:
        for layer in self.layer:
            hidden_states = layer(
                hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
            )
        
        hidden_states = self.final_norm(hidden_states)
        return hidden_states


class VanillaNT(nn.Module):
    """
    Standard PyTorch implementation of Nucleotide Transformer (without FlashAttention).
    
    This serves as a baseline for benchmarking against EfficientNT.
    Uses standard PyTorch SDPA attention with RoPE and SwiGLU.
    
    Note: Model is created in float32 and should be converted to target dtype
    after loading weights using .to(dtype).
    """
    
    def __init__(
        self,
        vocab_size: int = 4107,
        hidden_size: int = 1024,
        num_hidden_layers: int = 22,
        num_attention_heads: int = 16,
        intermediate_size: int = 4096,
        max_position_embeddings: int = 4096,
        hidden_dropout_prob: float = 0.0,
        attention_probs_dropout_prob: float = 0.0,
        pad_token_id: int = 1,
        layer_norm_eps: float = 1e-5,
        rope_base: float = 10000.0,
        use_bias: bool = False,
    ):
        super().__init__()
        
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.intermediate_size = intermediate_size
        self.max_position_embeddings = max_position_embeddings
        self.pad_token_id = pad_token_id
        
        # Create embeddings - use float32, will be converted after loading
        self.embeddings = nn.Embedding(vocab_size, hidden_size, padding_idx=pad_token_id)
        self.embedding_dropout = nn.Dropout(hidden_dropout_prob)
        
        self.encoder = VanillaNTEncoder(
            num_hidden_layers=num_hidden_layers,
            hidden_size=hidden_size,
            num_attention_heads=num_attention_heads,
            intermediate_size=intermediate_size,
            attention_probs_dropout_prob=attention_probs_dropout_prob,
            hidden_dropout_prob=hidden_dropout_prob,
            max_position_embeddings=max_position_embeddings,
            rope_base=rope_base,
            use_bias=use_bias,
            layer_norm_eps=layer_norm_eps,
        )
        
        # Simple pooler - just take CLS token
        self.pooler_dense = nn.Linear(hidden_size, hidden_size)
        self.pooler_activation = nn.Tanh()
        
        # LM head
        self.lm_head_dense = nn.Linear(hidden_size, hidden_size)
        self.lm_head_layer_norm = nn.LayerNorm(hidden_size, eps=layer_norm_eps)
        self.lm_head_decoder = nn.Linear(hidden_size, vocab_size)
    
    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Optional[Tensor] = None,
        position_ids: Optional[Tensor] = None,
        output_hidden_states: bool = False,
    ) -> Any:
        """
        Forward pass compatible with HuggingFace API.
        
        Args:
            input_ids: Token IDs of shape (batch_size, seq_len).
            attention_mask: Attention mask of shape (batch_size, seq_len).
            position_ids: Optional position IDs.
            output_hidden_states: Whether to return hidden states (ignored).
            
        Returns:
            Object with last_hidden_state and pooler_output attributes.
        """
        # Embeddings
        hidden_states = self.embeddings(input_ids)
        hidden_states = self.embedding_dropout(hidden_states)
        
        # Encoder
        hidden_states = self.encoder(
            hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
        )
        
        # Pooler - take CLS token (first token)
        first_token = hidden_states[:, 0]
        pooler_output = self.pooler_activation(self.pooler_dense(first_token))
        
        # Compute logits through LM head
        lm_hidden = self.lm_head_dense(hidden_states)
        lm_hidden = F.gelu(lm_hidden)
        lm_hidden = self.lm_head_layer_norm(lm_hidden)
        logits = self.lm_head_decoder(lm_hidden)
        
        # Return a simple namespace-like object for compatibility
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
        """Get sequence representations (same interface as EfficientNT)."""
        hidden_states = self.embeddings(input_ids)
        hidden_states = self.embedding_dropout(hidden_states)
        hidden_states = self.encoder(
            hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
        )
        return hidden_states
    
    def total_parameters(self) -> int:
        """Return total number of parameters."""
        return count_parameters(self, trainable_only=False)
    
    @classmethod
    def from_pretrained(
        cls,
        model_name_or_path: str = 'InstaDeepAI/nucleotide-transformer-500m-human-ref',
        device: str = 'cpu',
        dtype: torch.dtype = torch.bfloat16,
        trust_remote_code: bool = True,
    ) -> 'VanillaNT':
        """
        Load pretrained Nucleotide Transformer model with standard PyTorch attention.
        
        Supported models:
        - InstaDeepAI/nucleotide-transformer-500m-human-ref (NT-v1, recommended)
        - InstaDeepAI/nucleotide-transformer-2.5b-multi-species (NT 2.5B)
        
        Args:
            model_name_or_path: HuggingFace model name or local path.
            device: Device to load model to.
            dtype: Data type for model parameters.
            trust_remote_code: Allow custom model code.
            
        Returns:
            VanillaNT model instance.
        """
        from transformers import AutoConfig
        
        # Load config
        config = AutoConfig.from_pretrained(
            model_name_or_path, 
            trust_remote_code=trust_remote_code
        )
        
        vocab_size = getattr(config, 'vocab_size', 4107)
        hidden_size = getattr(config, 'hidden_size', 1024)
        num_hidden_layers = getattr(config, 'num_hidden_layers', 22)
        num_attention_heads = getattr(config, 'num_attention_heads', 16)
        intermediate_size = getattr(config, 'intermediate_size', 4096)
        max_position_embeddings = getattr(config, 'max_position_embeddings', 4096)
        hidden_dropout_prob = getattr(config, 'hidden_dropout_prob', 0.0)
        attention_probs_dropout_prob = getattr(config, 'attention_probs_dropout_prob', 0.0)
        pad_token_id = getattr(config, 'pad_token_id', 1)
        layer_norm_eps = getattr(config, 'layer_norm_eps', 1e-5)
        
        # Load weights (supports safetensors and pytorch_model.bin)
        try:
            hf_state = load_hf_weights(model_name_or_path)
        except Exception as e:
            raise RuntimeError(
                f"Failed to load weights for {model_name_or_path}: {e}"
            )
        
        # Detect if model uses bias in attention layers
        use_bias = any(
            'attention.self.query.bias' in k or 'attention.self.key.bias' in k 
            for k in hf_state.keys()
        )
        
        # Create model in float32 - will convert after loading
        model = cls(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            num_hidden_layers=num_hidden_layers,
            num_attention_heads=num_attention_heads,
            intermediate_size=intermediate_size,
            max_position_embeddings=max_position_embeddings,
            hidden_dropout_prob=hidden_dropout_prob,
            attention_probs_dropout_prob=attention_probs_dropout_prob,
            pad_token_id=pad_token_id,
            layer_norm_eps=layer_norm_eps,
            use_bias=use_bias,
        )
        
        # Load weights in float32
        model = cls._load_weights_from_state_dict(model, hf_state)
        del hf_state
        
        # Convert to target dtype and device
        model = model.to(dtype=dtype, device=device)
        return model
    
    @classmethod
    def _load_weights_from_state_dict(
        cls,
        model: 'VanillaNT',
        hf_state: dict,
    ) -> 'VanillaNT':
        """
        Transfer weights from a state dict to VanillaNT model.
        Loads weights in float32; model should be converted to target dtype after.
        """
        with torch.no_grad():
            # Embeddings
            emb_key = None
            for key in ['esm.embeddings.word_embeddings.weight', 
                       'embeddings.word_embeddings.weight']:
                if key in hf_state:
                    emb_key = key
                    break
            
            if emb_key:
                model.embeddings.weight.copy_(hf_state[emb_key])
            
            # Find layer prefix
            layer_prefix = None
            for prefix in ['esm.encoder.layer', 'encoder.layer']:
                test_key = f'{prefix}.0.attention.self.query.weight'
                if test_key in hf_state:
                    layer_prefix = prefix
                    break
            
            if layer_prefix is None:
                for key in hf_state.keys():
                    if 'attention.self.query.weight' in key:
                        layer_prefix = key.rsplit('.', 5)[0]
                        break
            
            if layer_prefix:
                for i, layer in enumerate(model.encoder.layer):
                    prefix = f'{layer_prefix}.{i}'
                    
                    # Attention LayerNorm
                    ln_key = f'{prefix}.attention.LayerNorm.weight'
                    if ln_key not in hf_state:
                        ln_key = f'{prefix}.attention.output.LayerNorm.weight'
                    if ln_key in hf_state:
                        layer.attention.attention_norm.weight.copy_(hf_state[ln_key])
                        bias_key = ln_key.replace('.weight', '.bias')
                        if bias_key in hf_state:
                            layer.attention.attention_norm.bias.copy_(hf_state[bias_key])
                    
                    # Q, K, V projections
                    for proj in ['query', 'key', 'value']:
                        weight_key = f'{prefix}.attention.self.{proj}.weight'
                        if weight_key in hf_state:
                            getattr(layer.attention.self, proj).weight.copy_(hf_state[weight_key])
                        bias_key = weight_key.replace('.weight', '.bias')
                        if bias_key in hf_state and hasattr(getattr(layer.attention.self, proj), 'bias') and getattr(layer.attention.self, proj).bias is not None:
                            getattr(layer.attention.self, proj).bias.copy_(hf_state[bias_key])
                    
                    # Output projection
                    output_key = f'{prefix}.attention.output.dense.weight'
                    if output_key in hf_state:
                        layer.attention.output.weight.copy_(hf_state[output_key])
                        bias_key = output_key.replace('.weight', '.bias')
                        if bias_key in hf_state and layer.attention.output.bias is not None:
                            layer.attention.output.bias.copy_(hf_state[bias_key])
                    
                    # FFN LayerNorm
                    ffn_ln_key = f'{prefix}.LayerNorm.weight'
                    if ffn_ln_key not in hf_state:
                        ffn_ln_key = f'{prefix}.output.LayerNorm.weight'
                    if ffn_ln_key in hf_state:
                        layer.ffn_norm.weight.copy_(hf_state[ffn_ln_key])
                        bias_key = ffn_ln_key.replace('.weight', '.bias')
                        if bias_key in hf_state:
                            layer.ffn_norm.bias.copy_(hf_state[bias_key])
                    
                    # SwiGLU FFN - NT models use ESM-style naming with combined fc1
                    fc1_key = f'{prefix}.intermediate.dense.weight'
                    if fc1_key in hf_state:
                        fc1_weight = hf_state[fc1_key]
                        expected_size = layer.mlp.gate_proj.weight.shape[0]
                        
                        if fc1_weight.shape[0] == 2 * expected_size:
                            # Combined gate+up weights - split them
                            gate_weight, up_weight = fc1_weight.chunk(2, dim=0)
                            layer.mlp.gate_proj.weight.copy_(gate_weight)
                            layer.mlp.up_proj.weight.copy_(up_weight)
                        elif fc1_weight.shape[0] == expected_size:
                            # Standard FFN - copy to both
                            layer.mlp.gate_proj.weight.copy_(fc1_weight)
                            layer.mlp.up_proj.weight.copy_(fc1_weight)
                        else:
                            raise ValueError(
                                f"FFN weight shape mismatch: expected {expected_size} or "
                                f"{2*expected_size}, got {fc1_weight.shape[0]}"
                            )
                    
                    fc2_key = f'{prefix}.output.dense.weight'
                    if fc2_key in hf_state:
                        fc2_weight = hf_state[fc2_key]
                        expected_size = layer.mlp.down_proj.weight.shape[1]
                        
                        if fc2_weight.shape[1] == 2 * expected_size:
                            fc2_weight = fc2_weight[:, :expected_size]
                        
                        layer.mlp.down_proj.weight.copy_(fc2_weight)
            
            # Final LayerNorm
            final_ln_key = None
            for key in ['esm.encoder.emb_layer_norm_after.weight',
                       'encoder.emb_layer_norm_after.weight',
                       'encoder.LayerNorm.weight']:
                if key in hf_state:
                    final_ln_key = key
                    break
            
            if final_ln_key:
                model.encoder.final_norm.weight.copy_(hf_state[final_ln_key])
                bias_key = final_ln_key.replace('.weight', '.bias')
                if bias_key in hf_state:
                    model.encoder.final_norm.bias.copy_(hf_state[bias_key])
            
            # LM Head dense
            dense_key = None
            for key in ['lm_head.dense.weight', 'esm.lm_head.dense.weight']:
                if key in hf_state:
                    dense_key = key
                    break
            
            if dense_key:
                model.lm_head_dense.weight.copy_(hf_state[dense_key])
                bias_key = dense_key.replace('.weight', '.bias')
                if bias_key in hf_state:
                    model.lm_head_dense.bias.copy_(hf_state[bias_key])
            
            # LM Head LayerNorm
            ln_key = None
            for key in ['lm_head.layer_norm.weight', 'esm.lm_head.layer_norm.weight']:
                if key in hf_state:
                    ln_key = key
                    break
            
            if ln_key:
                model.lm_head_layer_norm.weight.copy_(hf_state[ln_key])
                bias_key = ln_key.replace('.weight', '.bias')
                if bias_key in hf_state:
                    model.lm_head_layer_norm.bias.copy_(hf_state[bias_key])
            
            # LM Head decoder
            decoder_key = None
            for key in ['lm_head.decoder.weight', 'esm.lm_head.decoder.weight']:
                if key in hf_state:
                    decoder_key = key
                    break
            
            if decoder_key:
                model.lm_head_decoder.weight.copy_(hf_state[decoder_key])
                decoder_bias_key = decoder_key.replace('.weight', '.bias')
                if decoder_bias_key in hf_state:
                    model.lm_head_decoder.bias.copy_(hf_state[decoder_bias_key])
                elif 'lm_head.bias' in hf_state:
                    model.lm_head_decoder.bias.copy_(hf_state['lm_head.bias'])
        
        return model
