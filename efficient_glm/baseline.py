"""
Baseline HuggingFace model wrappers for benchmarking comparison.

These wrappers load vanilla HuggingFace models (without FlashAttention or other
optimizations) to serve as baselines for comparing against efficient implementations.

Precision modes (following ESM-Efficient paper methodology):
- FP32 (default for correctness benchmarks): For verifying that BF16 maintains accuracy
- BF16 (for speed/memory benchmarks): Apples-to-apples comparison with efficient impl

For speed/memory benchmarks (Fig 1 style), use precision='bf16' to ensure fair
comparison where speedup comes from FlashAttention/packing, not precision reduction.

For correctness benchmarks (Fig 2 style), use precision='fp32' as the reference.

NOTE: These wrappers inherit from nn.Module so that their parameters are properly
registered when used inside other nn.Module classes (e.g., DownstreamModel).
"""

from typing import Optional, List, Any, Union
import gc

import torch
from torch import nn, Tensor
import torch.nn.functional as F


# =============================================================================
# Precision Utilities
# =============================================================================

def _parse_precision(precision: Union[str, torch.dtype]) -> torch.dtype:
    """
    Parse precision string or dtype to torch.dtype.
    
    Args:
        precision: Either a string ('fp32', 'bf16', 'fp16') or torch.dtype.
        
    Returns:
        torch.dtype for the specified precision.
    """
    if isinstance(precision, torch.dtype):
        return precision
    
    precision_map = {
        'fp32': torch.float32,
        'float32': torch.float32,
        'bf16': torch.bfloat16,
        'bfloat16': torch.bfloat16,
        'fp16': torch.float16,
        'float16': torch.float16,
    }
    
    precision_lower = precision.lower()
    if precision_lower not in precision_map:
        raise ValueError(
            f"Unknown precision: {precision}. "
            f"Valid options: {list(precision_map.keys())}"
        )
    return precision_map[precision_lower]


def _dtype_to_precision_str(dtype: torch.dtype) -> str:
    """Convert torch.dtype to precision string for display."""
    dtype_map = {
        torch.float32: 'fp32',
        torch.bfloat16: 'bf16',
        torch.float16: 'fp16',
    }
    return dtype_map.get(dtype, str(dtype))


class BaselineGENALM(nn.Module):
    """
    Wrapper for vanilla HuggingFace GENA-LM model.
    
    Uses the original GENA-LM implementation from AIRI-Institute without
    any optimizations. Serves as a baseline for memory and speed comparisons.
    
    Inherits from nn.Module to ensure proper parameter registration when
    used as a submodule in other models.
    
    Example:
        >>> model = BaselineGENALM.from_pretrained(
        ...     'AIRI-Institute/gena-lm-bert-base-t2t-multi',
        ...     device='cuda'
        ... )
        >>> output = model(input_ids, attention_mask=attention_mask)
    """
    
    def __init__(self, model: nn.Module, tokenizer: Any = None):
        """
        Initialize wrapper with a HuggingFace model.
        
        Args:
            model: HuggingFace GENA-LM model.
            tokenizer: Optional tokenizer for the model.
        """
        super().__init__()
        # Use a ModuleList to properly register the HuggingFace model's parameters
        self._model_container = nn.ModuleList([model])
        self.tokenizer = tokenizer
        self._device = next(model.parameters()).device
        self._dtype = next(model.parameters()).dtype
    
    @property
    def model(self) -> nn.Module:
        """Get the wrapped HuggingFace model."""
        return self._model_container[0]
    
    @property
    def device(self) -> torch.device:
        """Get model device."""
        return self._device
    
    @property
    def dtype(self) -> torch.dtype:
        """Get model dtype."""
        return self._dtype
    
    def __call__(
        self,
        input_ids: Tensor,
        attention_mask: Optional[Tensor] = None,
        **kwargs,
    ) -> Any:
        """Forward pass through the model."""
        return self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            **kwargs,
        )
    
    def forward_representation(
        self,
        input_ids: Tensor,
        attention_mask: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Get hidden representations from the model.
        
        Args:
            input_ids: Token IDs tensor.
            attention_mask: Attention mask tensor.
            
        Returns:
            Hidden states tensor.
        """
        output = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
        )
        # GENA-LM models may return MaskedLMOutput (has hidden_states but not last_hidden_state)
        # Handle both cases: BaseModelOutput (has last_hidden_state) and MaskedLMOutput
        if hasattr(output, 'last_hidden_state') and output.last_hidden_state is not None:
            return output.last_hidden_state
        elif hasattr(output, 'hidden_states') and output.hidden_states is not None:
            # Return the last layer's hidden states
            return output.hidden_states[-1]
        else:
            raise ValueError(f"Model output has neither 'last_hidden_state' nor 'hidden_states': {type(output)}")
    
    def get_pooled_output(
        self,
        input_ids: Tensor,
        attention_mask: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Get pooled ([CLS]) representation.
        
        Args:
            input_ids: Token IDs tensor.
            attention_mask: Attention mask tensor.
            
        Returns:
            Pooled representation tensor.
        """
        output = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
        )
        if hasattr(output, 'pooler_output') and output.pooler_output is not None:
            return output.pooler_output
        # Fallback to CLS token from last hidden state
        if hasattr(output, 'last_hidden_state') and output.last_hidden_state is not None:
            return output.last_hidden_state[:, 0]
        elif hasattr(output, 'hidden_states') and output.hidden_states is not None:
            return output.hidden_states[-1][:, 0]
        else:
            raise ValueError(f"Model output has neither 'last_hidden_state' nor 'hidden_states': {type(output)}")
    
    def to(self, device: str = None, dtype: torch.dtype = None) -> 'BaselineGENALM':
        """Move model to device and/or change dtype."""
        # Use parent's to() method which handles nn.Module properly
        result = super().to(device=device, dtype=dtype)
        if device is not None:
            self._device = torch.device(device) if isinstance(device, str) else device
        if dtype is not None:
            self._dtype = dtype
        return result
    
    def eval(self) -> 'BaselineGENALM':
        """Set model to evaluation mode."""
        super().eval()
        return self
    
    def train(self, mode: bool = True) -> 'BaselineGENALM':
        """Set model to training mode."""
        super().train(mode)
        return self
    
    # Note: parameters() is inherited from nn.Module and will include all registered parameters
    
    def total_parameters(self) -> int:
        """Return total number of parameters."""
        return sum(p.numel() for p in self.parameters())
    
    @classmethod
    def from_pretrained(
        cls,
        model_name_or_path: str = 'AIRI-Institute/gena-lm-bert-base-t2t-multi',
        device: str = 'cuda',
        dtype: torch.dtype = None,
        precision: str = 'fp32',
        trust_remote_code: bool = True,
        load_tokenizer: bool = False,
    ) -> 'BaselineGENALM':
        """
        Load pretrained GENA-LM model from HuggingFace.
        
        Precision options (following ESM-Efficient paper methodology):
        - 'fp32': Default for correctness benchmarks (Fig 2 style)
        - 'bf16': For speed/memory benchmarks (Fig 1 style) - fair comparison
        
        Args:
            model_name_or_path: HuggingFace model name or local path.
            device: Device to load model to.
            dtype: Data type (deprecated, use precision instead).
            precision: Precision string ('fp32', 'bf16', 'fp16'). Default: 'fp32'.
            trust_remote_code: Allow custom model code.
            load_tokenizer: Whether to also load the tokenizer.
            
        Returns:
            BaselineGENALM wrapper instance.
        """
        from transformers import AutoModel, AutoTokenizer
        
        # Handle dtype vs precision (dtype takes precedence for backward compatibility)
        if dtype is not None:
            actual_dtype = dtype
        else:
            actual_dtype = _parse_precision(precision)
        
        # Load model
        model = AutoModel.from_pretrained(
            model_name_or_path,
            trust_remote_code=trust_remote_code,
            torch_dtype=actual_dtype,
            use_safetensors=True,
        ).to(device)
        
        # Optionally load tokenizer
        tokenizer = None
        if load_tokenizer:
            tokenizer = AutoTokenizer.from_pretrained(
                model_name_or_path,
                trust_remote_code=trust_remote_code,
            )
        
        return cls(model, tokenizer)
    
    @property
    def precision(self) -> str:
        """Get precision as string for display/logging."""
        return _dtype_to_precision_str(self._dtype)


class BaselineNT(nn.Module):
    """
    Wrapper for vanilla HuggingFace Nucleotide Transformer model.
    
    Uses the original NT implementation from InstaDeep without any optimizations.
    Serves as a baseline for memory and speed comparisons.
    
    Inherits from nn.Module to ensure proper parameter registration when
    used as a submodule in other models.
    
    Supported models:
    - InstaDeepAI/nucleotide-transformer-500m-human-ref (NT-v1, recommended)
    - InstaDeepAI/nucleotide-transformer-2.5b-multi-species (NT 2.5B)
    
    Example:
        >>> model = BaselineNT.from_pretrained(
        ...     'InstaDeepAI/nucleotide-transformer-500m-human-ref',
        ...     device='cuda'
        ... )
        >>> output = model(input_ids, attention_mask=attention_mask)
    """
    
    def __init__(self, model: nn.Module, tokenizer: Any = None):
        """
        Initialize wrapper with a HuggingFace model.
        
        Args:
            model: HuggingFace NT model.
            tokenizer: Optional tokenizer for the model.
        """
        super().__init__()
        # Use a ModuleList to properly register the HuggingFace model's parameters
        self._model_container = nn.ModuleList([model])
        self.tokenizer = tokenizer
        self._device = next(model.parameters()).device
        self._dtype = next(model.parameters()).dtype
    
    @property
    def model(self) -> nn.Module:
        """Get the wrapped HuggingFace model."""
        return self._model_container[0]
    
    @property
    def device(self) -> torch.device:
        """Get model device."""
        return self._device
    
    @property
    def dtype(self) -> torch.dtype:
        """Get model dtype."""
        return self._dtype
    
    def __call__(
        self,
        input_ids: Tensor,
        attention_mask: Optional[Tensor] = None,
        **kwargs,
    ) -> Any:
        """Forward pass through the model."""
        return self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            **kwargs,
        )
    
    def forward_representation(
        self,
        input_ids: Tensor,
        attention_mask: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Get hidden representations from the model.
        
        Args:
            input_ids: Token IDs tensor.
            attention_mask: Attention mask tensor.
            
        Returns:
            Hidden states tensor.
        """
        output = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=False,
        )
        return output.last_hidden_state
    
    def get_pooled_output(
        self,
        input_ids: Tensor,
        attention_mask: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Get pooled ([CLS]) representation.
        
        Args:
            input_ids: Token IDs tensor.
            attention_mask: Attention mask tensor.
            
        Returns:
            Pooled representation tensor.
        """
        output = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        if hasattr(output, 'pooler_output') and output.pooler_output is not None:
            return output.pooler_output
        # Fallback to CLS token from last hidden state
        return output.last_hidden_state[:, 0]
    
    def to(self, device: str = None, dtype: torch.dtype = None) -> 'BaselineNT':
        """Move model to device and/or change dtype."""
        # Use parent's to() method which handles nn.Module properly
        result = super().to(device=device, dtype=dtype)
        if device is not None:
            self._device = torch.device(device) if isinstance(device, str) else device
        if dtype is not None:
            self._dtype = dtype
        return result
    
    def eval(self) -> 'BaselineNT':
        """Set model to evaluation mode."""
        super().eval()
        return self
    
    def train(self, mode: bool = True) -> 'BaselineNT':
        """Set model to training mode."""
        super().train(mode)
        return self
    
    # Note: parameters() is inherited from nn.Module and will include all registered parameters
    
    def total_parameters(self) -> int:
        """Return total number of parameters."""
        return sum(p.numel() for p in self.parameters())
    
    @classmethod
    def from_pretrained(
        cls,
        model_name_or_path: str = 'InstaDeepAI/nucleotide-transformer-500m-human-ref',
        device: str = 'cuda',
        dtype: torch.dtype = None,
        precision: str = 'fp32',
        trust_remote_code: bool = True,
        load_tokenizer: bool = False,
    ) -> 'BaselineNT':
        """
        Load pretrained Nucleotide Transformer model from HuggingFace.
        
        Precision options (following ESM-Efficient paper methodology):
        - 'fp32': Default for correctness benchmarks (Fig 2 style)
        - 'bf16': For speed/memory benchmarks (Fig 1 style) - fair comparison
        
        Supported models:
        - InstaDeepAI/nucleotide-transformer-500m-human-ref (NT-v1, recommended)
        - InstaDeepAI/nucleotide-transformer-2.5b-multi-species (NT 2.5B)
        
        Args:
            model_name_or_path: HuggingFace model name or local path.
            device: Device to load model to.
            dtype: Data type (deprecated, use precision instead).
            precision: Precision string ('fp32', 'bf16', 'fp16'). Default: 'fp32'.
            trust_remote_code: Allow custom model code.
            load_tokenizer: Whether to also load the tokenizer.
            
        Returns:
            BaselineNT wrapper instance.
        """
        from transformers import AutoModel, AutoTokenizer
        
        # Handle dtype vs precision (dtype takes precedence for backward compatibility)
        if dtype is not None:
            actual_dtype = dtype
        else:
            actual_dtype = _parse_precision(precision)
        
        # Load model
        model = AutoModel.from_pretrained(
            model_name_or_path,
            trust_remote_code=trust_remote_code,
            torch_dtype=actual_dtype,
            use_safetensors=True,
        ).to(device)
        
        # Optionally load tokenizer
        tokenizer = None
        if load_tokenizer:
            tokenizer = AutoTokenizer.from_pretrained(
                model_name_or_path,
                trust_remote_code=trust_remote_code,
            )
        
        return cls(model, tokenizer)
    
    @property
    def precision(self) -> str:
        """Get precision as string for display/logging."""
        return _dtype_to_precision_str(self._dtype)


def load_baseline_model(
    model_name: str,
    device: str = 'cuda',
    dtype: torch.dtype = None,
    precision: str = 'fp32',
    trust_remote_code: bool = True,
) -> Any:
    """
    Load a baseline HuggingFace model based on model name.
    
    Automatically detects whether to load GENA-LM or NT model based on name.
    
    Precision options (following ESM-Efficient paper methodology):
    - 'fp32': Default for correctness benchmarks (Fig 2 style)
    - 'bf16': For speed/memory benchmarks (Fig 1 style) - fair comparison
    
    Args:
        model_name: HuggingFace model name or alias.
        device: Device to load model to.
        dtype: Data type (deprecated, use precision instead).
        precision: Precision string ('fp32', 'bf16', 'fp16'). Default: 'fp32'.
        trust_remote_code: Allow custom model code.
        
    Returns:
        Baseline model wrapper (BaselineGENALM or BaselineNT).
    """
    # Import here to avoid circular imports
    from .nt_model import is_nt_model
    
    if is_nt_model(model_name):
        return BaselineNT.from_pretrained(
            model_name,
            device=device,
            dtype=dtype,
            precision=precision,
            trust_remote_code=trust_remote_code,
        )
    else:
        return BaselineGENALM.from_pretrained(
            model_name,
            device=device,
            dtype=dtype,
            precision=precision,
            trust_remote_code=trust_remote_code,
        )


def clear_memory():
    """Clear GPU memory cache and run garbage collection."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
