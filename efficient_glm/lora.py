"""
LoRA (Low-Rank Adaptation) implementation for Efficient GENA-LM.

Based on the paper "LoRA: Low-Rank Adaptation of Large Language Models"
https://arxiv.org/abs/2106.09685

And adapted from ESM-Efficient implementation.
"""

import math
from typing import Dict, List, Optional, Set, Iterator, Tuple

import torch
from torch import nn
import torch.nn.functional as F
import safetensors.torch as safetensors


class LoRA(nn.Module):
    """
    Low-Rank Adaptation layer that wraps an existing linear layer.
    
    The output is computed as: y = W(x) + (B @ A)(x) * scaling
    where W is the frozen original weight, and A, B are low-rank trainable matrices.
    
    Args:
        layer: The original nn.Linear layer to wrap.
        rank: The rank of the low-rank matrices (default: 16).
        alpha: Scaling factor (default: 16).
        dropout_p: Dropout probability for LoRA layers (default: 0.0).
        names: List of adapter names for multi-adapter support (default: ['default']).
        dtype: Data type for LoRA weights (default: None, uses layer dtype).
        
    Example:
        >>> linear = nn.Linear(768, 768)
        >>> lora_linear = LoRA(linear, rank=16, alpha=16)
        >>> output = lora_linear(input_tensor)
    """
    
    def __init__(
        self,
        layer: nn.Module,
        rank: int = 16,
        alpha: float = 16,
        dropout_p: float = 0.0,
        names: Optional[List[str]] = None,
        dtype: Optional[torch.dtype] = None,
    ):
        super().__init__()
        
        # Validate input layer
        assert hasattr(layer, 'in_features'), \
            "The layer must have an 'in_features' attribute"
        assert hasattr(layer, 'out_features'), \
            "The layer must have an 'out_features' attribute"
        assert rank > 0, "The rank must be a positive integer"
        
        self.layer = layer
        self.rank = rank
        self.alpha = alpha
        self.dropout_p = dropout_p
        self.scaling = self.alpha / self.rank
        
        self.in_features = layer.in_features
        self.out_features = layer.out_features
        
        # Handle adapter names
        names = names or ['default']
        self.names: Set[str] = set(names)
        
        # Setup dropout
        if self.dropout_p > 0.0:
            self.dropout = nn.Dropout(p=self.dropout_p)
        else:
            self.dropout = nn.Identity()
        
        # Determine device and dtype
        device = next(layer.parameters()).device
        if dtype is None:
            dtype = next(layer.parameters()).dtype
        # Convert quantized types to trainable type
        if dtype in (torch.uint8, torch.int8):
            dtype = torch.bfloat16
        
        # Initialize LoRA matrices A and B
        # A: (rank, in_features) - projects input to low-rank space
        # B: (out_features, rank) - projects from low-rank space to output
        self.lora_A = nn.ParameterDict({
            name: nn.Parameter(
                torch.zeros((rank, self.in_features), device=device, dtype=dtype)
            )
            for name in names
        })
        self.lora_B = nn.ParameterDict({
            name: nn.Parameter(
                torch.zeros((self.out_features, rank), device=device, dtype=dtype)
            )
            for name in names
        })
        
        self.reset_parameters()
    
    def reset_parameters(self) -> None:
        """Initialize LoRA weights using Kaiming uniform for A and zeros for B."""
        for name in self.names:
            nn.init.kaiming_uniform_(self.lora_A[name], a=math.sqrt(5))
            nn.init.zeros_(self.lora_B[name])
    
    def forward(
        self, 
        x: torch.Tensor, 
        names: Optional[List[str]] = None
    ) -> torch.Tensor:
        """
        Forward pass with LoRA adaptation.
        
        Args:
            x: Input tensor of shape (..., in_features).
            names: List of adapter names to apply. If None, applies all adapters.
            
        Returns:
            Output tensor of shape (..., out_features).
        """
        # Compute original layer output
        y = self.layer(x)
        
        # Add LoRA contribution
        return y + self.lora_forward(x, y, names)
    
    def lora_forward(
        self, 
        x: torch.Tensor, 
        y: torch.Tensor,
        names: Optional[List[str]] = None
    ) -> torch.Tensor:
        """
        Compute only the LoRA contribution.
        
        Args:
            x: Input tensor.
            y: Original layer output (for shape reference).
            names: List of adapter names to apply.
            
        Returns:
            LoRA contribution tensor.
        """
        result = torch.zeros_like(y)
        names = names or list(self.names)
        
        for name in names:
            if name not in self.names:
                continue
                
            # Compute LoRA output: (x @ A^T) @ B^T * scaling
            # F.linear(x, A) computes x @ A^T
            lora_out = F.linear(
                F.linear(x, self.lora_A[name]),
                self.lora_B[name]
            ) * self.scaling
            
            # Apply dropout
            lora_out = self.dropout(lora_out)
            
            result = result + lora_out
        
        return result
    
    def merge_weights(self, name: str = 'default') -> None:
        """
        Merge LoRA weights into the base layer (for inference optimization).
        
        Args:
            name: Name of the adapter to merge.
        """
        if name not in self.names:
            raise ValueError(f"Adapter '{name}' not found. Available: {self.names}")
        
        with torch.no_grad():
            # Compute delta: B @ A * scaling
            delta = (self.lora_B[name] @ self.lora_A[name]) * self.scaling
            self.layer.weight.data += delta
    
    def extra_repr(self) -> str:
        return (
            f'in_features={self.in_features}, '
            f'out_features={self.out_features}, '
            f'rank={self.rank}, '
            f'alpha={self.alpha}, '
            f'dropout_p={self.dropout_p}, '
            f'adapters={list(self.names)}'
        )


def mark_only_lora_as_trainable(
    model: nn.Module, 
    names: Optional[List[str]] = None
) -> None:
    """
    Freeze all parameters except LoRA adapters.
    
    Args:
        model: The model containing LoRA layers.
        names: Optional list of adapter names to keep trainable.
               If None, all LoRA parameters are trainable.
    """
    names_set = set(names) if names else set()
    
    for n, p in model.named_parameters():
        p.requires_grad = False
        
        # Check if this is a LoRA parameter
        if '.lora_A.' in n or '.lora_B.' in n:
            if len(names_set) == 0:
                # No specific names, enable all LoRA params
                p.requires_grad = True
            else:
                # Check if the adapter name matches
                param_name = n.split('.')[-1]
                if param_name in names_set:
                    p.requires_grad = True


def _lora_state_dict_iter(
    model: nn.Module, 
    names: Optional[List[str]] = None
) -> Iterator[Tuple[str, torch.Tensor]]:
    """
    Iterate over LoRA state dict entries.
    
    Args:
        model: The model containing LoRA layers.
        names: Optional list of adapter names to include.
        
    Yields:
        Tuples of (key, value) for LoRA parameters.
    """
    names_set = set(names) if names else set()
    
    for k, v in model.state_dict().items():
        if '.lora_A.' in k or '.lora_B.' in k:
            if len(names_set) == 0:
                yield k, v
            else:
                param_name = k.split('.')[-1]
                if param_name in names_set:
                    yield k, v


def lora_state_dict(
    model: nn.Module, 
    names: Optional[List[str]] = None
) -> Dict[str, torch.Tensor]:
    """
    Get state dict containing only LoRA parameters.
    
    Args:
        model: The model containing LoRA layers.
        names: Optional list of adapter names to include.
        
    Returns:
        Dictionary of LoRA parameter names to tensors.
    """
    return dict(_lora_state_dict_iter(model, names))


def save_lora(
    model: nn.Module,
    path: str,
    adapter_names: Optional[List[str]] = None,
    metadata: Optional[Dict[str, str]] = None
) -> None:
    """
    Save LoRA weights to a safetensors file.
    
    Args:
        model: The model containing LoRA layers.
        path: Path to save the safetensors file.
        adapter_names: Optional list of adapter names to save.
        metadata: Optional metadata to include in the file.
    """
    state = lora_state_dict(model, adapter_names)
    
    if len(state) == 0:
        raise ValueError("No LoRA parameters found to save")
    
    # Build metadata
    meta = metadata or {}
    meta['format'] = 'pt'
    
    safetensors.save_file(state, path, meta)


def load_lora(
    model: nn.Module,
    path: str,
    strict: bool = True
) -> Tuple[List[str], List[str]]:
    """
    Load LoRA weights from a safetensors file.
    
    Args:
        model: The model to load weights into.
        path: Path to the safetensors file.
        strict: If True, raises error for missing/unexpected keys.
        
    Returns:
        Tuple of (missing_keys, unexpected_keys).
    """
    missing, unexpected = safetensors.load_model(model, path, strict=False)
    
    if strict:
        # Filter to only LoRA keys
        lora_missing = [k for k in missing if '.lora_A.' in k or '.lora_B.' in k]
        lora_unexpected = [k for k in unexpected if '.lora_A.' in k or '.lora_B.' in k]
        
        if lora_missing:
            raise RuntimeError(f"Missing LoRA keys: {lora_missing}")
        if lora_unexpected:
            raise RuntimeError(f"Unexpected LoRA keys: {lora_unexpected}")
    
    return missing, unexpected


def get_lora_parameters(model: nn.Module) -> Iterator[nn.Parameter]:
    """
    Get iterator over all LoRA parameters in a model.
    
    Args:
        model: The model containing LoRA layers.
        
    Yields:
        LoRA parameters.
    """
    for name, param in model.named_parameters():
        if '.lora_A.' in name or '.lora_B.' in name:
            yield param


def count_lora_parameters(model: nn.Module) -> int:
    """
    Count total number of LoRA parameters.
    
    Args:
        model: The model containing LoRA layers.
        
    Returns:
        Total number of LoRA parameters.
    """
    return sum(p.numel() for p in get_lora_parameters(model))


def get_lora_params(model: nn.Module) -> List[nn.Parameter]:
    """
    Get list of all LoRA parameters in a model.
    
    This is a convenience wrapper around get_lora_parameters() that returns
    a list instead of an iterator, useful for combining with other parameter lists.
    
    Args:
        model: The model containing LoRA layers.
        
    Returns:
        List of LoRA parameters.
    """
    return list(get_lora_parameters(model))


def add_lora_to_model(
    model: nn.Module,
    rank: int = 16,
    alpha: float = 16,
    target_modules: Optional[List[str]] = None,
    dropout_p: float = 0.0,
    names: Optional[List[str]] = None,
) -> nn.Module:
    """
    Add LoRA adapters to specified modules in a model.
    
    This function searches for linear layers in the model whose names contain
    any of the target_modules strings, and wraps them with LoRA adapters.
    
    Args:
        model: The model to add LoRA to.
        rank: The rank of the low-rank matrices (default: 16).
        alpha: Scaling factor (default: 16).
        target_modules: List of module name patterns to target (default: ['query', 'value']).
                       A linear layer is wrapped if its name contains any of these strings.
        dropout_p: Dropout probability for LoRA layers (default: 0.0).
        names: List of adapter names for multi-adapter support (default: ['default']).
        
    Returns:
        The modified model with LoRA adapters added.
        
    Example:
        >>> model = EfficientGENALM.from_pretrained(...)
        >>> add_lora_to_model(model, rank=16, alpha=16, target_modules=['query', 'value'])
        >>> mark_only_lora_as_trainable(model)
    """
    if target_modules is None:
        target_modules = ['query', 'value']
    
    # Find all linear layers matching target patterns
    layers_to_replace = []
    
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            # Check if any target pattern is in the module name
            if any(target in name for target in target_modules):
                layers_to_replace.append((name, module))
    
    # Replace layers with LoRA-wrapped versions
    for name, layer in layers_to_replace:
        # Navigate to the parent module and replace the layer
        parts = name.split('.')
        parent = model
        for part in parts[:-1]:
            parent = getattr(parent, part)
        
        # Create LoRA wrapper
        lora_layer = LoRA(
            layer=layer,
            rank=rank,
            alpha=alpha,
            dropout_p=dropout_p,
            names=names,
        )
        
        # Replace the layer
        setattr(parent, parts[-1], lora_layer)
    
    # Freeze base model and enable only LoRA parameters
    mark_only_lora_as_trainable(model, names)
    
    return model
