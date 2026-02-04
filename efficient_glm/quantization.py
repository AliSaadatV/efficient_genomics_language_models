"""
Quantization utilities for Efficient GENA-LM and Nucleotide Transformer.

Supports:
- 4-bit quantization using bitsandbytes (QLoRA-style)
- 8-bit quantization using bitsandbytes (LLM.int8)
- Conservative quantization mode for NT models (keeps SwiGLU in FP16)

NT models require special handling due to:
1. SwiGLU activation: gate * up multiplication amplifies quantization errors
2. Rotary Position Embeddings (RoPE): rotations are sensitive to precision
3. Combined fc1 weights: some models combine gate/up projections

Conservative mode (recommended for NT):
- Quantizes only attention Q, K, V, output projections
- Keeps SwiGLU gate_proj, up_proj, down_proj in higher precision (BF16/FP16)
- Maintains better embedding accuracy with moderate memory savings

Aggressive mode (original behavior):
- Quantizes all linear layers including SwiGLU
- Maximum memory savings but significant accuracy loss on NT models
"""

from typing import Optional, Literal
import warnings

import torch
from torch import nn
from tqdm import tqdm

try:
    import bitsandbytes as bnb
    from bitsandbytes.nn import Linear4bit, Linear8bitLt
    BITSANDBYTES_AVAILABLE = True
except ImportError:
    bnb = None
    Linear4bit = None
    Linear8bitLt = None
    BITSANDBYTES_AVAILABLE = False


# Quantization strategy types
QuantStrategy = Literal['conservative', 'aggressive']


def check_bitsandbytes():
    """Check if bitsandbytes is available."""
    if not BITSANDBYTES_AVAILABLE:
        raise ImportError(
            "bitsandbytes is required for quantization. "
            "Install with: pip install bitsandbytes"
        )


def load_model_4bit(
    model: nn.Module,
    model_name_or_path: str,
    device: str,
    trust_remote_code: bool = True,
) -> nn.Module:
    """
    Load model with 4-bit quantization (QLoRA-style).
    
    Uses NormalFloat (NF4) data type which is optimal for normally
    distributed weights, common in neural networks.
    
    Args:
        model: The EfficientGENALM model to load weights into.
        model_name_or_path: HuggingFace model name or path.
        device: Target device (must be CUDA).
        trust_remote_code: Allow custom model code.
        
    Returns:
        Model with 4-bit quantized linear layers.
    """
    check_bitsandbytes()
    
    from transformers import AutoModel
    
    # Load original model weights (use safetensors to avoid torch.load vulnerability CVE-2025-32434)
    hf_model = AutoModel.from_pretrained(
        model_name_or_path,
        trust_remote_code=trust_remote_code,
        use_safetensors=True,
    )
    hf_state = hf_model.state_dict()
    
    # Convert linear layers to 4-bit
    model = _convert_to_4bit(model, hf_state, device)
    
    # Clean up
    del hf_model
    torch.cuda.empty_cache()
    
    return model


def load_model_8bit(
    model: nn.Module,
    model_name_or_path: str,
    device: str,
    trust_remote_code: bool = True,
) -> nn.Module:
    """
    Load model with 8-bit quantization (LLM.int8).
    
    Uses mixed-precision decomposition that keeps outlier features
    in FP16 while quantizing the rest to int8.
    
    Note: 8-bit inference is typically slower than FP16 due to
    quantization/dequantization overhead.
    
    Args:
        model: The EfficientGENALM model to load weights into.
        model_name_or_path: HuggingFace model name or path.
        device: Target device (must be CUDA).
        trust_remote_code: Allow custom model code.
        
    Returns:
        Model with 8-bit quantized linear layers.
    """
    check_bitsandbytes()
    
    from transformers import AutoModel
    
    # Load original model weights (use safetensors to avoid torch.load vulnerability CVE-2025-32434)
    hf_model = AutoModel.from_pretrained(
        model_name_or_path,
        trust_remote_code=trust_remote_code,
        use_safetensors=True,
    )
    hf_state = hf_model.state_dict()
    
    # Convert linear layers to 8-bit
    model = _convert_to_8bit(model, hf_state, device)
    
    # Clean up
    del hf_model
    torch.cuda.empty_cache()
    
    return model


# =============================================================================
# NT Model Quantization Functions
# =============================================================================

def load_nt_model_4bit(
    model: nn.Module,
    model_name_or_path: str,
    device: str,
    trust_remote_code: bool = True,
    strategy: QuantStrategy = 'conservative',
) -> nn.Module:
    """
    Load NT model with 4-bit quantization (QLoRA-style).
    
    Uses the NT-specific weight loading to avoid AutoModel issues
    with SwiGLU weight dimension mismatch.
    
    Args:
        model: The EfficientNT model to load weights into.
        model_name_or_path: HuggingFace model name or path.
        device: Target device (must be CUDA).
        trust_remote_code: Allow custom model code.
        strategy: Quantization strategy:
            - 'conservative': Keep SwiGLU in FP16 (recommended, better accuracy)
            - 'aggressive': Quantize all layers (max memory savings, lower accuracy)
        
    Returns:
        Model with 4-bit quantized linear layers.
    """
    check_bitsandbytes()
    
    # Import weight loader from shared module (avoids circular import)
    from .model_utils import load_hf_weights
    
    # Load weights using shared loader (handles safetensors correctly)
    hf_state = load_hf_weights(model_name_or_path)
    
    # Convert linear layers to 4-bit based on strategy
    if strategy == 'conservative':
        model = _convert_nt_to_4bit_conservative(model, hf_state, device)
    else:
        model = _convert_nt_to_4bit_aggressive(model, hf_state, device)
    
    # Clean up
    del hf_state
    torch.cuda.empty_cache()
    
    return model


def load_nt_model_8bit(
    model: nn.Module,
    model_name_or_path: str,
    device: str,
    trust_remote_code: bool = True,
    strategy: QuantStrategy = 'conservative',
) -> nn.Module:
    """
    Load NT model with 8-bit quantization (LLM.int8).
    
    Uses the NT-specific weight loading to avoid AutoModel issues
    with SwiGLU weight dimension mismatch.
    
    Args:
        model: The EfficientNT model to load weights into.
        model_name_or_path: HuggingFace model name or path.
        device: Target device (must be CUDA).
        trust_remote_code: Allow custom model code.
        strategy: Quantization strategy:
            - 'conservative': Keep SwiGLU in FP16 (recommended, better accuracy)
            - 'aggressive': Quantize all layers (max memory savings, lower accuracy)
        
    Returns:
        Model with 8-bit quantized linear layers.
    """
    check_bitsandbytes()
    
    # Import weight loader from shared module (avoids circular import)
    from .model_utils import load_hf_weights
    
    # Load weights using shared loader (handles safetensors correctly)
    hf_state = load_hf_weights(model_name_or_path)
    
    # Convert linear layers to 8-bit based on strategy
    if strategy == 'conservative':
        model = _convert_nt_to_8bit_conservative(model, hf_state, device)
    else:
        model = _convert_nt_to_8bit_aggressive(model, hf_state, device)
    
    # Clean up
    del hf_state
    torch.cuda.empty_cache()
    
    return model


def _find_nt_layer_prefix(hf_state: dict) -> str:
    """Find the layer prefix used in NT state dict (e.g., 'esm.encoder.layer')."""
    for prefix in ['esm.encoder.layer', 'encoder.layer', 'transformer.h']:
        test_key = f'{prefix}.0.attention.self.query.weight'
        if test_key in hf_state:
            return prefix
    
    # Try to find dynamically
    for key in hf_state.keys():
        if 'attention.self.query.weight' in key:
            return key.rsplit('.', 5)[0]
    
    raise ValueError("Could not determine layer prefix from state dict keys")


def _find_nt_embedding_key(hf_state: dict) -> str:
    """Find the embedding weight key in NT state dict."""
    for key in ['esm.embeddings.word_embeddings.weight', 
                'embeddings.word_embeddings.weight',
                'transformer.wte.weight']:
        if key in hf_state:
            return key
    raise ValueError("Could not find embedding weights in state dict")


def _load_swiglu_weights_fp16(
    layer,
    hf_state: dict,
    prefix: str,
    device: str,
    dtype: torch.dtype = torch.bfloat16,
) -> None:
    """
    Load SwiGLU weights in higher precision (FP16/BF16) instead of quantizing.
    
    This preserves accuracy for the gated multiplication in SwiGLU:
        output = silu(gate_proj(x)) * up_proj(x)
    
    Quantization errors in gate_proj and up_proj compound through multiplication,
    so keeping these in higher precision significantly improves embedding accuracy.
    
    Args:
        layer: The FlashNTLayer containing the SwiGLU MLP.
        hf_state: State dict with original weights.
        prefix: Layer prefix in state dict (e.g., 'esm.encoder.layer.0').
        device: Target device.
        dtype: Target dtype (default: bfloat16).
    """
    # Check for separate gate/up projections or combined fc1
    gate_key = f'{prefix}.intermediate.gate_proj.weight'
    up_key = f'{prefix}.intermediate.up_proj.weight'
    fc1_key = f'{prefix}.intermediate.dense.weight'
    down_key = f'{prefix}.output.dense.weight'
    
    with torch.no_grad():
        if gate_key in hf_state and up_key in hf_state:
            # Separate gate and up projections (explicit SwiGLU naming)
            layer.mlp.gate_proj.weight.copy_(hf_state[gate_key].to(dtype))
            layer.mlp.up_proj.weight.copy_(hf_state[up_key].to(dtype))
            
            # Handle biases if present (NT models typically don't have bias in SwiGLU)
            gate_bias_key = f'{prefix}.intermediate.gate_proj.bias'
            up_bias_key = f'{prefix}.intermediate.up_proj.bias'
            if gate_bias_key in hf_state and layer.mlp.gate_proj.bias is not None:
                layer.mlp.gate_proj.bias.copy_(hf_state[gate_bias_key].to(dtype))
            if up_bias_key in hf_state and layer.mlp.up_proj.bias is not None:
                layer.mlp.up_proj.bias.copy_(hf_state[up_bias_key].to(dtype))
                
        elif fc1_key in hf_state:
            # Combined fc1 - need to split for SwiGLU
            # NT models store gate||up concatenated in fc1
            fc1_weight = hf_state[fc1_key]
            
            # Get the expected intermediate size from the model
            expected_intermediate_size = layer.mlp.gate_proj.weight.shape[0]
            actual_fc1_size = fc1_weight.shape[0]
            
            # Verify dimensions match expected split
            if actual_fc1_size == 2 * expected_intermediate_size:
                # Standard case: fc1 = [gate_weight; up_weight]
                gate_weight = fc1_weight[:expected_intermediate_size]
                up_weight = fc1_weight[expected_intermediate_size:]
            elif actual_fc1_size == expected_intermediate_size:
                # Some models might have separate storage but same key pattern
                # In this case, use same weights for both (will be wrong but handles edge case)
                warnings.warn(
                    f"fc1 weight size ({actual_fc1_size}) equals intermediate size "
                    f"({expected_intermediate_size}). This may indicate incorrect weight loading."
                )
                gate_weight = fc1_weight
                up_weight = fc1_weight
            else:
                raise ValueError(
                    f"Unexpected fc1 weight size: {actual_fc1_size}. "
                    f"Expected {2 * expected_intermediate_size} (2x intermediate) "
                    f"or {expected_intermediate_size}."
                )
            
            layer.mlp.gate_proj.weight.copy_(gate_weight.to(dtype))
            layer.mlp.up_proj.weight.copy_(up_weight.to(dtype))
        
        # Down projection
        if down_key in hf_state:
            layer.mlp.down_proj.weight.copy_(hf_state[down_key].to(dtype))
            down_bias_key = f'{prefix}.output.dense.bias'
            if down_bias_key in hf_state and layer.mlp.down_proj.bias is not None:
                layer.mlp.down_proj.bias.copy_(hf_state[down_bias_key].to(dtype))
    
    # Move SwiGLU module to device
    layer.mlp = layer.mlp.to(device)


def _convert_nt_to_4bit_conservative(
    model: nn.Module,
    hf_state: dict,
    device: str,
) -> nn.Module:
    """
    Convert NT model's attention layers to 4-bit, keeping SwiGLU in FP16.
    
    This conservative approach preserves accuracy by:
    1. Quantizing only attention Q, K, V, and output projections
    2. Keeping SwiGLU gate_proj, up_proj, down_proj in BF16/FP16
    3. Keeping embeddings, layer norms, and LM head in higher precision
    
    This is the recommended approach for NT models as SwiGLU's gated
    multiplication amplifies quantization errors.
    
    Args:
        model: The EfficientNT model to quantize.
        hf_state: State dict with original weights.
        device: Target device (must be CUDA).
        
    Returns:
        Model with attention layers quantized and SwiGLU in FP16.
    """
    dtype = model.embeddings.word_embeddings.weight.dtype
    
    # Load non-quantized weights first (embeddings, layer norms)
    _load_nt_non_quantized_weights(model, hf_state, device)
    
    # Find layer prefix
    layer_prefix = _find_nt_layer_prefix(hf_state)
    
    # Convert only attention layers to 4-bit, keep SwiGLU in FP16
    for i, layer in enumerate(tqdm(model.encoder.layer, desc='Loading 4-bit NT (conservative)')):
        prefix = f'{layer_prefix}.{i}'
        
        # Attention Q, K, V - QUANTIZE
        layer.attention.self.query = _make_4bit_linear(
            layer.attention.self.query,
            hf_state[f'{prefix}.attention.self.query.weight'],
            hf_state.get(f'{prefix}.attention.self.query.bias'),
            device,
        )
        layer.attention.self.key = _make_4bit_linear(
            layer.attention.self.key,
            hf_state[f'{prefix}.attention.self.key.weight'],
            hf_state.get(f'{prefix}.attention.self.key.bias'),
            device,
        )
        layer.attention.self.value = _make_4bit_linear(
            layer.attention.self.value,
            hf_state[f'{prefix}.attention.self.value.weight'],
            hf_state.get(f'{prefix}.attention.self.value.bias'),
            device,
        )
        
        # Attention output - QUANTIZE
        layer.attention.output = _make_4bit_linear(
            layer.attention.output,
            hf_state[f'{prefix}.attention.output.dense.weight'],
            hf_state.get(f'{prefix}.attention.output.dense.bias'),
            device,
        )
        
        # SwiGLU FFN - KEEP IN FP16 (critical for accuracy!)
        _load_swiglu_weights_fp16(layer, hf_state, prefix, device, dtype)
        
        # Move layer norms to device
        if hasattr(layer.attention, 'attention_norm'):
            layer.attention.attention_norm = layer.attention.attention_norm.to(device)
        if hasattr(layer, 'ffn_norm'):
            layer.ffn_norm = layer.ffn_norm.to(device)
        
        # Ensure RoPE buffers live on the same device as inputs
        if hasattr(layer.attention, 'self') and hasattr(layer.attention.self, 'rotary_emb'):
            layer.attention.self.rotary_emb = layer.attention.self.rotary_emb.to(device)
    
    # Move encoder final layer norm to device
    if hasattr(model.encoder, 'final_layer_norm'):
        model.encoder.final_layer_norm = model.encoder.final_layer_norm.to(device)
    elif hasattr(model.encoder, 'layer_norm'):
        model.encoder.layer_norm = model.encoder.layer_norm.to(device)
    
    # LM head (keep in higher precision)
    _load_nt_lm_head_weights(model, hf_state, device)
    
    # Move pooler to device if it exists
    if hasattr(model, 'pooler'):
        model.pooler = model.pooler.to(device)
    
    # Final device sync
    model.embeddings = model.embeddings.to(device)
    
    return model


def _convert_nt_to_4bit_aggressive(
    model: nn.Module,
    hf_state: dict,
    device: str,
) -> nn.Module:
    """
    Convert ALL NT model's linear layers to 4-bit (aggressive quantization).
    
    WARNING: This quantizes SwiGLU layers which significantly degrades
    embedding accuracy due to error amplification in the gated multiplication.
    Use conservative mode for better accuracy.
    
    Args:
        model: The EfficientNT model to quantize.
        hf_state: State dict with original weights.
        device: Target device (must be CUDA).
        
    Returns:
        Model with all linear layers quantized to 4-bit.
    """
    # Load non-quantized weights first (embeddings, layer norms)
    _load_nt_non_quantized_weights(model, hf_state, device)
    
    # Find layer prefix
    layer_prefix = _find_nt_layer_prefix(hf_state)
    
    # Convert attention and FFN layers to 4-bit
    for i, layer in enumerate(tqdm(model.encoder.layer, desc='Loading 4-bit NT (aggressive)')):
        prefix = f'{layer_prefix}.{i}'
        
        # Attention Q, K, V
        layer.attention.self.query = _make_4bit_linear(
            layer.attention.self.query,
            hf_state[f'{prefix}.attention.self.query.weight'],
            hf_state.get(f'{prefix}.attention.self.query.bias'),
            device,
        )
        layer.attention.self.key = _make_4bit_linear(
            layer.attention.self.key,
            hf_state[f'{prefix}.attention.self.key.weight'],
            hf_state.get(f'{prefix}.attention.self.key.bias'),
            device,
        )
        layer.attention.self.value = _make_4bit_linear(
            layer.attention.self.value,
            hf_state[f'{prefix}.attention.self.value.weight'],
            hf_state.get(f'{prefix}.attention.self.value.bias'),
            device,
        )
        
        # Attention output
        layer.attention.output = _make_4bit_linear(
            layer.attention.output,
            hf_state[f'{prefix}.attention.output.dense.weight'],
            hf_state.get(f'{prefix}.attention.output.dense.bias'),
            device,
        )
        
        # FFN - NT uses SwiGLU - QUANTIZE (aggressive mode)
        gate_key = f'{prefix}.intermediate.gate_proj.weight'
        up_key = f'{prefix}.intermediate.up_proj.weight'
        fc1_key = f'{prefix}.intermediate.dense.weight'
        
        if gate_key in hf_state and up_key in hf_state:
            # Separate gate and up projections (SwiGLU)
            layer.mlp.gate_proj = _make_4bit_linear(
                layer.mlp.gate_proj,
                hf_state[gate_key],
                hf_state.get(f'{prefix}.intermediate.gate_proj.bias'),
                device,
            )
            layer.mlp.up_proj = _make_4bit_linear(
                layer.mlp.up_proj,
                hf_state[up_key],
                hf_state.get(f'{prefix}.intermediate.up_proj.bias'),
                device,
            )
        elif fc1_key in hf_state:
            # Combined fc1 (needs to be split for SwiGLU)
            fc1_weight = hf_state[fc1_key]
            expected_intermediate_size = layer.mlp.gate_proj.weight.shape[0]
            actual_fc1_size = fc1_weight.shape[0]
            
            if actual_fc1_size == 2 * expected_intermediate_size:
                gate_weight = fc1_weight[:expected_intermediate_size]
                up_weight = fc1_weight[expected_intermediate_size:]
            else:
                warnings.warn(
                    f"Unexpected fc1 weight size: {actual_fc1_size}. "
                    f"Using full weight for both gate and up projections."
                )
                gate_weight = fc1_weight[:expected_intermediate_size]
                up_weight = fc1_weight[:expected_intermediate_size]
            
            layer.mlp.gate_proj = _make_4bit_linear(
                layer.mlp.gate_proj,
                gate_weight,
                None,
                device,
            )
            layer.mlp.up_proj = _make_4bit_linear(
                layer.mlp.up_proj,
                up_weight,
                None,
                device,
            )
        
        # FFN output (down projection)
        down_key = f'{prefix}.output.dense.weight'
        if down_key in hf_state:
            layer.mlp.down_proj = _make_4bit_linear(
                layer.mlp.down_proj,
                hf_state[down_key],
                hf_state.get(f'{prefix}.output.dense.bias'),
                device,
            )
        
        # Move layer norms to device
        if hasattr(layer.attention, 'attention_norm'):
            layer.attention.attention_norm = layer.attention.attention_norm.to(device)
        if hasattr(layer, 'ffn_norm'):
            layer.ffn_norm = layer.ffn_norm.to(device)
        # Ensure RoPE buffers live on the same device as inputs
        if hasattr(layer.attention, 'self') and hasattr(layer.attention.self, 'rotary_emb'):
            layer.attention.self.rotary_emb = layer.attention.self.rotary_emb.to(device)
    
    # Move encoder final layer norm to device
    if hasattr(model.encoder, 'final_layer_norm'):
        model.encoder.final_layer_norm = model.encoder.final_layer_norm.to(device)
    elif hasattr(model.encoder, 'layer_norm'):
        model.encoder.layer_norm = model.encoder.layer_norm.to(device)
    
    # LM head (keep in higher precision)
    _load_nt_lm_head_weights(model, hf_state, device)
    
    # Move pooler to device if it exists
    if hasattr(model, 'pooler'):
        model.pooler = model.pooler.to(device)
    
    # Final device sync
    model.embeddings = model.embeddings.to(device)
    
    return model


def _convert_nt_to_8bit_conservative(
    model: nn.Module,
    hf_state: dict,
    device: str,
) -> nn.Module:
    """
    Convert NT attention layers to 8-bit, keeping SwiGLU in FP16.
    
    This is the RECOMMENDED approach for NT models. Keeps SwiGLU in higher
    precision to avoid error amplification through the gated multiplication.
    """
    dtype = model.embeddings.word_embeddings.weight.dtype
    
    # Load non-quantized weights first (embeddings, layer norms)
    _load_nt_non_quantized_weights(model, hf_state, device)
    
    # Find layer prefix
    layer_prefix = _find_nt_layer_prefix(hf_state)
    
    # Convert only attention layers to 8-bit, keep SwiGLU in FP16
    for i, layer in enumerate(tqdm(model.encoder.layer, desc='Loading 8-bit NT (conservative)')):
        prefix = f'{layer_prefix}.{i}'
        
        # Attention Q, K, V - QUANTIZE
        layer.attention.self.query = _make_8bit_linear(
            layer.attention.self.query,
            hf_state[f'{prefix}.attention.self.query.weight'],
            hf_state.get(f'{prefix}.attention.self.query.bias'),
            device,
        )
        layer.attention.self.key = _make_8bit_linear(
            layer.attention.self.key,
            hf_state[f'{prefix}.attention.self.key.weight'],
            hf_state.get(f'{prefix}.attention.self.key.bias'),
            device,
        )
        layer.attention.self.value = _make_8bit_linear(
            layer.attention.self.value,
            hf_state[f'{prefix}.attention.self.value.weight'],
            hf_state.get(f'{prefix}.attention.self.value.bias'),
            device,
        )
        
        # Attention output - QUANTIZE
        layer.attention.output = _make_8bit_linear(
            layer.attention.output,
            hf_state[f'{prefix}.attention.output.dense.weight'],
            hf_state.get(f'{prefix}.attention.output.dense.bias'),
            device,
        )
        
        # SwiGLU FFN - KEEP IN FP16 (critical for accuracy!)
        _load_swiglu_weights_fp16(layer, hf_state, prefix, device, dtype)
        
        # Move layer norms to device
        if hasattr(layer.attention, 'attention_norm'):
            layer.attention.attention_norm = layer.attention.attention_norm.to(device)
        if hasattr(layer, 'ffn_norm'):
            layer.ffn_norm = layer.ffn_norm.to(device)
        
        # Ensure RoPE buffers live on the same device
        if hasattr(layer.attention, 'self') and hasattr(layer.attention.self, 'rotary_emb'):
            layer.attention.self.rotary_emb = layer.attention.self.rotary_emb.to(device)
    
    # Move encoder final layer norm to device
    if hasattr(model.encoder, 'final_layer_norm'):
        model.encoder.final_layer_norm = model.encoder.final_layer_norm.to(device)
    elif hasattr(model.encoder, 'layer_norm'):
        model.encoder.layer_norm = model.encoder.layer_norm.to(device)
    
    # LM head (keep in higher precision)
    _load_nt_lm_head_weights(model, hf_state, device)
    
    # Move pooler to device if it exists
    if hasattr(model, 'pooler'):
        model.pooler = model.pooler.to(device)
    
    # Final device sync
    model.embeddings = model.embeddings.to(device)
    
    return model


def _convert_nt_to_8bit_aggressive(
    model: nn.Module,
    hf_state: dict,
    device: str,
) -> nn.Module:
    """
    Convert ALL NT linear layers to 8-bit (aggressive, lower accuracy).
    
    WARNING: Quantizing SwiGLU significantly degrades embedding accuracy.
    """
    # Load non-quantized weights first (embeddings, layer norms)
    _load_nt_non_quantized_weights(model, hf_state, device)
    
    # Find layer prefix
    layer_prefix = _find_nt_layer_prefix(hf_state)
    
    # Convert ALL layers to 8-bit
    for i, layer in enumerate(tqdm(model.encoder.layer, desc='Loading 8-bit NT (aggressive)')):
        prefix = f'{layer_prefix}.{i}'
        
        # Attention Q, K, V
        layer.attention.self.query = _make_8bit_linear(
            layer.attention.self.query,
            hf_state[f'{prefix}.attention.self.query.weight'],
            hf_state.get(f'{prefix}.attention.self.query.bias'),
            device,
        )
        layer.attention.self.key = _make_8bit_linear(
            layer.attention.self.key,
            hf_state[f'{prefix}.attention.self.key.weight'],
            hf_state.get(f'{prefix}.attention.self.key.bias'),
            device,
        )
        layer.attention.self.value = _make_8bit_linear(
            layer.attention.self.value,
            hf_state[f'{prefix}.attention.self.value.weight'],
            hf_state.get(f'{prefix}.attention.self.value.bias'),
            device,
        )
        
        # Attention output
        layer.attention.output = _make_8bit_linear(
            layer.attention.output,
            hf_state[f'{prefix}.attention.output.dense.weight'],
            hf_state.get(f'{prefix}.attention.output.dense.bias'),
            device,
        )
        
        # SwiGLU FFN - QUANTIZE (aggressive)
        gate_key = f'{prefix}.intermediate.gate_proj.weight'
        up_key = f'{prefix}.intermediate.up_proj.weight'
        fc1_key = f'{prefix}.intermediate.dense.weight'
        
        if gate_key in hf_state and up_key in hf_state:
            layer.mlp.gate_proj = _make_8bit_linear(
                layer.mlp.gate_proj,
                hf_state[gate_key],
                hf_state.get(f'{prefix}.intermediate.gate_proj.bias'),
                device,
            )
            layer.mlp.up_proj = _make_8bit_linear(
                layer.mlp.up_proj,
                hf_state[up_key],
                hf_state.get(f'{prefix}.intermediate.up_proj.bias'),
                device,
            )
        elif fc1_key in hf_state:
            fc1_weight = hf_state[fc1_key]
            expected_size = layer.mlp.gate_proj.weight.shape[0]
            actual_size = fc1_weight.shape[0]
            
            if actual_size == 2 * expected_size:
                gate_weight = fc1_weight[:expected_size]
                up_weight = fc1_weight[expected_size:]
            else:
                gate_weight = fc1_weight[:expected_size]
                up_weight = fc1_weight[:expected_size]
            
            layer.mlp.gate_proj = _make_8bit_linear(
                layer.mlp.gate_proj, gate_weight, None, device,
            )
            layer.mlp.up_proj = _make_8bit_linear(
                layer.mlp.up_proj, up_weight, None, device,
            )
        
        # Down projection
        down_key = f'{prefix}.output.dense.weight'
        if down_key in hf_state:
            layer.mlp.down_proj = _make_8bit_linear(
                layer.mlp.down_proj,
                hf_state[down_key],
                hf_state.get(f'{prefix}.output.dense.bias'),
                device,
            )
        
        # Move layer norms to device
        if hasattr(layer.attention, 'attention_norm'):
            layer.attention.attention_norm = layer.attention.attention_norm.to(device)
        if hasattr(layer, 'ffn_norm'):
            layer.ffn_norm = layer.ffn_norm.to(device)
        if hasattr(layer.attention, 'self') and hasattr(layer.attention.self, 'rotary_emb'):
            layer.attention.self.rotary_emb = layer.attention.self.rotary_emb.to(device)
    
    # Move encoder final layer norm to device
    if hasattr(model.encoder, 'final_layer_norm'):
        model.encoder.final_layer_norm = model.encoder.final_layer_norm.to(device)
    elif hasattr(model.encoder, 'layer_norm'):
        model.encoder.layer_norm = model.encoder.layer_norm.to(device)
    
    # LM head (keep in higher precision)
    _load_nt_lm_head_weights(model, hf_state, device)
    
    if hasattr(model, 'pooler'):
        model.pooler = model.pooler.to(device)
    
    model.embeddings = model.embeddings.to(device)
    
    return model


def _load_nt_non_quantized_weights(model: nn.Module, hf_state: dict, device: str) -> None:
    """Load non-quantized weights for NT model (embeddings, layer norms).
    
    FlashNTLayer structure:
    - layer.attention.attention_norm (Pre-LN for attention)
    - layer.ffn_norm (Pre-LN for FFN, NOT layer.output.layer_norm)
    - layer.mlp (SwiGLU FFN)
    """
    dtype = model.embeddings.word_embeddings.weight.dtype
    
    with torch.no_grad():
        # Embeddings - must be moved to device for token lookups
        emb_key = _find_nt_embedding_key(hf_state)
        model.embeddings.word_embeddings.weight.copy_(
            hf_state[emb_key].to(dtype)
        )
        
        # Layer norms for each layer
        layer_prefix = _find_nt_layer_prefix(hf_state)
        
        for i, layer in enumerate(model.encoder.layer):
            prefix = f'{layer_prefix}.{i}'
            
            # Attention LayerNorm (Pre-LN) - FlashNTLayer uses layer.attention.attention_norm
            ln_key = f'{prefix}.attention.LayerNorm.weight'
            if ln_key not in hf_state:
                ln_key = f'{prefix}.attention.output.LayerNorm.weight'
            if ln_key in hf_state and hasattr(layer.attention, 'attention_norm'):
                layer.attention.attention_norm.weight.copy_(hf_state[ln_key].to(dtype))
                ln_bias_key = ln_key.replace('.weight', '.bias')
                if ln_bias_key in hf_state and layer.attention.attention_norm.bias is not None:
                    layer.attention.attention_norm.bias.copy_(hf_state[ln_bias_key].to(dtype))
            
            # FFN LayerNorm (Pre-LN) - FlashNTLayer uses layer.ffn_norm (NOT layer.output.layer_norm)
            ffn_ln_key = f'{prefix}.output.LayerNorm.weight'
            if ffn_ln_key in hf_state and hasattr(layer, 'ffn_norm'):
                layer.ffn_norm.weight.copy_(hf_state[ffn_ln_key].to(dtype))
                ffn_ln_bias_key = ffn_ln_key.replace('.weight', '.bias')
                if ffn_ln_bias_key in hf_state and layer.ffn_norm.bias is not None:
                    layer.ffn_norm.bias.copy_(hf_state[ffn_ln_bias_key].to(dtype))
        
        # Final layer norm (NT uses final_layer_norm, not layer_norm)
        for key in ['esm.encoder.emb_layer_norm_after.weight', 
                    'encoder.emb_layer_norm_after.weight',
                    'encoder.layer_norm.weight']:
            if key in hf_state:
                # Check for final_layer_norm first (NT models)
                if hasattr(model.encoder, 'final_layer_norm'):
                    model.encoder.final_layer_norm.weight.copy_(hf_state[key].to(dtype))
                    bias_key = key.replace('.weight', '.bias')
                    if bias_key in hf_state and model.encoder.final_layer_norm.bias is not None:
                        model.encoder.final_layer_norm.bias.copy_(hf_state[bias_key].to(dtype))
                    break
                # Fall back to layer_norm if final_layer_norm doesn't exist
                elif hasattr(model.encoder, 'layer_norm'):
                    model.encoder.layer_norm.weight.copy_(hf_state[key].to(dtype))
                    bias_key = key.replace('.weight', '.bias')
                    if bias_key in hf_state and model.encoder.layer_norm.bias is not None:
                        model.encoder.layer_norm.bias.copy_(hf_state[bias_key].to(dtype))
                    break
    
    # Move entire embedding module to device (critical for token lookups)
    model.embeddings = model.embeddings.to(device)
    
    # Move all layer norm modules to device (critical to avoid device mismatch errors)
    # Use assignment like GENALM does to ensure proper device placement
    for layer in model.encoder.layer:
        if hasattr(layer.attention, 'attention_norm'):
            layer.attention.attention_norm = layer.attention.attention_norm.to(device)
        if hasattr(layer, 'ffn_norm'):
            layer.ffn_norm = layer.ffn_norm.to(device)
    
    # Move encoder final layer norm to device if it exists (NT uses final_layer_norm, not layer_norm)
    if hasattr(model.encoder, 'final_layer_norm'):
        model.encoder.final_layer_norm = model.encoder.final_layer_norm.to(device)
    elif hasattr(model.encoder, 'layer_norm'):
        model.encoder.layer_norm = model.encoder.layer_norm.to(device)
    
    # Move pooler to device if it exists
    if hasattr(model, 'pooler'):
        model.pooler = model.pooler.to(device)


def _load_nt_lm_head_weights(model: nn.Module, hf_state: dict, device: str) -> None:
    """Load LM head weights for NT model (non-quantized for accuracy).
    
    NT models have a structured LM head with dense, layer_norm, and decoder submodules.
    """
    if not hasattr(model, 'lm_head'):
        return
    
    dtype = model.embeddings.word_embeddings.weight.dtype
    
    with torch.no_grad():
        # Load dense layer weights
        lm_dense_key = None
        for key in ['lm_head.dense.weight', 'cls.predictions.transform.dense.weight']:
            if key in hf_state:
                lm_dense_key = key
                break
        
        if lm_dense_key and hasattr(model.lm_head, 'dense'):
            model.lm_head.dense.weight.copy_(hf_state[lm_dense_key].to(dtype))
            dense_bias_key = lm_dense_key.replace('.weight', '.bias')
            if dense_bias_key in hf_state and model.lm_head.dense.bias is not None:
                model.lm_head.dense.bias.copy_(hf_state[dense_bias_key].to(dtype))
        
        # Load layer norm weights
        lm_ln_key = None
        for key in ['lm_head.layer_norm.weight', 'cls.predictions.transform.LayerNorm.weight']:
            if key in hf_state:
                lm_ln_key = key
                break
        
        if lm_ln_key and hasattr(model.lm_head, 'layer_norm'):
            model.lm_head.layer_norm.weight.copy_(hf_state[lm_ln_key].to(dtype))
            ln_bias_key = lm_ln_key.replace('.weight', '.bias')
            if ln_bias_key in hf_state and model.lm_head.layer_norm.bias is not None:
                model.lm_head.layer_norm.bias.copy_(hf_state[ln_bias_key].to(dtype))
        
        # Load decoder weights
        decoder_key = None
        for key in ['lm_head.decoder.weight', 'cls.predictions.decoder.weight', 'lm_head.weight', 'esm.lm_head.weight']:
            if key in hf_state:
                decoder_key = key
                break
        
        if decoder_key and hasattr(model.lm_head, 'decoder'):
            model.lm_head.decoder.weight.copy_(hf_state[decoder_key].to(dtype))
            decoder_bias_key = decoder_key.replace('.weight', '.bias')
            if decoder_bias_key in hf_state and model.lm_head.decoder.bias is not None:
                model.lm_head.decoder.bias.copy_(hf_state[decoder_bias_key].to(dtype))
            elif 'lm_head.bias' in hf_state and model.lm_head.decoder.bias is not None:
                # NT models sometimes have a separate lm_head.bias key
                model.lm_head.decoder.bias.copy_(hf_state['lm_head.bias'].to(dtype))
    
    # Move entire LM head module to device using assignment (like GENALM)
    model.lm_head = model.lm_head.to(device)


def _convert_to_4bit(
    model: nn.Module,
    hf_state: dict,
    device: str,
) -> nn.Module:
    """Convert model's linear layers to 4-bit quantized versions."""
    
    # Load non-quantized weights first (embeddings, layer norms)
    _load_non_quantized_weights(model, hf_state, device)
    
    # Convert attention layers to 4-bit
    for i, layer in enumerate(tqdm(model.encoder.layer, desc='Loading 4-bit layers')):
        prefix = f'bert.encoder.layer.{i}'
        
        # Attention Q, K, V
        layer.attention.self.query = _make_4bit_linear(
            layer.attention.self.query,
            hf_state[f'{prefix}.attention.self.query.weight'],
            hf_state[f'{prefix}.attention.self.query.bias'],
            device,
        )
        layer.attention.self.key = _make_4bit_linear(
            layer.attention.self.key,
            hf_state[f'{prefix}.attention.self.key.weight'],
            hf_state[f'{prefix}.attention.self.key.bias'],
            device,
        )
        layer.attention.self.value = _make_4bit_linear(
            layer.attention.self.value,
            hf_state[f'{prefix}.attention.self.value.weight'],
            hf_state[f'{prefix}.attention.self.value.bias'],
            device,
        )
        
        # Attention output
        layer.attention.output = _make_4bit_linear(
            layer.attention.output,
            hf_state[f'{prefix}.attention.output.dense.weight'],
            hf_state[f'{prefix}.attention.output.dense.bias'],
            device,
        )
        
        # FFN
        layer.intermediate.dense = _make_4bit_linear(
            layer.intermediate.dense,
            hf_state[f'{prefix}.intermediate.dense.weight'],
            hf_state[f'{prefix}.intermediate.dense.bias'],
            device,
        )
        layer.output.dense = _make_4bit_linear(
            layer.output.dense,
            hf_state[f'{prefix}.output.dense.weight'],
            hf_state[f'{prefix}.output.dense.bias'],
            device,
        )
    
    # LM head (keep in higher precision for better output quality)
    _load_lm_head_weights(model, hf_state, device)
    
    return model


def _convert_to_8bit(
    model: nn.Module,
    hf_state: dict,
    device: str,
) -> nn.Module:
    """Convert model's linear layers to 8-bit quantized versions."""
    
    # Load non-quantized weights first
    _load_non_quantized_weights(model, hf_state, device)
    
    # Convert attention layers to 8-bit
    for i, layer in enumerate(tqdm(model.encoder.layer, desc='Loading 8-bit layers')):
        prefix = f'bert.encoder.layer.{i}'
        
        # Attention Q, K, V
        layer.attention.self.query = _make_8bit_linear(
            layer.attention.self.query,
            hf_state[f'{prefix}.attention.self.query.weight'],
            hf_state[f'{prefix}.attention.self.query.bias'],
            device,
        )
        layer.attention.self.key = _make_8bit_linear(
            layer.attention.self.key,
            hf_state[f'{prefix}.attention.self.key.weight'],
            hf_state[f'{prefix}.attention.self.key.bias'],
            device,
        )
        layer.attention.self.value = _make_8bit_linear(
            layer.attention.self.value,
            hf_state[f'{prefix}.attention.self.value.weight'],
            hf_state[f'{prefix}.attention.self.value.bias'],
            device,
        )
        
        # Attention output
        layer.attention.output = _make_8bit_linear(
            layer.attention.output,
            hf_state[f'{prefix}.attention.output.dense.weight'],
            hf_state[f'{prefix}.attention.output.dense.bias'],
            device,
        )
        
        # FFN
        layer.intermediate.dense = _make_8bit_linear(
            layer.intermediate.dense,
            hf_state[f'{prefix}.intermediate.dense.weight'],
            hf_state[f'{prefix}.intermediate.dense.bias'],
            device,
        )
        layer.output.dense = _make_8bit_linear(
            layer.output.dense,
            hf_state[f'{prefix}.output.dense.weight'],
            hf_state[f'{prefix}.output.dense.bias'],
            device,
        )
    
    # LM head
    _load_lm_head_weights(model, hf_state, device)
    
    return model


def _make_4bit_linear(
    original: nn.Linear,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    device: str,
) -> Linear4bit:
    """Create a 4-bit linear layer from weights."""
    in_features = original.in_features
    out_features = original.out_features
    has_bias = bias is not None
    
    # Create 4-bit linear layer
    layer = Linear4bit(
        in_features,
        out_features,
        bias=has_bias,
        compute_dtype=torch.bfloat16,
        quant_type='nf4',  # NormalFloat4
        compress_statistics=True,
    )
    
    # Load weights
    layer.weight = bnb.nn.Params4bit(
        weight.to(device),
        requires_grad=False,
        quant_type='nf4',
    )
    
    if has_bias:
        layer.bias = nn.Parameter(bias.to(device).to(torch.bfloat16))
    
    return layer.to(device)


def _make_8bit_linear(
    original: nn.Linear,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    device: str,
) -> Linear8bitLt:
    """Create an 8-bit linear layer from weights."""
    in_features = original.in_features
    out_features = original.out_features
    has_bias = bias is not None
    
    # Create 8-bit linear layer
    layer = Linear8bitLt(
        in_features,
        out_features,
        bias=has_bias,
        has_fp16_weights=False,
        threshold=6.0,  # Outlier threshold
    )
    
    # Prepare state dict
    state = {'weight': weight.to(torch.float16)}
    if has_bias:
        state['bias'] = bias.to(torch.float16)
    
    layer.load_state_dict(state)
    
    return layer.to(device)


def _load_non_quantized_weights(
    model: nn.Module,
    hf_state: dict,
    device: str,
) -> None:
    """Load embedding and layer norm weights (not quantized)."""
    dtype = torch.bfloat16
    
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
        
        # Layer norms in encoder
        for i, layer in enumerate(model.encoder.layer):
            prefix = f'bert.encoder.layer.{i}'
            
            # Pre-LN attention norm
            if hasattr(layer.attention, 'attention_norm'):
                if f'{prefix}.pre_attention_ln.weight' in hf_state:
                    layer.attention.attention_norm.weight.copy_(
                        hf_state[f'{prefix}.pre_attention_ln.weight'].to(dtype)
                    )
                    layer.attention.attention_norm.bias.copy_(
                        hf_state[f'{prefix}.pre_attention_ln.bias'].to(dtype)
                    )
            
            # Post-LN
            if hasattr(layer.attention, 'LayerNorm'):
                layer.attention.LayerNorm.weight.copy_(
                    hf_state[f'{prefix}.attention.output.LayerNorm.weight'].to(dtype)
                )
                layer.attention.LayerNorm.bias.copy_(
                    hf_state[f'{prefix}.attention.output.LayerNorm.bias'].to(dtype)
                )
            
            # FFN norm
            if hasattr(layer, 'ffn_norm'):
                if f'{prefix}.post_attention_ln.weight' in hf_state:
                    layer.ffn_norm.weight.copy_(
                        hf_state[f'{prefix}.post_attention_ln.weight'].to(dtype)
                    )
                    layer.ffn_norm.bias.copy_(
                        hf_state[f'{prefix}.post_attention_ln.bias'].to(dtype)
                    )
            
            if hasattr(layer.output, 'LayerNorm'):
                layer.output.LayerNorm.weight.copy_(
                    hf_state[f'{prefix}.output.LayerNorm.weight'].to(dtype)
                )
                layer.output.LayerNorm.bias.copy_(
                    hf_state[f'{prefix}.output.LayerNorm.bias'].to(dtype)
                )
        
        # Final layer norm
        if hasattr(model.encoder, 'final_layer_norm'):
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
    
    # Move to device
    model.embeddings = model.embeddings.to(device)
    model.pooler = model.pooler.to(device)
    
    if hasattr(model.encoder, 'final_layer_norm'):
        model.encoder.final_layer_norm = model.encoder.final_layer_norm.to(device)
    
    # Move layer norms in encoder layers to device
    for layer in model.encoder.layer:
        if hasattr(layer.attention, 'attention_norm'):
            layer.attention.attention_norm = layer.attention.attention_norm.to(device)
        if hasattr(layer.attention, 'LayerNorm'):
            layer.attention.LayerNorm = layer.attention.LayerNorm.to(device)
        if hasattr(layer, 'ffn_norm'):
            layer.ffn_norm = layer.ffn_norm.to(device)
        if hasattr(layer.output, 'LayerNorm'):
            layer.output.LayerNorm = layer.output.LayerNorm.to(device)


def _load_lm_head_weights(
    model: nn.Module,
    hf_state: dict,
    device: str,
) -> None:
    """Load LM head weights (kept in higher precision)."""
    dtype = torch.bfloat16
    
    with torch.no_grad():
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
    
    model.lm_head = model.lm_head.to(device)


def estimate_memory_usage(
    model: nn.Module,
    quantization: Optional[str] = None,
) -> dict:
    """
    Estimate memory usage for different quantization modes.
    
    Args:
        model: The model to analyze.
        quantization: Quantization mode (None, '4bit', '8bit', 'fp8').
        
    Returns:
        Dictionary with memory estimates.
    """
    total_params = sum(p.numel() for p in model.parameters())
    
    # Bytes per parameter
    if quantization == '4bit':
        bytes_per_param = 0.5  # 4 bits = 0.5 bytes
    elif quantization == '8bit':
        bytes_per_param = 1.0  # 8 bits = 1 byte
    elif quantization == 'fp8':
        bytes_per_param = 1.0  # FP8 = 1 byte
    else:
        bytes_per_param = 2.0  # bfloat16 = 2 bytes
    
    weight_memory_gb = (total_params * bytes_per_param) / (1024 ** 3)
    
    # Estimate activation memory (rough estimate)
    # Depends on batch size and sequence length
    activation_overhead = 1.5 if quantization else 1.2
    
    return {
        'total_parameters': total_params,
        'quantization': quantization or 'none',
        'weight_memory_gb': weight_memory_gb,
        'estimated_total_gb': weight_memory_gb * activation_overhead,
    }


# =============================================================================
# FP8 Support (H100-specific, requires TransformerEngine)
# =============================================================================

# Check for TransformerEngine availability
try:
    import transformer_engine.pytorch as te
    from transformer_engine.common import recipe
    TRANSFORMER_ENGINE_AVAILABLE = True
except ImportError:
    te = None
    recipe = None
    TRANSFORMER_ENGINE_AVAILABLE = False


def check_fp8_support() -> bool:
    """
    Check if FP8 precision is supported on the current hardware.
    
    FP8 requires:
    1. NVIDIA H100 or newer GPU (compute capability >= 9.0)
    2. TransformerEngine library installed
    
    Returns:
        True if FP8 is supported, False otherwise.
    """
    if not TRANSFORMER_ENGINE_AVAILABLE:
        return False
    
    if not torch.cuda.is_available():
        return False
    
    # Check compute capability (H100 has compute capability 9.0)
    device = torch.cuda.current_device()
    capability = torch.cuda.get_device_capability(device)
    major, minor = capability
    
    # FP8 requires compute capability >= 8.9 (H100 is 9.0)
    return major > 8 or (major == 8 and minor >= 9)


def enable_fp8_inference(model: nn.Module) -> nn.Module:
    """
    Enable FP8 precision for inference on H100 GPUs.
    
    FP8 (8-bit floating point) provides 4x memory reduction compared to FP32
    while maintaining good accuracy for inference. This is only available on
    NVIDIA H100 and newer GPUs.
    
    Requires:
    - NVIDIA H100 or newer GPU
    - transformer_engine package: pip install transformer_engine
    
    Args:
        model: The model to convert to FP8.
        
    Returns:
        Model with FP8-enabled layers.
        
    Raises:
        ImportError: If TransformerEngine is not installed.
        RuntimeError: If the GPU doesn't support FP8.
    """
    if not TRANSFORMER_ENGINE_AVAILABLE:
        raise ImportError(
            "FP8 requires the transformer_engine package. "
            "Install with: pip install transformer_engine\n"
            "Note: TransformerEngine requires NVIDIA H100 or newer GPU."
        )
    
    if not check_fp8_support():
        device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "No GPU"
        raise RuntimeError(
            f"FP8 is not supported on your GPU ({device_name}). "
            f"FP8 requires NVIDIA H100 or newer (compute capability >= 9.0)."
        )
    
    # FP8 recipe for inference
    fp8_recipe = recipe.DelayedScaling(
        fp8_format=recipe.Format.HYBRID,  # E4M3 for forward, E5M2 for backward
        amax_history_len=1024,
        amax_compute_algo="max",
    )
    
    # Note: Full FP8 conversion requires replacing Linear layers with te.Linear
    # This is a complex process that requires model-specific handling.
    # For now, we provide the recipe and leave full implementation for future work.
    
    warnings.warn(
        "FP8 support is experimental. For full FP8 inference, "
        "the model's Linear layers should be replaced with TransformerEngine's "
        "te.Linear layers. This is not yet fully implemented."
    )
    
    # Store the recipe on the model for downstream use
    model._fp8_recipe = fp8_recipe
    model._fp8_enabled = True
    
    return model


def get_fp8_context():
    """
    Get the FP8 autocast context manager for inference.
    
    Use this context manager to enable FP8 computation during forward pass:
    
        with get_fp8_context():
            output = model(input_ids)
    
    Returns:
        Context manager for FP8 autocast.
        
    Raises:
        ImportError: If TransformerEngine is not installed.
    """
    if not TRANSFORMER_ENGINE_AVAILABLE:
        raise ImportError(
            "FP8 requires the transformer_engine package. "
            "Install with: pip install transformer_engine"
        )
    
    if not check_fp8_support():
        raise RuntimeError("FP8 is not supported on your GPU.")
    
    return te.fp8_autocast(enabled=True)


def fp8_available() -> bool:
    """
    Check if FP8 is available on the current system.
    
    Returns:
        True if FP8 can be used, False otherwise.
    """
    return TRANSFORMER_ENGINE_AVAILABLE and check_fp8_support()
