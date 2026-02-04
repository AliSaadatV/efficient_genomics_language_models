"""
Model utility functions shared across model implementations.

This module provides weight loading utilities that can be used by both
model implementations and quantization modules without circular imports.
"""

import os
import torch


def load_hf_weights(model_name_or_path: str) -> dict:
    """
    Load weights from HuggingFace model repository.
    
    Supports multiple formats in order of preference:
    1. model.safetensors (single file)
    2. Sharded safetensors (model.safetensors.index.json)
    3. pytorch_model.bin (single file)
    4. Sharded pytorch (pytorch_model.bin.index.json)
    
    Args:
        model_name_or_path: HuggingFace model name or local path.
        
    Returns:
        State dict with model weights.
    """
    from huggingface_hub import hf_hub_download, snapshot_download
    import json
    
    state_dict = None
    
    # Try method 1: Single model.safetensors file
    try:
        safetensors_path = hf_hub_download(
            repo_id=model_name_or_path,
            filename="model.safetensors",
        )
        from safetensors.torch import load_file
        state_dict = load_file(safetensors_path)
        return state_dict
    except Exception:
        pass
    
    # Method 2-4: Download snapshot and check for various formats
    try:
        cache_dir = snapshot_download(
            repo_id=model_name_or_path,
            ignore_patterns=["*.h5", "*.onnx", "*.msgpack", "flax_*", "tf_*"],
        )
    except Exception as e:
        raise RuntimeError(f"Failed to download model {model_name_or_path}: {e}")
    
    # Try method 2: Single model.safetensors in cache
    single_safetensors = os.path.join(cache_dir, "model.safetensors")
    if os.path.exists(single_safetensors):
        from safetensors.torch import load_file
        return load_file(single_safetensors)
    
    # Try method 3: Sharded safetensors
    safetensors_index = os.path.join(cache_dir, "model.safetensors.index.json")
    if os.path.exists(safetensors_index):
        from safetensors.torch import load_file
        with open(safetensors_index, 'r') as f:
            index = json.load(f)
        
        # Get unique shard files
        shard_files = set(index.get("weight_map", {}).values())
        state_dict = {}
        for shard_file in shard_files:
            shard_path = os.path.join(cache_dir, shard_file)
            if os.path.exists(shard_path):
                shard_dict = load_file(shard_path)
                state_dict.update(shard_dict)
        
        if state_dict:
            return state_dict
    
    # Try method 4: Single pytorch_model.bin
    pytorch_bin = os.path.join(cache_dir, "pytorch_model.bin")
    if os.path.exists(pytorch_bin):
        # Use weights_only=True for security (PyTorch 2.0+)
        try:
            state_dict = torch.load(pytorch_bin, map_location='cpu', weights_only=True)
        except TypeError:
            # Older PyTorch versions don't support weights_only
            state_dict = torch.load(pytorch_bin, map_location='cpu')
        return state_dict
    
    # Try method 5: Sharded pytorch_model.bin
    pytorch_index = os.path.join(cache_dir, "pytorch_model.bin.index.json")
    if os.path.exists(pytorch_index):
        with open(pytorch_index, 'r') as f:
            index = json.load(f)
        
        shard_files = set(index.get("weight_map", {}).values())
        state_dict = {}
        for shard_file in shard_files:
            shard_path = os.path.join(cache_dir, shard_file)
            if os.path.exists(shard_path):
                try:
                    shard_dict = torch.load(shard_path, map_location='cpu', weights_only=True)
                except TypeError:
                    shard_dict = torch.load(shard_path, map_location='cpu')
                state_dict.update(shard_dict)
        
        if state_dict:
            return state_dict
    
    # List what files are available for debugging
    available_files = os.listdir(cache_dir)
    raise FileNotFoundError(
        f"No compatible weight files found for {model_name_or_path}. "
        f"Looked for: model.safetensors, model.safetensors.index.json, "
        f"pytorch_model.bin, pytorch_model.bin.index.json. "
        f"Available files: {available_files}"
    )
