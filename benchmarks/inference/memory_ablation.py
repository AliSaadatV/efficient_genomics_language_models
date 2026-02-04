"""
Memory ablation study for efficient GLM models.

This benchmark compares peak GPU memory across different optimization configurations,
similar to Figure 3A in the Efficient ESM paper.

Configurations:
1. HuggingFace Original: Vanilla transformers model (baseline)
2. +FlashAttention: EfficientNT/EfficientGENALM with FlashAttention
3. +Checkpointing: FlashAttention + activation checkpointing
4. +DeepSpeed: FlashAttention + checkpointing + ZeRO Stage 2

Usage:
    python -m benchmarks.inference.memory_ablation
    python -m benchmarks.inference.memory_ablation --model nt-500m --batch-size 8
"""

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, asdict

import torch
import torch.nn as nn

# Note: Install package with `pip install -e .` from repo root

from efficient_glm import (
    EfficientGENALM,
    EfficientNT,
    VanillaNT,
    tokenize,
    tokenize_nt,
    is_nt_model,
    BaselineNT,
    BaselineGENALM,
)
from efficient_glm.registry import (
    MODEL_REGISTRY,
    get_model_config,
    get_hf_model_name,
)
from ..utils.common import (
    clear_memory,
    get_memory_gb,
    get_peak_memory_gb,
    generate_random_sequences,
)


def get_available_cpu_memory_gb() -> float:
    """
    Get available system RAM in GB.
    
    Returns:
        Available CPU memory in gigabytes.
    """
    try:
        import psutil
        mem = psutil.virtual_memory()
        return mem.available / (1024 ** 3)
    except ImportError:
        # If psutil not available, return a large value to skip the check
        return float('inf')


def get_process_cpu_memory_gb() -> float:
    """
    Get current process CPU memory usage in GB.
    
    Uses psutil to track RSS (Resident Set Size) memory.
    This is the actual physical memory used by the process.
    
    Returns:
        Current CPU memory usage in gigabytes.
    """
    try:
        import psutil
        process = psutil.Process()
        return process.memory_info().rss / (1024 ** 3)
    except ImportError:
        return 0.0


def estimate_zero_offload_cpu_memory_gb(num_params: int) -> float:
    """
    Estimate CPU memory needed for ZeRO-Offload optimizer states.
    
    ZeRO-Offload offloads Adam optimizer states (m and v) to CPU memory.
    Each state is stored in fp32 (4 bytes per parameter).
    
    Args:
        num_params: Number of model parameters.
        
    Returns:
        Estimated CPU memory in GB for optimizer states.
    """
    # Adam optimizer states: m (momentum) + v (variance) = 2 states
    # Each state is fp32 (4 bytes)
    # Additional overhead for gradients and buffers (~1.5x safety factor)
    bytes_per_param = 2 * 4  # 2 states × 4 bytes (fp32)
    overhead_factor = 1.5
    return (num_params * bytes_per_param * overhead_factor) / (1024 ** 3)


@dataclass
class MemoryAblationResult:
    """
    Results from memory ablation study.
    
    This benchmark measures peak GPU memory across different optimization
    configurations (FlashAttention, checkpointing, ZeRO-offload).
    
    Attributes:
        model_alias: Short model name (e.g., 'genalm-110m', 'nt-500m')
        model_name: Full HuggingFace model name
        config_name: Optimization configuration being tested
        batch_size: Number of sequences per batch
        seq_length: Sequence length in tokens
        num_sequences: Number of sequences used for the measurement
        mode: Benchmark mode - 'training' (with backward pass)
        precision: Model precision (e.g., 'bf16', '4bit', '8bit')
        peak_memory_gb: Peak GPU memory usage during forward+backward+optimizer step
        model_memory_gb: Memory used by model weights + optimizer states (for training mode)
                        For ZeRO-offload, optimizer states are on CPU so not included.
        activation_memory_gb: Memory used by activations and gradients during training step.
                             Computed as: peak_memory - model_memory
        memory_reduction: Reduction factor vs baseline (e.g., 2.0 = 50% reduction)
        time_per_batch_ms: Time per batch in milliseconds
        use_deepspeed: Whether DeepSpeed ZeRO-offload was used
    """
    model_alias: str
    model_name: str
    config_name: str  # 'baseline', 'flash_attn', 'checkpointing', 'zero_offload'
    batch_size: int
    seq_length: int
    num_sequences: int
    mode: str  # 'inference' or 'training'
    # Memory metrics
    peak_memory_gb: float
    model_memory_gb: float
    activation_memory_gb: float
    # Relative metrics
    memory_reduction: float  # vs baseline
    # Timing
    time_per_batch_ms: float
    # Additional context
    precision: str = 'bf16'
    use_deepspeed: bool = False
    # CPU memory tracking (for ZeRO-offload optimizer states)
    cpu_memory_gb: float = 0.0  # CPU memory used by process (for ZeRO-offload)


def measure_baseline_memory(
    model_alias: str,
    batch_size: int,
    seq_length: int,
    mode: str = 'inference',
    device: str = 'cuda',
) -> MemoryAblationResult:
    """
    Measure memory for baseline HuggingFace model.
    
    For training mode, includes optimizer states (AdamW) for fair comparison
    with ZeRO-Offload benchmarks.
    
    Args:
        model_alias: Model alias.
        batch_size: Batch size.
        seq_length: Sequence length.
        mode: 'inference' or 'training'.
        device: Device to use.
        
    Returns:
        MemoryAblationResult.
    """
    clear_memory()
    
    model_name = get_hf_model_name(model_alias)
    
    # Load baseline model
    if is_nt_model(model_name):
        model = BaselineNT.from_pretrained(
            model_name,
            device=device,
            dtype=torch.bfloat16,
        )
        tokenize_fn = lambda seqs: tokenize_nt(seqs, model_name=model_name)
    else:
        model = BaselineGENALM.from_pretrained(
            model_name,
            device=device,
            dtype=torch.bfloat16,
        )
        tokenize_fn = tokenize
    
    model.eval()
    
    # Generate sequences
    sequences = generate_random_sequences(batch_size, seq_length)
    input_ids, attention_mask = tokenize_fn(sequences)
    input_ids = input_ids.to(device)
    attention_mask = attention_mask.to(device)
    
    if mode == 'inference':
        # For inference: model_memory = model weights only
        clear_memory()
        model_memory = get_memory_gb()
        
        with torch.no_grad():
            start = time.time()
            output = model.forward_representation(input_ids, attention_mask=attention_mask)
            torch.cuda.synchronize()
            elapsed = time.time() - start
    else:
        # Training mode: include optimizer states in model_memory for fair comparison
        # This ensures activation_memory only contains activations and gradients
        model.train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        
        # First step to allocate optimizer state buffers (Adam momentum/variance)
        # Then measure model_memory which now includes optimizer states
        output = model.forward_representation(input_ids, attention_mask=attention_mask)
        loss = output.mean()
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        torch.cuda.synchronize()
        
        # Clear activations but keep model + optimizer states
        del output, loss
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        # Now measure model_memory (includes model weights + optimizer states)
        clear_memory()
        model_memory = get_memory_gb()
        
        # Run actual benchmark step
        start = time.time()
        output = model.forward_representation(input_ids, attention_mask=attention_mask)
        loss = output.mean()
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        torch.cuda.synchronize()
        elapsed = time.time() - start
    
    peak_memory = get_peak_memory_gb()
    activation_memory = peak_memory - model_memory
    
    del model
    if mode == 'training':
        del optimizer, output, loss
    else:
        del output
    clear_memory()
    
    return MemoryAblationResult(
        model_alias=model_alias,
        model_name=model_name,
        config_name='baseline',
        batch_size=batch_size,
        seq_length=seq_length,
        num_sequences=batch_size,
        mode=mode,
        peak_memory_gb=peak_memory,
        model_memory_gb=model_memory,
        activation_memory_gb=activation_memory,
        memory_reduction=1.0,  # Baseline
        time_per_batch_ms=elapsed * 1000,
    )


def measure_flash_attn_memory(
    model_alias: str,
    batch_size: int,
    seq_length: int,
    mode: str = 'inference',
    device: str = 'cuda',
) -> MemoryAblationResult:
    """
    Measure memory for EfficientNT/GENALM with FlashAttention only.
    
    For training mode, includes optimizer states (AdamW) for fair comparison
    with ZeRO-Offload benchmarks.
    """
    clear_memory()
    
    model_name = get_hf_model_name(model_alias)
    
    # Load efficient model without checkpointing
    if is_nt_model(model_name):
        model = EfficientNT.from_pretrained(
            model_name,
            checkpointing=False,
            device=device,
            dtype=torch.bfloat16,
        )
        tokenize_fn = lambda seqs: tokenize_nt(seqs, model_name=model_name)
    else:
        model = EfficientGENALM.from_pretrained(
            model_name,
            checkpointing=False,
            device=device,
            dtype=torch.bfloat16,
        )
        tokenize_fn = tokenize
    
    model.eval()
    
    # Generate sequences
    sequences = generate_random_sequences(batch_size, seq_length)
    input_ids, attention_mask = tokenize_fn(sequences)
    input_ids = input_ids.to(device)
    attention_mask = attention_mask.to(device)
    
    if mode == 'inference':
        # For inference: model_memory = model weights only
        clear_memory()
        model_memory = get_memory_gb()
        
        with torch.no_grad():
            start = time.time()
            output = model.forward_representation(input_ids, attention_mask=attention_mask)
            torch.cuda.synchronize()
            elapsed = time.time() - start
    else:
        # Training mode: include optimizer states in model_memory for fair comparison
        # This ensures activation_memory only contains activations and gradients
        model.train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        
        # First step to allocate optimizer state buffers (Adam momentum/variance)
        output = model.forward_representation(input_ids, attention_mask=attention_mask)
        loss = output.mean()
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        torch.cuda.synchronize()
        
        # Clear activations but keep model + optimizer states
        del output, loss
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        # Now measure model_memory (includes model weights + optimizer states)
        clear_memory()
        model_memory = get_memory_gb()
        
        # Run actual benchmark step
        start = time.time()
        output = model.forward_representation(input_ids, attention_mask=attention_mask)
        loss = output.mean()
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        torch.cuda.synchronize()
        elapsed = time.time() - start
    
    peak_memory = get_peak_memory_gb()
    activation_memory = peak_memory - model_memory
    
    del model
    if mode == 'training':
        del optimizer, output, loss
    else:
        del output
    clear_memory()
    
    return MemoryAblationResult(
        model_alias=model_alias,
        model_name=model_name,
        config_name='flash_attn',
        batch_size=batch_size,
        seq_length=seq_length,
        num_sequences=batch_size,
        mode=mode,
        peak_memory_gb=peak_memory,
        model_memory_gb=model_memory,
        activation_memory_gb=activation_memory,
        memory_reduction=0.0,  # Will be computed later
        time_per_batch_ms=elapsed * 1000,
    )


def measure_checkpointing_memory(
    model_alias: str,
    batch_size: int,
    seq_length: int,
    mode: str = 'training',  # Checkpointing mainly helps training
    device: str = 'cuda',
) -> MemoryAblationResult:
    """
    Measure memory for EfficientNT/GENALM with FlashAttention + checkpointing.
    
    For training mode, includes optimizer states (AdamW) for fair comparison
    with ZeRO-Offload benchmarks.
    """
    clear_memory()
    
    model_name = get_hf_model_name(model_alias)
    
    # Load efficient model with checkpointing
    if is_nt_model(model_name):
        model = EfficientNT.from_pretrained(
            model_name,
            checkpointing=True,
            device=device,
            dtype=torch.bfloat16,
        )
        tokenize_fn = lambda seqs: tokenize_nt(seqs, model_name=model_name)
    else:
        model = EfficientGENALM.from_pretrained(
            model_name,
            checkpointing=True,
            device=device,
            dtype=torch.bfloat16,
        )
        tokenize_fn = tokenize
    
    # Generate sequences
    sequences = generate_random_sequences(batch_size, seq_length)
    input_ids, attention_mask = tokenize_fn(sequences)
    input_ids = input_ids.to(device)
    attention_mask = attention_mask.to(device)
    
    if mode == 'inference':
        # For inference: model_memory = model weights only
        model.eval()
        clear_memory()
        model_memory = get_memory_gb()
        
        with torch.no_grad():
            start = time.time()
            output = model.forward_representation(input_ids, attention_mask=attention_mask)
            torch.cuda.synchronize()
            elapsed = time.time() - start
    else:
        # Training mode: include optimizer states in model_memory for fair comparison
        # This ensures activation_memory only contains activations and gradients
        model.train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        
        # First step to allocate optimizer state buffers (Adam momentum/variance)
        output = model.forward_representation(input_ids, attention_mask=attention_mask)
        loss = output.mean()
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        torch.cuda.synchronize()
        
        # Clear activations but keep model + optimizer states
        del output, loss
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        # Now measure model_memory (includes model weights + optimizer states)
        clear_memory()
        model_memory = get_memory_gb()
        
        # Run actual benchmark step
        start = time.time()
        output = model.forward_representation(input_ids, attention_mask=attention_mask)
        loss = output.mean()
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        torch.cuda.synchronize()
        elapsed = time.time() - start
    
    peak_memory = get_peak_memory_gb()
    activation_memory = peak_memory - model_memory
    
    del model
    if mode == 'training':
        del optimizer, output, loss
    else:
        del output
    clear_memory()
    
    return MemoryAblationResult(
        model_alias=model_alias,
        model_name=model_name,
        config_name='checkpointing',
        batch_size=batch_size,
        seq_length=seq_length,
        num_sequences=batch_size,
        mode=mode,
        peak_memory_gb=peak_memory,
        model_memory_gb=model_memory,
        activation_memory_gb=activation_memory,
        memory_reduction=0.0,  # Will be computed later
        time_per_batch_ms=elapsed * 1000,
    )


def measure_zero_offload_memory(
    model_alias: str,
    batch_size: int,
    seq_length: int,
    mode: str = 'training',
    device: str = 'cuda',
    deepspeed_config: str = 'configs/deepspeed_zero2.json',
) -> Optional[MemoryAblationResult]:
    """
    Measure memory with FlashAttention + checkpointing + DeepSpeed ZeRO Stage 2.
    
    Note: This requires DeepSpeed to be installed and sufficient CPU memory
    for optimizer state offloading.
    """
    try:
        import deepspeed
    except ImportError:
        print("Warning: DeepSpeed not installed, skipping ZeRO-offload benchmark")
        print("  Install with: pip install deepspeed")
        return None
    
    # Set environment variables for single-GPU DeepSpeed (no MPI needed)
    import os
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '29500'
    os.environ['RANK'] = '0'
    os.environ['LOCAL_RANK'] = '0'
    os.environ['WORLD_SIZE'] = '1'
    
    clear_memory()
    
    model_name = get_hf_model_name(model_alias)
    
    # Load config
    config_path = Path(__file__).parent.parent.parent / deepspeed_config
    if not config_path.exists():
        print(f"Warning: DeepSpeed config not found at {config_path}")
        return None
    
    with open(config_path) as f:
        ds_config = json.load(f)
    
    # Set batch sizes and ensure gradient_accumulation_steps is an integer
    ds_config['train_batch_size'] = batch_size
    ds_config['train_micro_batch_size_per_gpu'] = batch_size
    ds_config['gradient_accumulation_steps'] = 1  # Must be int, not "auto"
    
    # Load efficient model with checkpointing
    if is_nt_model(model_name):
        model = EfficientNT.from_pretrained(
            model_name,
            checkpointing=True,
            device='cpu',  # DeepSpeed will handle device placement
            dtype=torch.bfloat16,
        )
        tokenize_fn = lambda seqs: tokenize_nt(seqs, model_name=model_name)
    else:
        model = EfficientGENALM.from_pretrained(
            model_name,
            checkpointing=True,
            device='cpu',
            dtype=torch.bfloat16,
        )
        tokenize_fn = tokenize
    
    # Log CPU memory requirements for ZeRO-Offload optimizer states
    num_params = sum(p.numel() for p in model.parameters())
    estimated_cpu_memory = estimate_zero_offload_cpu_memory_gb(num_params)
    available_cpu_memory = get_available_cpu_memory_gb()
    
    print(f"   Model parameters: {num_params:,}")
    print(f"   Estimated CPU memory for optimizer states: {estimated_cpu_memory:.1f} GB")
    print(f"   Available CPU memory: {available_cpu_memory:.1f} GB")
    
    if estimated_cpu_memory > available_cpu_memory:
        print(f"   Warning: May need more CPU memory. Consider requesting more in SLURM job.")
    
    # Track CPU memory before DeepSpeed initialization
    cpu_memory_before = get_process_cpu_memory_gb()
    
    try:
        # Initialize DeepSpeed (optimizer defined in config for CPU offload compatibility)
        model_engine, optimizer, _, _ = deepspeed.initialize(
            model=model,
            config=ds_config,
        )
        
        model_memory = get_memory_gb()
        
        # Generate sequences
        sequences = generate_random_sequences(batch_size, seq_length)
        input_ids, attention_mask = tokenize_fn(sequences)
        input_ids = input_ids.to(model_engine.device)
        attention_mask = attention_mask.to(model_engine.device)
        
        # Training mode only for ZeRO
        # First step to allocate optimizer states on CPU
        model_engine.train()
        output = model_engine.forward_representation(input_ids, attention_mask=attention_mask)
        loss = output.mean()
        model_engine.backward(loss)
        model_engine.step()
        torch.cuda.synchronize()
        
        # Measure CPU memory after optimizer states are allocated
        cpu_memory_after = get_process_cpu_memory_gb()
        cpu_memory_used = cpu_memory_after - cpu_memory_before
        
        # Clear activations and prepare for benchmark step
        del output, loss
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        clear_memory()
        model_memory = get_memory_gb()
        
        # Run actual benchmark step
        start = time.time()
        output = model_engine.forward_representation(input_ids, attention_mask=attention_mask)
        loss = output.mean()
        model_engine.backward(loss)
        model_engine.step()
        torch.cuda.synchronize()
        elapsed = time.time() - start
        
        peak_memory = get_peak_memory_gb()
        activation_memory = peak_memory - model_memory
        
        print(f"   Actual CPU memory used (optimizer states): {cpu_memory_used:.2f} GB")
        
        del model_engine, output, loss
        clear_memory()
        
        return MemoryAblationResult(
            model_alias=model_alias,
            model_name=model_name,
            config_name='zero_offload',
            batch_size=batch_size,
            seq_length=seq_length,
            num_sequences=batch_size,
            mode=mode,
            peak_memory_gb=peak_memory,
            model_memory_gb=model_memory,
            activation_memory_gb=activation_memory,
            memory_reduction=0.0,  # Will be computed later
            time_per_batch_ms=elapsed * 1000,
            use_deepspeed=True,
            cpu_memory_gb=cpu_memory_used,
        )
    except Exception as e:
        print(f"Error: {e}")
        del model
        clear_memory()
        return None


def run_memory_ablation(
    model_alias: str,
    batch_size: int = 16,
    seq_length: int = 1000,
    mode: str = 'training',
    device: str = 'cuda',
    include_zero: bool = True,
) -> List[MemoryAblationResult]:
    """
    Run full memory ablation study for a model.
    
    Args:
        model_alias: Model alias.
        batch_size: Batch size.
        seq_length: Sequence length.
        mode: 'inference' or 'training'.
        device: Device to use.
        include_zero: Include DeepSpeed ZeRO-offload.
        
    Returns:
        List of MemoryAblationResult.
    """
    results = []
    
    print(f"\n{'='*60}")
    print(f"Memory Ablation: {model_alias}")
    print(f"Batch Size: {batch_size}, Seq Length: {seq_length}, Mode: {mode}")
    print(f"Num Sequences: {batch_size}")
    print(f"{'='*60}")
    
    # 1. Baseline
    print("\n1. Measuring baseline (HuggingFace)...")
    baseline_result = measure_baseline_memory(
        model_alias, batch_size, seq_length, mode, device
    )
    results.append(baseline_result)
    baseline_memory = baseline_result.peak_memory_gb
    print(f"   Peak Memory: {baseline_memory:.2f} GB")
    
    # 2. FlashAttention
    print("\n2. Measuring FlashAttention...")
    flash_result = measure_flash_attn_memory(
        model_alias, batch_size, seq_length, mode, device
    )
    flash_result.memory_reduction = baseline_memory / flash_result.peak_memory_gb if flash_result.peak_memory_gb > 0 else 0
    results.append(flash_result)
    print(f"   Peak Memory: {flash_result.peak_memory_gb:.2f} GB ({flash_result.memory_reduction:.2f}x reduction)")
    
    # 3. Checkpointing (mainly for training)
    print("\n3. Measuring FlashAttention + Checkpointing...")
    checkpoint_result = measure_checkpointing_memory(
        model_alias, batch_size, seq_length, mode, device
    )
    checkpoint_result.memory_reduction = baseline_memory / checkpoint_result.peak_memory_gb if checkpoint_result.peak_memory_gb > 0 else 0
    results.append(checkpoint_result)
    print(f"   Peak Memory: {checkpoint_result.peak_memory_gb:.2f} GB ({checkpoint_result.memory_reduction:.2f}x reduction)")
    
    # 4. DeepSpeed ZeRO-Offload
    if include_zero and mode == 'training':
        print("\n4. Measuring FlashAttention + Checkpointing + DeepSpeed ZeRO-Offload...")
        zero_result = measure_zero_offload_memory(
            model_alias, batch_size, seq_length, mode, device
        )
        if zero_result is not None:
            zero_result.memory_reduction = baseline_memory / zero_result.peak_memory_gb if zero_result.peak_memory_gb > 0 else 0
            results.append(zero_result)
            print(f"   Peak GPU Memory: {zero_result.peak_memory_gb:.2f} GB ({zero_result.memory_reduction:.2f}x reduction)")
            print(f"   CPU Memory (optimizer states): {zero_result.cpu_memory_gb:.2f} GB")
    
    return results


def run_full_ablation(
    models: List[str] = None,
    batch_sizes: List[int] = None,
    seq_lengths: List[int] = None,
    output_dir: str = 'results/memory_ablation',
    device: str = 'cuda',
    include_zero: bool = True,  # DeepSpeed ZeRO-offload enabled by default
) -> List[MemoryAblationResult]:
    """
    Run full ablation study across multiple configurations.
    """
    if models is None:
        models = ['nt-500m', 'genalm-110m']
    if batch_sizes is None:
        batch_sizes = [16]
    if seq_lengths is None:
        seq_lengths = [1000]
    
    all_results = []
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    for model in models:
        for batch_size in batch_sizes:
            for seq_length in seq_lengths:
                try:
                    results = run_memory_ablation(
                        model_alias=model,
                        batch_size=batch_size,
                        seq_length=seq_length,
                        mode='training',
                        device=device,
                        include_zero=include_zero,
                    )
                    all_results.extend(results)
                    
                    # Save intermediate results
                    save_results(all_results, output_path)
                    
                except Exception as e:
                    print(f"Error: {e}")
                    continue
    
    return all_results


def save_results(results: List[MemoryAblationResult], output_dir: Path):
    """Save results to JSON and CSV."""
    import pandas as pd
    
    result_dicts = [asdict(r) for r in results]
    
    with open(output_dir / 'memory_ablation.json', 'w') as f:
        json.dump(result_dicts, f, indent=2)
    
    df = pd.DataFrame(result_dicts)
    df.to_csv(output_dir / 'memory_ablation_results.csv', index=False)
    
    # Create summary table
    if len(results) > 0:
        summary = df.pivot_table(
            index=['model_alias', 'batch_size', 'seq_length'],
            columns='config_name',
            values=['peak_memory_gb', 'memory_reduction'],
            aggfunc='first'
        )
        summary.to_csv(output_dir / 'memory_ablation_summary.csv')


def main():
    parser = argparse.ArgumentParser(description="Memory ablation study")
    parser.add_argument('--model', type=str, nargs='+', default=['nt-500m'])
    parser.add_argument('--batch-size', type=int, nargs='+', default=[8])
    parser.add_argument('--seq-length', type=int, nargs='+', default=[1000])
    parser.add_argument('--output-dir', type=str, default='results/memory_ablation')
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--include-zero', action='store_true', help='Include ZeRO-offload')
    
    args = parser.parse_args()
    
    results = run_full_ablation(
        models=args.model,
        batch_sizes=args.batch_size,
        seq_lengths=args.seq_length,
        output_dir=args.output_dir,
        device=args.device,
        include_zero=args.include_zero,
    )
    
    print(f"\n{'='*60}")
    print("Memory Ablation Complete!")
    print(f"{'='*60}")
    print(f"Results saved to: {args.output_dir}")


if __name__ == '__main__':
    main()
