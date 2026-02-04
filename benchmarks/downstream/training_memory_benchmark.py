"""
Training memory benchmark for efficient GLM models.

This benchmark measures GPU memory usage during training with progressive
optimizations applied, similar to Figure 3A in the ESM-Efficient paper.
"""

import gc
import json
from pathlib import Path
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np

# Note: Install package with `pip install -e .` from repo root

from efficient_glm import (
    EfficientGENALM, EfficientNT, BaselineGENALM, BaselineNT,
    tokenize, tokenize_nt, is_nt_model,
)
from efficient_glm.registry import get_hf_model_name, get_model_config
from benchmarks.utils.data_loading import load_nt_benchmark_dataset_full


@dataclass
class MemoryBenchmarkResult:
    """
    Results from training memory benchmark.
    
    Measures GPU memory usage during training with progressive optimizations:
    - baseline: Original HuggingFace model
    - flashattn: Efficient implementation with FlashAttention
    - checkpointing: + Activation checkpointing
    - lora: + LoRA adapters (reduces trainable parameters)
    
    Attributes:
        model_alias: Short model name (e.g., 'genalm-110m', 'nt-500m')
        model_name: Full HuggingFace model name
        config_name: Optimization configuration ('baseline', 'flashattn', 'checkpointing', 'lora')
        mode: Benchmark mode - always 'training' for this benchmark
        precision: Model precision (e.g., 'bf16')
        peak_memory_gb: Peak GPU memory usage
        model_memory_gb: Memory used by model weights
        activation_memory_gb: Memory used by activations
        batch_size: Number of sequences per batch
        seq_length: Sequence length in tokens
        use_flash_attention: Whether FlashAttention is enabled
        use_checkpointing: Whether activation checkpointing is enabled
        use_lora: Whether LoRA adapters are used
        lora_rank: LoRA rank if LoRA is enabled
        use_deepspeed: Whether DeepSpeed ZeRO-offload is enabled
        total_params: Total number of model parameters
        trainable_params: Number of trainable parameters
        oom_error: Whether out-of-memory error occurred
    """
    model_alias: str
    model_name: str
    config_name: str
    peak_memory_gb: float
    model_memory_gb: float
    activation_memory_gb: float
    batch_size: int
    seq_length: int
    use_flash_attention: bool
    use_checkpointing: bool
    use_lora: bool
    mode: str = 'training'  # Always training for this benchmark
    precision: str = 'bf16'
    lora_rank: Optional[int] = None
    use_deepspeed: bool = False
    total_params: int = 0
    trainable_params: int = 0
    oom_error: bool = False


def clear_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def get_memory_stats():
    if torch.cuda.is_available():
        return torch.cuda.memory_allocated() / (1024**3), torch.cuda.max_memory_allocated() / (1024**3)
    return 0.0, 0.0


def get_hidden_size(model_alias: str) -> int:
    """Get hidden size from model alias using registry."""
    try:
        config = get_model_config(model_alias)
        return config.hidden_size
    except KeyError:
        # Fallback for HF model names
        name_lower = model_alias.lower()
        if "nucleotide-transformer-500m" in name_lower or "nt-500m" in name_lower:
            return 1280
        elif "nucleotide-transformer-2.5b" in name_lower or "nt-2.5b" in name_lower:
            return 2560
        elif "gena-lm-bert-large" in name_lower or "genalm-336m" in name_lower:
            return 1024
        return 768


class SimpleHead(nn.Module):
    def __init__(self, hidden_size, num_classes):
        super().__init__()
        self.classifier = nn.Linear(hidden_size, num_classes)
    def forward(self, x):
        return self.classifier(x)


def make_collate_fn(use_nt=False, model_name=None):
    def collate_fn(batch):
        seqs, labels = zip(*batch)
        if use_nt:
            tokens, mask = tokenize_nt(list(seqs), model_name=model_name)
        else:
            tokens, mask = tokenize(list(seqs))
        return tokens, mask, torch.tensor(labels, dtype=torch.long)
    return collate_fn


def run_training_step(model, head, dataloader, optimizer, criterion, device, num_steps=5):
    model.train()
    head.train()
    step = 0
    for tokens, mask, labels in dataloader:
        if step >= num_steps: break
        tokens, mask, labels = tokens.to(device), mask.to(device), labels.to(device)
        optimizer.zero_grad()
        if hasattr(model, "forward_representation"):
            out = model.forward_representation(tokens, attention_mask=mask)
        else:
            out = model(tokens, attention_mask=mask)
            if hasattr(out, "last_hidden_state"): out = out.last_hidden_state
        logits = head(out[:, 0])
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        step += 1
    if torch.cuda.is_available(): torch.cuda.synchronize()


def benchmark_config(model_alias, task, batch_size, config_name, use_flash, use_ckpt, use_lora, lora_rank, device, seed):
    print(f"\n  Config: {config_name}")
    torch.manual_seed(seed)
    clear_memory()
    model_name = get_hf_model_name(model_alias)
    hidden_size = get_hidden_size(model_alias)  # Use alias, not HF model name
    use_nt = is_nt_model(model_name)
    try:
        train_ds, _, _, config = load_nt_benchmark_dataset_full(task, seed=seed)
        num_classes = config.num_classes
        seq_length = config.max_seq_length
        collate_fn = make_collate_fn(use_nt=use_nt, model_name=model_name)
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
        
        if not use_flash:
            if use_nt: model = BaselineNT.from_pretrained(model_name, device=device, dtype=torch.bfloat16)
            else: model = BaselineGENALM.from_pretrained(model_name, device=device, dtype=torch.bfloat16)
        else:
            if use_nt: model = EfficientNT.from_pretrained(model_name, device=device, dtype=torch.bfloat16, checkpointing=use_ckpt)
            else: model = EfficientGENALM.from_pretrained(model_name, device=device, dtype=torch.bfloat16, checkpointing=use_ckpt)
            if use_lora: model.add_lora(rank=lora_rank, layers=("query", "key", "value"))
        
        model_mem, _ = get_memory_stats()
        head = SimpleHead(hidden_size, num_classes).to(device=device, dtype=torch.bfloat16)
        total_params = sum(p.numel() for p in model.parameters()) + sum(p.numel() for p in head.parameters())
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad) + sum(p.numel() for p in head.parameters()) if use_lora else total_params
        
        params = [p for p in model.parameters() if p.requires_grad] + list(head.parameters())
        optimizer = torch.optim.AdamW(params, lr=1e-4)
        criterion = nn.CrossEntropyLoss()
        
        clear_memory()
        if torch.cuda.is_available(): torch.cuda.reset_peak_memory_stats()
        run_training_step(model, head, train_loader, optimizer, criterion, device)
        _, peak_mem = get_memory_stats()
        
        print(f"    Peak: {peak_mem:.2f} GB")
        del model, head, optimizer
        clear_memory()
        
        return MemoryBenchmarkResult(
            model_alias=model_alias, model_name=model_name, config_name=config_name,
            peak_memory_gb=peak_mem, model_memory_gb=model_mem, activation_memory_gb=peak_mem-model_mem,
            batch_size=batch_size, seq_length=seq_length,
            use_flash_attention=use_flash, use_checkpointing=use_ckpt, use_lora=use_lora,
            lora_rank=lora_rank if use_lora else None,
            total_params=total_params, trainable_params=trainable,
        )
    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            print(f"    OOM")
            clear_memory()
            return MemoryBenchmarkResult(
                model_alias=model_alias, model_name=model_name, config_name=config_name,
                peak_memory_gb=0, model_memory_gb=0, activation_memory_gb=0,
                batch_size=batch_size, seq_length=0,
                use_flash_attention=use_flash, use_checkpointing=use_ckpt, use_lora=use_lora,
                oom_error=True,
            )
        raise


def benchmark_zero_offload(model_alias, task, batch_size, lora_rank, device, seed):
    """
    Benchmark training memory with DeepSpeed ZeRO Stage 2 and CPU offload.
    
    This configuration provides maximum memory savings by offloading optimizer
    states to CPU memory.
    """
    try:
        import deepspeed
    except ImportError:
        return None
    
    print(f"\n  Config: zero_offload (DeepSpeed ZeRO Stage 2 + CPU offload)")
    torch.manual_seed(seed)
    clear_memory()
    
    model_name = get_hf_model_name(model_alias)
    hidden_size = get_hidden_size(model_alias)
    use_nt = is_nt_model(model_name)
    
    try:
        # Load dataset
        train_ds, _, _, config = load_nt_benchmark_dataset_full(task, seed=seed)
        num_classes = config.num_classes
        seq_length = config.max_seq_length
        collate_fn = make_collate_fn(use_nt=use_nt, model_name=model_name)
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
        
        # Load efficient model with checkpointing (on CPU initially for DeepSpeed)
        if use_nt:
            model = EfficientNT.from_pretrained(model_name, device='cpu', dtype=torch.bfloat16, checkpointing=True, verbose=False)
        else:
            model = EfficientGENALM.from_pretrained(model_name, device='cpu', dtype=torch.bfloat16, checkpointing=True, verbose=False)
        
        # Add LoRA for memory efficiency
        model.add_lora(rank=lora_rank, layers=("query", "key", "value"))
        
        head = SimpleHead(hidden_size, num_classes).to(dtype=torch.bfloat16)
        
        # Setup DeepSpeed (optimizer defined in config for CPU offload compatibility)
        from efficient_glm.training import get_default_deepspeed_config
        ds_config = get_default_deepspeed_config(precision='bf16')
        ds_config['train_batch_size'] = batch_size
        ds_config['train_micro_batch_size_per_gpu'] = batch_size
        
        model_engine, optimizer, _, _ = deepspeed.initialize(
            model=model,
            config=ds_config,
        )
        
        model_mem, _ = get_memory_stats()
        head = head.to(model_engine.device)
        criterion = nn.CrossEntropyLoss()
        
        total_params = sum(p.numel() for p in model.parameters()) + sum(p.numel() for p in head.parameters())
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad) + sum(p.numel() for p in head.parameters())
        
        clear_memory()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        
        # Training step with DeepSpeed
        model_engine.train()
        head.train()
        step = 0
        for tokens, mask, labels in train_loader:
            if step >= 5:
                break
            tokens = tokens.to(model_engine.device)
            mask = mask.to(model_engine.device)
            labels = labels.to(model_engine.device)
            
            optimizer.zero_grad()
            out = model_engine.forward_representation(tokens, attention_mask=mask)
            logits = head(out[:, 0])
            loss = criterion(logits, labels)
            model_engine.backward(loss)
            model_engine.step()
            step += 1
        
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        _, peak_mem = get_memory_stats()
        
        print(f"    Peak: {peak_mem:.2f} GB")
        del model_engine, head, optimizer
        clear_memory()
        
        return MemoryBenchmarkResult(
            model_alias=model_alias, model_name=model_name, config_name='zero_offload',
            peak_memory_gb=peak_mem, model_memory_gb=model_mem, activation_memory_gb=peak_mem - model_mem,
            batch_size=batch_size, seq_length=seq_length,
            use_flash_attention=True, use_checkpointing=True, use_lora=True,
            lora_rank=lora_rank,
            use_deepspeed=True,
            total_params=total_params, trainable_params=trainable,
        )
    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            print(f"    OOM")
            clear_memory()
            return MemoryBenchmarkResult(
                model_alias=model_alias, model_name=model_name, config_name='zero_offload',
                peak_memory_gb=0, model_memory_gb=0, activation_memory_gb=0,
                batch_size=batch_size, seq_length=0,
                use_flash_attention=True, use_checkpointing=True, use_lora=True,
                use_deepspeed=True,
                oom_error=True,
            )
        raise


def run_training_memory_benchmark(model_alias, task="H3K27ac", batch_size=16, lora_rank=16, device="cuda", seed=42, output_dir=None, include_zero=True):
    """
    Run training memory benchmark with progressive optimizations.
    
    Configurations tested:
    1. baseline: Original HuggingFace model
    2. flashattn: Efficient implementation with FlashAttention
    3. checkpointing: + Activation checkpointing
    4. lora: + LoRA adapters (reduces trainable parameters)
    5. zero_offload: + DeepSpeed ZeRO Stage 2 with CPU offload (if include_zero=True)
    
    Args:
        model_alias: Model alias (e.g., 'genalm-110m', 'nt-500m')
        task: Task name for data loading (default: 'H3K27ac')
        batch_size: Batch size (default: 16)
        lora_rank: LoRA rank (default: 16)
        device: Device to use (default: 'cuda')
        seed: Random seed (default: 42)
        output_dir: Output directory for results
        include_zero: Include DeepSpeed ZeRO-offload config (default: True)
        
    Returns:
        List of MemoryBenchmarkResult
    """
    print(f"\n{'='*60}")
    print(f"TRAINING MEMORY BENCHMARK: {model_alias}")
    print(f"DeepSpeed ZeRO-offload: {'Enabled' if include_zero else 'Disabled'}")
    print(f"{'='*60}")
    
    # Standard configurations: (name, use_flash, use_ckpt, use_lora)
    configs = [("baseline", False, False, False), ("flashattn", True, False, False),
               ("checkpointing", True, True, False), ("lora", True, True, True)]
    results = [benchmark_config(model_alias, task, batch_size, n, f, c, l, lora_rank, device, seed) for n, f, c, l in configs]
    
    # Add ZeRO-offload configuration if requested
    if include_zero:
        try:
            import deepspeed
            print("\n5. Measuring with DeepSpeed ZeRO-offload...")
            zero_result = benchmark_zero_offload(model_alias, task, batch_size, lora_rank, device, seed)
            if zero_result:
                results.append(zero_result)
        except ImportError:
            print("  DeepSpeed not installed, skipping ZeRO-offload benchmark")
    
    print(f"\nSUMMARY:")
    base_mem = results[0].peak_memory_gb if not results[0].oom_error else float("inf")
    for r in results:
        if r.oom_error: print(f"  {r.config_name}: OOM")
        else: print(f"  {r.config_name}: {r.peak_memory_gb:.2f} GB ({base_mem/r.peak_memory_gb:.2f}x reduction)")
    
    if output_dir:
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        with open(Path(output_dir) / f"training_memory_{model_alias}.json", "w") as f:
            json.dump([asdict(r) for r in results], f, indent=2)
    return results


def run_full_memory_benchmark(models=None, task="H3K27ac", batch_sizes=None, lora_rank=16, device="cuda", seed=42, output_dir="results/training_memory"):
    if models is None: models = ["genalm-110m"]
    if batch_sizes is None: batch_sizes = [16]
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    all_results = {"models": models, "task": task, "results": {}}
    for model in models:
        all_results["results"][model] = {}
        for bs in batch_sizes:
            try:
                results = run_training_memory_benchmark(model, task, bs, lora_rank, device, seed, output_dir)
                all_results["results"][model][str(bs)] = [asdict(r) for r in results]
            except Exception as e: print(f"Error: {e}")
    with open(Path(output_dir) / "training_memory_all.json", "w") as f:
        json.dump(all_results, f, indent=2)
    return all_results


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["genalm-110m"])
    parser.add_argument("--task", default="H3K27ac")
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=[16])
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--output-dir", default="results/training_memory")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_full_memory_benchmark(args.models, args.task, args.batch_sizes, args.lora_rank, args.device, args.seed, args.output_dir)
