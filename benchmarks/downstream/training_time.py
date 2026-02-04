"""
Training time benchmark for efficient GLM models.

This benchmark measures training time per epoch, comparing the original HuggingFace
model against the efficient implementation, similar to Figure 2 in the Efficient ESM paper.

Dataset: H3K27ac (30k sequences, 1000bp)
Comparison: Original HuggingFace model vs Efficient implementation

Usage:
    python -m benchmarks.downstream.training_time
    python -m benchmarks.downstream.training_time --model nt-500m --batch-size 16
"""

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm

# Note: Install package with `pip install -e .` from repo root

from efficient_glm import (
    EfficientGENALM,
    EfficientNT,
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
from benchmarks.utils.common import clear_memory, get_peak_memory_gb
from benchmarks.utils.data_loading import (
    load_nt_benchmark_dataset_full,
    DNADataset,
)


@dataclass
class TrainingTimeResult:
    """Results from training time benchmark."""
    model_alias: str
    model_name: str
    implementation: str  # 'baseline' or 'efficient'
    task: str
    # Dataset info
    num_train_samples: int
    seq_length: int
    batch_size: int
    # Timing
    epoch_time_s: float
    samples_per_second: float
    batches_per_second: float
    # Memory
    peak_memory_gb: float
    # Config
    use_lora: bool
    lora_rank: Optional[int]
    use_checkpointing: bool


def get_hidden_size(model_alias: str) -> int:
    """Get hidden size from model alias using registry."""
    try:
        config = get_model_config(model_alias)
        return config.hidden_size
    except KeyError:
        # Fallback for HF model names
        name_lower = model_alias.lower()
        if 'nucleotide-transformer-500m' in name_lower or 'nt-500m' in name_lower:
            return 1280
        elif 'nucleotide-transformer-2.5b' in name_lower or 'nt-2.5b' in name_lower:
            return 2560
        elif 'gena-lm-bert-large' in name_lower or 'genalm-336m' in name_lower:
            return 1024
        return 768


class SimpleClassificationHead(nn.Module):
    """Simple classification head for training."""
    
    def __init__(self, hidden_size: int, num_classes: int):
        super().__init__()
        self.classifier = nn.Linear(hidden_size, num_classes)
    
    def forward(self, pooled_output: torch.Tensor) -> torch.Tensor:
        return self.classifier(pooled_output)


def train_baseline_epoch(
    model,
    classifier: SimpleClassificationHead,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    tokenize_fn,
    device: str,
) -> Tuple[float, int]:
    """
    Train baseline model for one epoch.
    
    Returns:
        Tuple of (total_time_s, num_samples).
    """
    model.train()
    classifier.train()
    
    criterion = nn.CrossEntropyLoss()
    
    total_time = 0.0
    num_samples = 0
    
    for batch_seqs, batch_labels in tqdm(dataloader, desc="Training"):
        input_ids, attention_mask = tokenize_fn(batch_seqs)
        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)
        labels = torch.tensor(batch_labels, dtype=torch.long, device=device)
        
        optimizer.zero_grad()
        
        start = time.time()
        
        # Forward pass
        output = model.forward_representation(input_ids, attention_mask=attention_mask)
        pooled = output[:, 0]  # CLS token
        logits = classifier(pooled)
        
        # Loss and backward
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        
        torch.cuda.synchronize()
        total_time += time.time() - start
        num_samples += len(batch_seqs)
    
    return total_time, num_samples


def train_efficient_epoch(
    model,
    classifier: SimpleClassificationHead,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    tokenize_fn,
    device: str,
) -> Tuple[float, int]:
    """
    Train efficient model for one epoch.
    
    Returns:
        Tuple of (total_time_s, num_samples).
    """
    model.train()
    classifier.train()
    
    criterion = nn.CrossEntropyLoss()
    
    total_time = 0.0
    num_samples = 0
    
    for batch_seqs, batch_labels in tqdm(dataloader, desc="Training"):
        input_ids, attention_mask = tokenize_fn(batch_seqs)
        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)
        labels = torch.tensor(batch_labels, dtype=torch.long, device=device)
        
        optimizer.zero_grad()
        
        start = time.time()
        
        # Forward pass
        output = model.forward_representation(input_ids, attention_mask=attention_mask)
        pooled = output[:, 0]  # CLS token
        logits = classifier(pooled)
        
        # Loss and backward
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        
        torch.cuda.synchronize()
        total_time += time.time() - start
        num_samples += len(batch_seqs)
    
    return total_time, num_samples


def benchmark_baseline_training(
    model_alias: str,
    task: str = 'H3K27ac',
    batch_size: int = 16,
    device: str = 'cuda',
    seed: int = 42,
) -> TrainingTimeResult:
    """
    Benchmark training time for baseline HuggingFace model.
    
    Args:
        model_alias: Model alias.
        task: Task name.
        batch_size: Batch size.
        device: Device to use.
        seed: Random seed.
        
    Returns:
        TrainingTimeResult.
    """
    print(f"\nBenchmarking baseline model: {model_alias}")
    print("-" * 50)
    
    torch.manual_seed(seed)
    np.random.seed(seed)
    clear_memory()
    
    # Load dataset
    print("Loading dataset...")
    train_dataset, _, _, config = load_nt_benchmark_dataset_full(task, seed=seed)
    
    num_train = len(train_dataset)
    num_classes = config.num_classes
    seq_length = config.max_seq_length
    
    print(f"  Train samples: {num_train}, Seq length: {seq_length}")
    
    # Create dataloader
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    
    # Load baseline model
    print("Loading baseline model...")
    model_name = get_hf_model_name(model_alias)
    
    hidden_size = get_hidden_size(model_alias)  # Get hidden size from registry
    
    if is_nt_model(model_name):
        model = BaselineNT.from_pretrained(
            model_name,
            device=device,
            dtype=torch.bfloat16,
            load_tokenizer=True,
        )
        tokenize_fn = lambda seqs: tokenize_nt(seqs, model_name=model_name)
    else:
        model = BaselineGENALM.from_pretrained(
            model_name,
            device=device,
            dtype=torch.bfloat16,
        )
        tokenize_fn = tokenize
    
    # Classification head
    classifier = SimpleClassificationHead(hidden_size, num_classes).to(device=device, dtype=torch.bfloat16)
    
    # Optimizer
    params = list(model.parameters()) + list(classifier.parameters())
    optimizer = torch.optim.AdamW(params, lr=1e-4)
    
    # Train for one epoch
    print("Training for 1 epoch...")
    epoch_time, num_samples = train_baseline_epoch(
        model, classifier, train_loader, optimizer, tokenize_fn, device
    )
    
    peak_memory = get_peak_memory_gb()
    
    samples_per_second = num_samples / epoch_time
    batches_per_second = len(train_loader) / epoch_time
    
    print(f"  Epoch time: {epoch_time:.2f}s")
    print(f"  Samples/sec: {samples_per_second:.2f}")
    print(f"  Peak memory: {peak_memory:.2f} GB")
    
    del model, classifier, optimizer
    clear_memory()
    
    return TrainingTimeResult(
        model_alias=model_alias,
        model_name=model_name,
        implementation='baseline',
        task=task,
        num_train_samples=num_train,
        seq_length=seq_length,
        batch_size=batch_size,
        epoch_time_s=epoch_time,
        samples_per_second=samples_per_second,
        batches_per_second=batches_per_second,
        peak_memory_gb=peak_memory,
        use_lora=False,
        lora_rank=None,
        use_checkpointing=False,
    )


def benchmark_efficient_training(
    model_alias: str,
    task: str = 'H3K27ac',
    batch_size: int = 16,
    use_lora: bool = True,
    lora_rank: int = 16,
    use_checkpointing: bool = True,
    device: str = 'cuda',
    seed: int = 42,
) -> TrainingTimeResult:
    """
    Benchmark training time for efficient model.
    
    Args:
        model_alias: Model alias.
        task: Task name.
        batch_size: Batch size.
        use_lora: Use LoRA adapters.
        lora_rank: LoRA rank.
        use_checkpointing: Use activation checkpointing.
        device: Device to use.
        seed: Random seed.
        
    Returns:
        TrainingTimeResult.
    """
    print(f"\nBenchmarking efficient model: {model_alias}")
    print(f"  LoRA: {use_lora} (rank={lora_rank}), Checkpointing: {use_checkpointing}")
    print("-" * 50)
    
    torch.manual_seed(seed)
    np.random.seed(seed)
    clear_memory()
    
    # Load dataset
    print("Loading dataset...")
    train_dataset, _, _, config = load_nt_benchmark_dataset_full(task, seed=seed)
    
    num_train = len(train_dataset)
    num_classes = config.num_classes
    seq_length = config.max_seq_length
    
    print(f"  Train samples: {num_train}, Seq length: {seq_length}")
    
    # Create dataloader
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    
    # Load efficient model
    print("Loading efficient model...")
    model_name = get_hf_model_name(model_alias)
    
    if is_nt_model(model_name):
        model = EfficientNT.from_pretrained(
            model_name,
            checkpointing=use_checkpointing,
            device=device,
            dtype=torch.bfloat16,
        )
        tokenize_fn = lambda seqs: tokenize_nt(seqs, model_name=model_name)
        hidden_size = model.hidden_size
    else:
        model = EfficientGENALM.from_pretrained(
            model_name,
            checkpointing=use_checkpointing,
            device=device,
            dtype=torch.bfloat16,
        )
        tokenize_fn = tokenize
        hidden_size = model.hidden_size
    
    # Add LoRA if requested
    if use_lora:
        model.add_lora(rank=lora_rank, alpha=lora_rank)
    
    # Classification head
    classifier = SimpleClassificationHead(hidden_size, num_classes).to(device=device, dtype=torch.bfloat16)
    
    # Optimizer
    if use_lora:
        trainable_params = list(filter(lambda p: p.requires_grad, model.parameters()))
    else:
        trainable_params = list(model.parameters())
    trainable_params.extend(classifier.parameters())
    optimizer = torch.optim.AdamW(trainable_params, lr=1e-4)
    
    # Train for one epoch
    print("Training for 1 epoch...")
    epoch_time, num_samples = train_efficient_epoch(
        model, classifier, train_loader, optimizer, tokenize_fn, device
    )
    
    peak_memory = get_peak_memory_gb()
    
    samples_per_second = num_samples / epoch_time
    batches_per_second = len(train_loader) / epoch_time
    
    print(f"  Epoch time: {epoch_time:.2f}s")
    print(f"  Samples/sec: {samples_per_second:.2f}")
    print(f"  Peak memory: {peak_memory:.2f} GB")
    
    del model, classifier, optimizer
    clear_memory()
    
    return TrainingTimeResult(
        model_alias=model_alias,
        model_name=model_name,
        implementation='efficient',
        task=task,
        num_train_samples=num_train,
        seq_length=seq_length,
        batch_size=batch_size,
        epoch_time_s=epoch_time,
        samples_per_second=samples_per_second,
        batches_per_second=batches_per_second,
        peak_memory_gb=peak_memory,
        use_lora=use_lora,
        lora_rank=lora_rank if use_lora else None,
        use_checkpointing=use_checkpointing,
    )


def run_training_time_benchmark(
    model_alias: str,
    task: str = 'H3K27ac',
    batch_size: int = 16,
    device: str = 'cuda',
    seed: int = 42,
) -> List[TrainingTimeResult]:
    """
    Run training time comparison for a model.
    
    Compares:
    1. Baseline HuggingFace model
    2. Efficient model with FlashAttention + LoRA + Checkpointing
    
    Args:
        model_alias: Model alias.
        task: Task name.
        batch_size: Batch size.
        device: Device to use.
        seed: Random seed.
        
    Returns:
        List of TrainingTimeResult.
    """
    results = []
    
    print(f"\n{'='*60}")
    print(f"Training Time Benchmark: {model_alias}")
    print(f"Task: {task}, Batch Size: {batch_size}")
    print(f"{'='*60}")
    
    # 1. Baseline
    try:
        baseline_result = benchmark_baseline_training(
            model_alias, task, batch_size, device, seed
        )
        results.append(baseline_result)
    except Exception as e:
        print(f"Error benchmarking baseline: {e}")
    
    # 2. Efficient
    try:
        efficient_result = benchmark_efficient_training(
            model_alias, task, batch_size,
            use_lora=True,
            lora_rank=16,
            use_checkpointing=True,
            device=device,
            seed=seed,
        )
        results.append(efficient_result)
    except Exception as e:
        print(f"Error benchmarking efficient: {e}")
    
    # Print comparison
    if len(results) == 2:
        baseline = results[0]
        efficient = results[1]
        speedup = baseline.epoch_time_s / efficient.epoch_time_s
        memory_reduction = baseline.peak_memory_gb / efficient.peak_memory_gb
        
        print(f"\n{'='*60}")
        print("Comparison Summary")
        print(f"{'='*60}")
        print(f"  Baseline epoch time: {baseline.epoch_time_s:.2f}s")
        print(f"  Efficient epoch time: {efficient.epoch_time_s:.2f}s")
        print(f"  Speedup: {speedup:.2f}x")
        print(f"  Memory reduction: {memory_reduction:.2f}x")
    
    return results


def run_full_benchmark(
    models: List[str] = None,
    task: str = 'H3K27ac',
    batch_sizes: List[int] = None,
    output_dir: str = 'results/training_time',
    device: str = 'cuda',
    seed: int = 42,
) -> List[TrainingTimeResult]:
    """
    Run full training time benchmark.
    """
    if models is None:
        models = ['nt-500m', 'genalm-110m']
    if batch_sizes is None:
        batch_sizes = [16]
    
    all_results = []
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    for model in models:
        for batch_size in batch_sizes:
            try:
                results = run_training_time_benchmark(
                    model_alias=model,
                    task=task,
                    batch_size=batch_size,
                    device=device,
                    seed=seed,
                )
                all_results.extend(results)
                
                # Save intermediate results
                save_results(all_results, output_path)
                
            except Exception as e:
                print(f"Error: {e}")
                continue
    
    return all_results


def save_results(results: List[TrainingTimeResult], output_dir: Path):
    """Save results to JSON and CSV."""
    import pandas as pd
    
    result_dicts = [asdict(r) for r in results]
    
    with open(output_dir / 'training_time.json', 'w') as f:
        json.dump(result_dicts, f, indent=2)
    
    df = pd.DataFrame(result_dicts)
    df.to_csv(output_dir / 'training_time_results.csv', index=False)


def main():
    parser = argparse.ArgumentParser(description="Training time benchmark")
    parser.add_argument('--model', type=str, nargs='+', default=['nt-500m'])
    parser.add_argument('--task', type=str, default='H3K27ac')
    parser.add_argument('--batch-size', type=int, nargs='+', default=[16])
    parser.add_argument('--output-dir', type=str, default='results/training_time')
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--seed', type=int, default=42)
    
    args = parser.parse_args()
    
    results = run_full_benchmark(
        models=args.model,
        task=args.task,
        batch_sizes=args.batch_size,
        output_dir=args.output_dir,
        device=args.device,
        seed=args.seed,
    )
    
    print(f"\n{'='*60}")
    print("Training Time Benchmark Complete!")
    print(f"{'='*60}")
    print(f"Results saved to: {args.output_dir}")


if __name__ == '__main__':
    main()
