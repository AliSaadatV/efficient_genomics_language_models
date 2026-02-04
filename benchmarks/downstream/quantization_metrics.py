"""
Quantization metrics benchmark for efficient GLM models.

This benchmark measures how quantization (4-bit, 8-bit) affects model performance
on downstream tasks, similar to Figure 2 in the Efficient ESM paper.

Tasks: promoter_all, enhancers, splice_sites_all
Metrics: F1, Accuracy, AU-ROC
Quantization levels: FP16/BF16 (baseline), 8-bit, 4-bit

Usage:
    python -m benchmarks.downstream.quantization_metrics
    python -m benchmarks.downstream.quantization_metrics --model nt-500m --task promoter_all
"""

import argparse
import json
import time
import gc
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm

# Import from main package
# Note: Install package with `pip install -e .` from repo root

from efficient_glm import (
    EfficientGENALM,
    EfficientNT,
    tokenize,
    tokenize_nt,
    is_nt_model,
)
from efficient_glm.registry import (
    MODEL_REGISTRY,
    DATASET_REGISTRY,
    get_model_config,
    get_hf_model_name,
)
from benchmarks.utils.data_loading import (
    load_nt_benchmark_dataset_full,
    DNADataset,
)
from benchmarks.utils.metrics import (
    compute_binary_metrics,
    compute_multiclass_metrics,
)


@dataclass
class QuantizationMetricsResult:
    """Results from quantization metrics benchmark."""
    model_alias: str
    model_name: str
    task: str
    quantization: Optional[str]
    num_train_samples: int
    num_test_samples: int
    # Metrics
    accuracy: float
    f1: float
    auroc: Optional[float]
    auprc: Optional[float]
    # Training info
    num_epochs: int
    final_train_loss: float
    best_val_loss: float
    # Timing
    training_time_s: float
    inference_time_s: float
    # Memory
    peak_memory_gb: float


def clear_memory():
    """Clear GPU memory."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def get_peak_memory_gb() -> float:
    """Get peak GPU memory in GB."""
    if torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / (1024 ** 3)
    return 0.0


def get_model_and_tokenizer(
    model_alias: str,
    quantization: Optional[str],
    device: str = 'cuda',
    checkpointing: bool = False,
):
    """
    Load model and get appropriate tokenizer function.
    
    Args:
        model_alias: Model alias or HuggingFace name.
        quantization: Quantization mode (None, '4bit', '8bit').
        device: Device to load model to.
        checkpointing: Enable activation checkpointing.
        
    Returns:
        Tuple of (model, tokenize_fn, model_type).
    """
    model_name = get_hf_model_name(model_alias)
    
    if is_nt_model(model_name):
        model = EfficientNT.from_pretrained(
            model_name,
            quantization=quantization,
            checkpointing=checkpointing,
            device=device,
            dtype=torch.bfloat16,
        )
        tokenize_fn = lambda seqs: tokenize_nt(seqs, model_name=model_name)
        model_type = 'nt'
    else:
        model = EfficientGENALM.from_pretrained(
            model_name,
            quantization=quantization,
            checkpointing=checkpointing,
            device=device,
            dtype=torch.bfloat16,
        )
        tokenize_fn = tokenize
        model_type = 'genalm'
    
    return model, tokenize_fn, model_type


class ClassificationHead(nn.Module):
    """Simple classification head for fine-tuning."""
    
    def __init__(self, hidden_size: int, num_classes: int, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, num_classes)
    
    def forward(self, pooled_output: torch.Tensor) -> torch.Tensor:
        x = self.dropout(pooled_output)
        return self.classifier(x)


def train_epoch(
    model,
    classifier: ClassificationHead,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    tokenize_fn,
    device: str,
    num_classes: int,
) -> float:
    """Train for one epoch."""
    model.train()
    classifier.train()
    
    total_loss = 0.0
    num_batches = 0
    
    criterion = nn.CrossEntropyLoss()
    
    for batch_seqs, batch_labels in dataloader:
        # Tokenize
        input_ids, attention_mask = tokenize_fn(batch_seqs)
        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)
        labels = torch.tensor(batch_labels, dtype=torch.long, device=device)
        
        # Forward
        optimizer.zero_grad()
        
        # Get pooled representation
        hidden_states = model.forward_representation(
            input_ids, attention_mask=attention_mask
        )
        # Use CLS token (first token)
        pooled = hidden_states[:, 0]
        
        # Classify
        logits = classifier(pooled)
        
        # Loss
        loss = criterion(logits, labels)
        
        # Backward
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        num_batches += 1
    
    return total_loss / max(num_batches, 1)


@torch.no_grad()
def evaluate(
    model,
    classifier: ClassificationHead,
    dataloader: DataLoader,
    tokenize_fn,
    device: str,
    num_classes: int,
) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate model on dataset."""
    model.eval()
    classifier.eval()
    
    all_labels = []
    all_preds = []
    all_probs = []
    total_loss = 0.0
    num_batches = 0
    
    criterion = nn.CrossEntropyLoss()
    
    for batch_seqs, batch_labels in dataloader:
        input_ids, attention_mask = tokenize_fn(batch_seqs)
        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)
        labels = torch.tensor(batch_labels, dtype=torch.long, device=device)
        
        hidden_states = model.forward_representation(
            input_ids, attention_mask=attention_mask
        )
        pooled = hidden_states[:, 0]
        logits = classifier(pooled)
        
        loss = criterion(logits, labels)
        total_loss += loss.item()
        num_batches += 1
        
        probs = torch.softmax(logits, dim=-1)
        preds = logits.argmax(dim=-1)
        
        all_labels.extend(batch_labels)
        all_preds.extend(preds.cpu().numpy())
        all_probs.extend(probs.float().cpu().numpy())
    
    avg_loss = total_loss / max(num_batches, 1)
    return avg_loss, np.array(all_labels), np.array(all_preds), np.array(all_probs)


def run_quantization_benchmark(
    model_alias: str,
    task: str,
    quantization: Optional[str],
    num_epochs: int = 5,
    batch_size: int = 16,
    learning_rate: float = 1e-4,
    lora_rank: int = 16,
    device: str = 'cuda',
    seed: int = 42,
) -> QuantizationMetricsResult:
    """
    Run quantization benchmark for a specific model, task, and quantization level.
    
    Args:
        model_alias: Model alias (e.g., 'nt-500m').
        task: Task name (e.g., 'promoter_all').
        quantization: Quantization mode (None, '4bit', '8bit').
        num_epochs: Number of training epochs.
        batch_size: Training batch size.
        learning_rate: Learning rate for LoRA fine-tuning.
        lora_rank: LoRA rank.
        device: Device to use.
        seed: Random seed.
        
    Returns:
        QuantizationMetricsResult with benchmark results.
    """
    print(f"\n{'='*60}")
    print(f"Model: {model_alias}, Task: {task}, Quantization: {quantization or 'None'}")
    print(f"{'='*60}")
    
    # Set seed
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    clear_memory()
    
    # Load dataset
    print("Loading dataset...")
    train_dataset, val_dataset, test_dataset, config = load_nt_benchmark_dataset_full(
        task, seed=seed
    )
    
    num_classes = config.num_classes
    task_type = config.task_type
    
    print(f"  Train: {len(train_dataset)}, Val: {len(val_dataset)}, Test: {len(test_dataset)}")
    print(f"  Classes: {num_classes}, Type: {task_type}")
    
    # Create dataloaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    # Load model
    print(f"Loading model with quantization={quantization}...")
    model, tokenize_fn, model_type = get_model_and_tokenizer(
        model_alias, quantization, device
    )
    
    model_name = get_hf_model_name(model_alias)
    model_config = get_model_config(model_alias) if model_alias in MODEL_REGISTRY else None
    hidden_size = model_config.hidden_size if model_config else 768
    
    # Infer hidden size from model
    if hasattr(model, 'hidden_size'):
        hidden_size = model.hidden_size
    
    # Add LoRA adapters
    print(f"Adding LoRA adapters (rank={lora_rank})...")
    model.add_lora(rank=lora_rank, alpha=lora_rank)
    
    # Create classifier head
    classifier = ClassificationHead(hidden_size, num_classes).to(device=device, dtype=torch.bfloat16)
    
    # Optimizer
    trainable_params = list(filter(lambda p: p.requires_grad, model.parameters()))
    trainable_params.extend(classifier.parameters())
    optimizer = torch.optim.AdamW(trainable_params, lr=learning_rate)
    
    # Training
    print(f"\nTraining for {num_epochs} epochs...")
    best_val_loss = float('inf')
    training_start = time.time()
    
    for epoch in range(num_epochs):
        train_loss = train_epoch(
            model, classifier, train_loader, optimizer, tokenize_fn, device, num_classes
        )
        val_loss, _, _, _ = evaluate(
            model, classifier, val_loader, tokenize_fn, device, num_classes
        )
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
        
        print(f"  Epoch {epoch+1}/{num_epochs}: train_loss={train_loss:.4f}, val_loss={val_loss:.4f}")
    
    training_time = time.time() - training_start
    
    # Evaluation
    print("\nEvaluating on test set...")
    eval_start = time.time()
    test_loss, test_labels, test_preds, test_probs = evaluate(
        model, classifier, test_loader, tokenize_fn, device, num_classes
    )
    inference_time = time.time() - eval_start
    
    # Compute metrics
    if task_type == 'binary' or num_classes == 2:
        metrics = compute_binary_metrics(test_labels, test_preds, test_probs[:, 1])
    else:
        metrics = compute_multiclass_metrics(test_labels, test_preds, test_probs)
    
    peak_memory = get_peak_memory_gb()
    
    print(f"\nResults:")
    print(f"  Accuracy: {metrics['accuracy']:.4f}")
    print(f"  F1: {metrics['f1']:.4f}")
    if 'auroc' in metrics:
        print(f"  AU-ROC: {metrics['auroc']:.4f}")
    print(f"  Peak Memory: {peak_memory:.2f} GB")
    
    # Cleanup
    del model, classifier, optimizer
    clear_memory()
    
    return QuantizationMetricsResult(
        model_alias=model_alias,
        model_name=model_name,
        task=task,
        quantization=quantization,
        num_train_samples=len(train_dataset),
        num_test_samples=len(test_dataset),
        accuracy=metrics['accuracy'],
        f1=metrics['f1'],
        auroc=metrics.get('auroc'),
        auprc=metrics.get('auprc'),
        num_epochs=num_epochs,
        final_train_loss=train_loss,
        best_val_loss=best_val_loss,
        training_time_s=training_time,
        inference_time_s=inference_time,
        peak_memory_gb=peak_memory,
    )


def run_full_benchmark(
    models: List[str] = None,
    tasks: List[str] = None,
    quantizations: List[Optional[str]] = None,
    output_dir: str = 'results/quantization_metrics',
    **kwargs,
) -> List[QuantizationMetricsResult]:
    """
    Run full quantization benchmark across models, tasks, and quantization levels.
    
    Args:
        models: List of model aliases.
        tasks: List of task names.
        quantizations: List of quantization modes.
        output_dir: Output directory for results.
        **kwargs: Additional arguments for run_quantization_benchmark.
        
    Returns:
        List of QuantizationMetricsResult.
    """
    if models is None:
        models = ['nt-500m', 'genalm-110m']
    if tasks is None:
        tasks = ['promoter_all', 'enhancers', 'splice_sites_all']
    if quantizations is None:
        quantizations = [None, '8bit', '4bit']
    
    # Check bitsandbytes availability for quantized modes
    quantized_modes = [q for q in quantizations if q is not None]
    if quantized_modes:
        try:
            import bitsandbytes
            print(f"bitsandbytes version: {bitsandbytes.__version__}")
        except ImportError:
            print("=" * 60)
            print("WARNING: bitsandbytes is not installed!")
            print("Quantization modes (4bit, 8bit) will fail.")
            print("Install with: pip install bitsandbytes")
            print("=" * 60)
            print(f"Removing quantized modes from benchmark: {quantized_modes}")
            quantizations = [None]  # Only run non-quantized
    
    results = []
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    total_runs = len(models) * len(tasks) * len(quantizations)
    run_idx = 0
    
    errors = []
    
    for model in models:
        for task in tasks:
            for quant in quantizations:
                run_idx += 1
                print(f"\n{'#'*60}")
                print(f"Run {run_idx}/{total_runs}")
                print(f"{'#'*60}")
                
                try:
                    result = run_quantization_benchmark(
                        model_alias=model,
                        task=task,
                        quantization=quant,
                        **kwargs,
                    )
                    results.append(result)
                    
                    # Save intermediate results
                    save_results(results, output_path, errors)
                    
                except Exception as e:
                    import traceback
                    error_info = {
                        'model_alias': model,
                        'task': task,
                        'quantization': quant,
                        'error': str(e),
                        'traceback': traceback.format_exc(),
                    }
                    errors.append(error_info)
                    print(f"Error: {e}")
                    print(f"Traceback: {traceback.format_exc()}")
                    
                    # Save errors too so we know what failed
                    save_results(results, output_path, errors)
                    continue
    
    # Print summary of errors if any
    if errors:
        print(f"\n{'='*60}")
        print(f"WARNING: {len(errors)} run(s) failed:")
        print(f"{'='*60}")
        for err in errors:
            print(f"  - {err['model_alias']} / {err['task']} / {err['quantization']}: {err['error']}")
    
    return results


def save_results(results: List[QuantizationMetricsResult], output_dir: Path, errors: List[dict] = None):
    """Save results to JSON and CSV, including any errors that occurred."""
    import pandas as pd
    
    # Convert to dicts
    result_dicts = [asdict(r) for r in results]
    
    # Save JSON (with errors if any)
    output_data = result_dicts
    if errors:
        output_data = {
            'results': result_dicts,
            'errors': errors,
        }
    
    with open(output_dir / 'quantization.json', 'w') as f:
        json.dump(output_data, f, indent=2)
    
    # Save CSV (results only)
    if result_dicts:
        df = pd.DataFrame(result_dicts)
        df.to_csv(output_dir / 'quantization_metrics_results.csv', index=False)
    
    # Save errors to separate file for easy inspection
    if errors:
        with open(output_dir / 'quantization_metrics_errors.json', 'w') as f:
            json.dump(errors, f, indent=2)
        print(f"Errors saved to: {output_dir / 'quantization_metrics_errors.json'}")


def main():
    parser = argparse.ArgumentParser(description="Quantization metrics benchmark")
    parser.add_argument('--model', type=str, nargs='+', default=['nt-500m', 'genalm-110m'])
    parser.add_argument('--task', type=str, nargs='+', default=['promoter_all', 'enhancers', 'splice_sites_all'])
    parser.add_argument('--quantization', type=str, nargs='+', default=['none', '8bit', '4bit'])
    parser.add_argument('--num-epochs', type=int, default=5)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--learning-rate', type=float, default=1e-4)
    parser.add_argument('--lora-rank', type=int, default=16)
    parser.add_argument('--output-dir', type=str, default='results/quantization_metrics')
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--seed', type=int, default=42)
    
    args = parser.parse_args()
    
    # Convert 'none' to None
    quantizations = [None if q.lower() == 'none' else q for q in args.quantization]
    
    results = run_full_benchmark(
        models=args.model,
        tasks=args.task,
        quantizations=quantizations,
        output_dir=args.output_dir,
        num_epochs=args.num_epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        lora_rank=args.lora_rank,
        device=args.device,
        seed=args.seed,
    )
    
    print(f"\n{'='*60}")
    print("Benchmark Complete!")
    print(f"{'='*60}")
    print(f"Results saved to: {args.output_dir}")


if __name__ == '__main__':
    main()
