"""
LoRA ablation benchmark for parameter-efficient fine-tuning analysis.

This module benchmarks different LoRA configurations to find optimal
trade-offs between efficiency and accuracy:
- Different ranks: 4, 8, 16, 32, 64
- Different alpha values: 8, 16, 32
- Different layer placements

Similar to the analysis in the ESM-Efficient paper (ESME).
"""

import gc
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, asdict
import itertools

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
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
from efficient_glm.registry import get_hf_model_name
from efficient_glm.lora import add_lora_to_model, get_lora_params


def clear_memory():
    """Clear GPU memory cache."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def get_memory_gb() -> float:
    """Get current peak GPU memory in GB."""
    if torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / (1024 ** 3)
    return 0.0


def generate_synthetic_data(
    num_samples: int = 1000,
    seq_length: int = 512,
    num_classes: int = 2,
    seed: int = 42,
) -> Tuple[List[str], List[int]]:
    """Generate synthetic DNA sequences and labels for benchmarking."""
    import random
    random.seed(seed)
    np.random.seed(seed)
    
    bases = "ATCG"
    sequences = [
        ''.join(random.choices(bases, k=seq_length))
        for _ in range(num_samples)
    ]
    labels = np.random.randint(0, num_classes, size=num_samples).tolist()
    
    return sequences, labels


class SimpleClassificationHead(nn.Module):
    """Simple classification head for downstream tasks."""
    
    def __init__(self, hidden_size: int, num_classes: int, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, num_classes)
    
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        cls_output = hidden_states[:, 0, :]
        cls_output = self.dropout(cls_output)
        return self.classifier(cls_output)


def train_with_lora(
    model: nn.Module,
    classifier: nn.Module,
    train_dataloader: DataLoader,
    val_dataloader: DataLoader,
    num_epochs: int = 3,
    learning_rate: float = 1e-4,
    device: str = 'cuda',
) -> Dict[str, Any]:
    """Train model with LoRA and return metrics."""
    
    lora_params = get_lora_params(model)
    classifier_params = list(classifier.parameters())
    
    optimizer = torch.optim.AdamW(
        lora_params + classifier_params,
        lr=learning_rate,
    )
    
    criterion = nn.CrossEntropyLoss()
    
    history = {'train_loss': [], 'val_loss': [], 'val_accuracy': [], 'val_f1': []}
    best_val_accuracy = 0.0
    best_val_f1 = 0.0
    
    clear_memory()
    start_time = time.time()
    
    for epoch in range(num_epochs):
        model.train()
        classifier.train()
        train_loss = 0.0
        
        for batch in train_dataloader:
            input_ids, attention_mask, labels = batch
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            labels = labels.to(device)
            
            optimizer.zero_grad()
            
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                # Use forward_representation to get hidden states instead of logits
                hidden_states = model.forward_representation(input_ids, attention_mask=attention_mask)
                
                logits = classifier(hidden_states)
                loss = criterion(logits, labels)
            
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        
        train_loss /= len(train_dataloader)
        history['train_loss'].append(train_loss)
        
        # Validation
        model.eval()
        classifier.eval()
        val_loss = 0.0
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for batch in val_dataloader:
                input_ids, attention_mask, labels = batch
                input_ids = input_ids.to(device)
                attention_mask = attention_mask.to(device)
                labels = labels.to(device)
                
                with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                    # Use forward_representation to get hidden states instead of logits
                    hidden_states = model.forward_representation(input_ids, attention_mask=attention_mask)
                    
                    logits = classifier(hidden_states)
                    loss = criterion(logits, labels)
                
                val_loss += loss.item()
                preds = torch.argmax(logits, dim=1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        val_loss /= len(val_dataloader)
        history['val_loss'].append(val_loss)
        
        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)
        accuracy = (all_preds == all_labels).mean()
        
        from sklearn.metrics import f1_score
        f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)
        
        history['val_accuracy'].append(accuracy)
        history['val_f1'].append(f1)
        
        best_val_accuracy = max(best_val_accuracy, accuracy)
        best_val_f1 = max(best_val_f1, f1)
    
    training_time = time.time() - start_time
    peak_memory = get_memory_gb()
    
    return {
        'history': history,
        'best_val_accuracy': best_val_accuracy,
        'best_val_f1': best_val_f1,
        'training_time_seconds': training_time,
        'peak_memory_gb': peak_memory,
    }


def run_lora_ablation(
    model_name: str = 'AIRI-Institute/gena-lm-bert-base-t2t-multi',
    ranks: List[int] = [4, 8, 16, 32],
    alphas: List[int] = [8, 16, 32],
    target_modules_list: Optional[List[List[str]]] = None,
    num_samples: int = 1000,
    seq_length: int = 512,
    num_epochs: int = 3,
    batch_size: int = 16,
    learning_rate: float = 1e-4,
    device: str = 'cuda',
    seed: int = 42,
    output_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """Run LoRA ablation study."""
    # Convert model alias to HuggingFace model name if needed
    model_alias = model_name
    model_name = get_hf_model_name(model_name)
    
    print(f"\n{'='*60}")
    print(f"LoRA Ablation Study")
    print(f"{'='*60}")
    print(f"Model: {model_alias} ({model_name})")
    print(f"Ranks: {ranks}")
    print(f"Alphas: {alphas}")
    print()
    
    use_nt = is_nt_model(model_name)
    
    # Generate synthetic data
    print("Generating synthetic training data...")
    sequences, labels = generate_synthetic_data(num_samples, seq_length, 2, seed)
    
    split_idx = int(0.8 * len(sequences))
    train_sequences = sequences[:split_idx]
    train_labels = labels[:split_idx]
    val_sequences = sequences[split_idx:]
    val_labels = labels[split_idx:]
    
    # Tokenize
    print("Tokenizing sequences...")
    if use_nt:
        # tokenize_nt expects model_name string and returns (input_ids, attention_mask)
        train_ids, train_mask = tokenize_nt(train_sequences, model_name, max_length=seq_length, padding=True)
        val_ids, val_mask = tokenize_nt(val_sequences, model_name, max_length=seq_length, padding=True)
    else:
        # tokenize expects model_name string, not tokenizer object
        train_ids, train_mask = tokenize(train_sequences, model_name, max_length=seq_length, padding=True)
        val_ids, val_mask = tokenize(val_sequences, model_name, max_length=seq_length, padding=True)
    
    train_dataset = TensorDataset(train_ids, train_mask, torch.tensor(train_labels))
    val_dataset = TensorDataset(val_ids, val_mask, torch.tensor(val_labels))
    
    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_dataloader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    if target_modules_list is None:
        target_modules_list = [['query', 'value'], ['query', 'key', 'value']]
    
    results = {
        'model_alias': model_alias,
        'model_name': model_name,
        'ranks': ranks,
        'alphas': alphas,
        'num_samples': num_samples,
        'ablation_results': [],
    }
    
    configs = list(itertools.product(ranks, alphas, range(len(target_modules_list))))
    
    print(f"\nRunning {len(configs)} configurations...")
    
    for rank, alpha, tm_idx in tqdm(configs, desc="LoRA Ablation"):
        target_modules = target_modules_list[tm_idx]
        
        clear_memory()
        
        try:
            if use_nt:
                model = EfficientNT.from_pretrained(model_name, device=device, dtype=torch.bfloat16)
            else:
                model = EfficientGENALM.from_pretrained(model_name, device=device, dtype=torch.bfloat16)
            
            model.eval()
            add_lora_to_model(model, rank=rank, alpha=alpha, target_modules=target_modules)
            
            hidden_size = model.config.hidden_size if hasattr(model, 'config') else 768
            classifier = SimpleClassificationHead(hidden_size, num_classes=2).to(device)
            
            total_params = sum(p.numel() for p in model.parameters())
            trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            trainable_params += sum(p.numel() for p in classifier.parameters())
            
            train_results = train_with_lora(
                model, classifier, train_dataloader, val_dataloader,
                num_epochs=num_epochs, learning_rate=learning_rate, device=device,
            )
            
            result = {
                'config': {'rank': rank, 'alpha': alpha, 'target_modules': target_modules},
                'best_val_accuracy': train_results['best_val_accuracy'],
                'best_val_f1': train_results['best_val_f1'],
                'trainable_ratio': trainable_params / total_params * 100,
                'training_time_seconds': train_results['training_time_seconds'],
                'peak_memory_gb': train_results['peak_memory_gb'],
            }
            
            results['ablation_results'].append(result)
            print(f"  r={rank}, a={alpha}: acc={result['best_val_accuracy']:.4f}")
            
            del model, classifier
            clear_memory()
            
        except Exception as e:
            print(f"  Error: {e}")
            results['ablation_results'].append({
                'config': {'rank': rank, 'alpha': alpha},
                'error': str(e),
            })
    
    if output_dir:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        with open(output_path / 'lora_sweep.json', 'w') as f:
            json.dump(results, f, indent=2)
    
    return results


def main():
    """Run LoRA ablation from command line."""
    import argparse
    
    parser = argparse.ArgumentParser(description="LoRA ablation study")
    parser.add_argument('--model', type=str, default='AIRI-Institute/gena-lm-bert-base-t2t-multi')
    parser.add_argument('--ranks', nargs='+', type=int, default=[4, 8, 16, 32])
    parser.add_argument('--alphas', nargs='+', type=int, default=[8, 16, 32])
    parser.add_argument('--num-samples', type=int, default=1000)
    parser.add_argument('--num-epochs', type=int, default=3)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--output', type=str, default='results/lora_ablation')
    
    args = parser.parse_args()
    
    return run_lora_ablation(
        model_name=args.model,
        ranks=args.ranks,
        alphas=args.alphas,
        num_samples=args.num_samples,
        num_epochs=args.num_epochs,
        device=args.device,
        output_dir=args.output,
    )


if __name__ == '__main__':
    main()
