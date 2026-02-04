"""
Example: Fine-tuning GENA-LM with LoRA adapters.

This script demonstrates:
1. Loading a pretrained model
2. Adding LoRA adapters for parameter-efficient fine-tuning
3. Training on a simple classification task
4. Saving and loading LoRA weights
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from typing import List, Tuple
import random

# Import efficient GENA-LM
from efficient_glm import EfficientGENALM, tokenize


# ============================================================
# Sample Dataset
# ============================================================

class DNAClassificationDataset(Dataset):
    """
    Simple dataset for DNA sequence classification.
    
    For demonstration, we create a synthetic task:
    - Class 0: Sequences with more A/T than G/C
    - Class 1: Sequences with more G/C than A/T
    """
    
    def __init__(self, num_samples: int = 1000, seq_length: int = 100):
        self.sequences = []
        self.labels = []
        
        bases_at = "ATAT"  # A/T rich
        bases_gc = "GCGC"  # G/C rich
        
        for _ in range(num_samples):
            if random.random() < 0.5:
                # A/T rich sequence
                seq = ''.join(random.choices(bases_at, k=seq_length))
                # Add some noise
                seq = list(seq)
                for i in random.sample(range(len(seq)), len(seq) // 10):
                    seq[i] = random.choice("ATCG")
                self.sequences.append(''.join(seq))
                self.labels.append(0)
            else:
                # G/C rich sequence
                seq = ''.join(random.choices(bases_gc, k=seq_length))
                # Add some noise
                seq = list(seq)
                for i in random.sample(range(len(seq)), len(seq) // 10):
                    seq[i] = random.choice("ATCG")
                self.sequences.append(''.join(seq))
                self.labels.append(1)
    
    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx):
        return self.sequences[idx], self.labels[idx]


def collate_fn(batch: List[Tuple[str, int]]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Collate function for DataLoader."""
    sequences, labels = zip(*batch)
    
    # Tokenize
    tokens, attention_mask = tokenize(list(sequences))
    labels = torch.tensor(labels, dtype=torch.long)
    
    return tokens, attention_mask, labels


# ============================================================
# Classification Head
# ============================================================

class DNAClassifier(nn.Module):
    """
    Simple classification head on top of GENA-LM.
    """
    
    def __init__(self, hidden_size: int = 768, num_classes: int = 2):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_size, num_classes),
        )
    
    def forward(self, pooled_output: torch.Tensor) -> torch.Tensor:
        return self.classifier(pooled_output)


# ============================================================
# Training Loop
# ============================================================

def train_epoch(
    model: EfficientGENALM,
    classifier: DNAClassifier,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    """Train for one epoch."""
    model.train()
    classifier.train()
    
    total_loss = 0
    num_batches = 0
    
    for tokens, attention_mask, labels in dataloader:
        tokens = tokens.to(device)
        attention_mask = attention_mask.to(device)
        labels = labels.to(device)
        
        optimizer.zero_grad()
        
        # Get pooled representation
        with torch.set_grad_enabled(True):
            pooled = model.get_pooled_output(tokens, attention_mask=attention_mask)
            logits = classifier(pooled)
            loss = criterion(logits, labels)
        
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        num_batches += 1
    
    return total_loss / num_batches


def evaluate(
    model: EfficientGENALM,
    classifier: DNAClassifier,
    dataloader: DataLoader,
    device: torch.device,
) -> Tuple[float, float]:
    """Evaluate model."""
    model.eval()
    classifier.eval()
    
    correct = 0
    total = 0
    
    with torch.no_grad():
        for tokens, attention_mask, labels in dataloader:
            tokens = tokens.to(device)
            attention_mask = attention_mask.to(device)
            labels = labels.to(device)
            
            pooled = model.get_pooled_output(tokens, attention_mask=attention_mask)
            logits = classifier(pooled)
            predictions = logits.argmax(dim=-1)
            
            correct += (predictions == labels).sum().item()
            total += labels.size(0)
    
    accuracy = correct / total
    return accuracy


# ============================================================
# Main
# ============================================================

def main():
    print("=" * 60)
    print("GENA-LM LoRA Fine-tuning Example")
    print("=" * 60)
    
    # Settings
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    batch_size = 8
    num_epochs = 3
    learning_rate = 1e-4
    lora_rank = 16
    
    print(f"\nDevice: {device}")
    print(f"Batch size: {batch_size}")
    print(f"LoRA rank: {lora_rank}")
    
    # Create datasets
    print("\nCreating datasets...")
    train_dataset = DNAClassificationDataset(num_samples=500, seq_length=100)
    val_dataset = DNAClassificationDataset(num_samples=100, seq_length=100)
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True,
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=batch_size,
        collate_fn=collate_fn,
    )
    
    print(f"Train samples: {len(train_dataset)}")
    print(f"Val samples: {len(val_dataset)}")
    
    # Load model
    print("\nLoading model...")
    model = EfficientGENALM.from_pretrained(
        'AIRI-Institute/gena-lm-bert-base-t2t-multi',
        device=device,
        dtype=torch.float32,  # Use float32 for training stability
        checkpointing=True,   # Enable activation checkpointing
    )
    
    # Add LoRA adapters
    print(f"\nAdding LoRA adapters (rank={lora_rank})...")
    model.add_lora(
        rank=lora_rank,
        layers=('query', 'key', 'value'),
    )
    
    # Count parameters
    total_params = model.total_parameters()
    trainable_params = model.trainable_parameters()
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"Trainable %: {100 * trainable_params / total_params:.2f}%")
    
    # Create classifier head
    classifier = DNAClassifier(hidden_size=768, num_classes=2).to(device)
    
    # Optimizer (only trains LoRA + classifier)
    optimizer = torch.optim.AdamW(
        list(model.parameters()) + list(classifier.parameters()),
        lr=learning_rate,
    )
    
    criterion = nn.CrossEntropyLoss()
    
    # Training loop
    print("\nTraining...")
    print("-" * 40)
    
    for epoch in range(num_epochs):
        train_loss = train_epoch(
            model, classifier, train_loader, optimizer, criterion, device
        )
        val_accuracy = evaluate(model, classifier, val_loader, device)
        
        print(f"Epoch {epoch + 1}/{num_epochs}")
        print(f"  Train Loss: {train_loss:.4f}")
        print(f"  Val Accuracy: {val_accuracy:.4f}")
    
    # Save LoRA weights
    print("\nSaving LoRA weights...")
    lora_path = "dna_classifier_lora.safetensors"
    model.save_lora(lora_path)
    print(f"Saved to: {lora_path}")
    
    # Save classifier
    classifier_path = "dna_classifier_head.pt"
    torch.save(classifier.state_dict(), classifier_path)
    print(f"Saved classifier to: {classifier_path}")
    
    # Demonstrate loading
    print("\nDemonstrating loading saved weights...")
    
    # Create fresh model
    model2 = EfficientGENALM.from_pretrained(
        'AIRI-Institute/gena-lm-bert-base-t2t-multi',
        device=device,
        dtype=torch.float32,
    )
    
    # Load LoRA
    model2.load_lora(lora_path)
    print("LoRA weights loaded!")
    
    # Load classifier
    classifier2 = DNAClassifier(hidden_size=768, num_classes=2).to(device)
    classifier2.load_state_dict(torch.load(classifier_path))
    print("Classifier weights loaded!")
    
    # Verify
    val_accuracy2 = evaluate(model2, classifier2, val_loader, device)
    print(f"Loaded model accuracy: {val_accuracy2:.4f}")
    
    print("\n" + "=" * 60)
    print("Fine-tuning example completed!")
    print("=" * 60)


if __name__ == "__main__":
    main()
