"""
Data loading utilities for downstream task benchmarks.

This module provides utilities for:
- Loading DNA sequence datasets for various tasks
- Loading HuggingFace NT benchmark datasets
- Data preprocessing and splitting
- Synthetic data generation for testing
"""

import os
import random
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union, Any
from dataclasses import dataclass

import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd

try:
    from datasets import load_dataset
    HF_DATASETS_AVAILABLE = True
except ImportError:
    HF_DATASETS_AVAILABLE = False
    load_dataset = None


@dataclass
class DNADatasetConfig:
    """Configuration for DNA datasets."""
    name: str
    task_type: str  # 'binary', 'multiclass', 'multilabel', 'regression'
    num_classes: Optional[int] = None
    class_names: Optional[List[str]] = None
    max_seq_length: int = 512


class DNADataset(Dataset):
    """
    Generic DNA sequence dataset.
    
    Args:
        sequences: List of DNA sequences.
        labels: List of labels (int for classification, float for regression).
        config: Dataset configuration.
        tokenizer_fn: Tokenization function.
    """
    
    def __init__(
        self,
        sequences: List[str],
        labels: Union[List[int], List[float], List[List[int]]],
        config: Optional[DNADatasetConfig] = None,
        tokenizer_fn: Optional[callable] = None,
    ):
        self.sequences = sequences
        self.labels = labels
        self.config = config or DNADatasetConfig(
            name="generic",
            task_type="binary",
        )
        self.tokenizer_fn = tokenizer_fn
    
    def __len__(self) -> int:
        return len(self.sequences)
    
    def __getitem__(self, idx: int) -> Tuple[str, Union[int, float, List[int]]]:
        return self.sequences[idx], self.labels[idx]


def split_dataset(
    sequences: List[str],
    labels: List[Any],
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
    stratify: bool = True,
) -> Tuple[Tuple[List, List], Tuple[List, List], Tuple[List, List]]:
    """
    Split dataset into train/val/test sets.
    
    Args:
        sequences: List of DNA sequences.
        labels: List of labels.
        train_ratio: Fraction for training.
        val_ratio: Fraction for validation.
        test_ratio: Fraction for testing.
        seed: Random seed.
        stratify: Whether to stratify by labels (for classification).
        
    Returns:
        Tuple of ((train_seqs, train_labels), (val_seqs, val_labels), (test_seqs, test_labels)).
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6
    
    random.seed(seed)
    np.random.seed(seed)
    
    n = len(sequences)
    indices = list(range(n))
    
    if stratify and isinstance(labels[0], (int, np.integer)):
        # Stratified split
        from collections import defaultdict
        label_indices = defaultdict(list)
        for i, label in enumerate(labels):
            label_indices[label].append(i)
        
        train_indices, val_indices, test_indices = [], [], []
        
        for label, idxs in label_indices.items():
            random.shuffle(idxs)
            n_label = len(idxs)
            n_train = int(n_label * train_ratio)
            n_val = int(n_label * val_ratio)
            
            train_indices.extend(idxs[:n_train])
            val_indices.extend(idxs[n_train:n_train + n_val])
            test_indices.extend(idxs[n_train + n_val:])
    else:
        # Random split
        random.shuffle(indices)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)
        
        train_indices = indices[:n_train]
        val_indices = indices[n_train:n_train + n_val]
        test_indices = indices[n_train + n_val:]
    
    train_seqs = [sequences[i] for i in train_indices]
    train_labels = [labels[i] for i in train_indices]
    val_seqs = [sequences[i] for i in val_indices]
    val_labels = [labels[i] for i in val_indices]
    test_seqs = [sequences[i] for i in test_indices]
    test_labels = [labels[i] for i in test_indices]
    
    return (train_seqs, train_labels), (val_seqs, val_labels), (test_seqs, test_labels)


def generate_synthetic_dataset(
    task_type: str = 'binary',
    num_samples: int = 1000,
    seq_length: int = 200,
    num_classes: int = 2,
    seed: int = 42,
) -> Tuple[List[str], List[Any], DNADatasetConfig]:
    """
    Generate synthetic DNA dataset for testing.
    
    Args:
        task_type: Type of task ('binary', 'multiclass', 'multilabel', 'regression').
        num_samples: Number of samples to generate.
        seq_length: Length of sequences.
        num_classes: Number of classes (for classification tasks).
        seed: Random seed.
        
    Returns:
        Tuple of (sequences, labels, config).
    """
    random.seed(seed)
    np.random.seed(seed)
    
    sequences = []
    labels = []
    
    if task_type == 'binary':
        # Binary classification based on GC content
        for _ in range(num_samples):
            if random.random() < 0.5:
                # Low GC content (A/T rich)
                bases = random.choices("ATAT", k=seq_length)
                # Add some noise
                for i in random.sample(range(seq_length), seq_length // 10):
                    bases[i] = random.choice("ATCG")
                labels.append(0)
            else:
                # High GC content (G/C rich)
                bases = random.choices("GCGC", k=seq_length)
                for i in random.sample(range(seq_length), seq_length // 10):
                    bases[i] = random.choice("ATCG")
                labels.append(1)
            sequences.append(''.join(bases))
        
        config = DNADatasetConfig(
            name="synthetic_binary",
            task_type="binary",
            num_classes=2,
            class_names=["low_gc", "high_gc"],
        )
    
    elif task_type == 'multiclass':
        # Multi-class based on sequence patterns
        patterns = ["AAA", "TTT", "GGG", "CCC"][:num_classes]
        for _ in range(num_samples):
            label = random.randint(0, num_classes - 1)
            pattern = patterns[label]
            # Generate sequence with frequent pattern
            bases = []
            for _ in range(seq_length // 3):
                if random.random() < 0.3:
                    bases.extend(list(pattern))
                else:
                    bases.extend(random.choices("ATCG", k=3))
            sequences.append(''.join(bases[:seq_length]))
            labels.append(label)
        
        config = DNADatasetConfig(
            name="synthetic_multiclass",
            task_type="multiclass",
            num_classes=num_classes,
            class_names=[f"class_{i}" for i in range(num_classes)],
        )
    
    elif task_type == 'multilabel':
        # Multi-label based on presence of motifs
        motifs = ["TATAAA", "CAAT", "GCGC", "AAAA"][:num_classes]
        for _ in range(num_samples):
            bases = random.choices("ATCG", k=seq_length)
            label = [0] * num_classes
            for i, motif in enumerate(motifs):
                if random.random() < 0.4:
                    # Insert motif
                    pos = random.randint(0, seq_length - len(motif))
                    bases[pos:pos + len(motif)] = list(motif)
                    label[i] = 1
            sequences.append(''.join(bases))
            labels.append(label)
        
        config = DNADatasetConfig(
            name="synthetic_multilabel",
            task_type="multilabel",
            num_classes=num_classes,
            class_names=[f"motif_{i}" for i in range(num_classes)],
        )
    
    elif task_type == 'regression':
        # Regression based on GC content ratio
        for _ in range(num_samples):
            gc_ratio = random.random()  # Target GC content
            bases = []
            for _ in range(seq_length):
                if random.random() < gc_ratio:
                    bases.append(random.choice("GC"))
                else:
                    bases.append(random.choice("AT"))
            sequences.append(''.join(bases))
            # Add noise to label
            labels.append(gc_ratio + random.gauss(0, 0.05))
        
        config = DNADatasetConfig(
            name="synthetic_regression",
            task_type="regression",
        )
    
    else:
        raise ValueError(f"Unknown task type: {task_type}")
    
    return sequences, labels, config


def load_fasta(filepath: str) -> List[Tuple[str, str]]:
    """
    Load sequences from FASTA file.
    
    Args:
        filepath: Path to FASTA file.
        
    Returns:
        List of (header, sequence) tuples.
    """
    sequences = []
    current_header = None
    current_seq = []
    
    with open(filepath, 'r') as f:
        for line in f:
            line = line.strip()
            if line.startswith('>'):
                if current_header is not None:
                    sequences.append((current_header, ''.join(current_seq)))
                current_header = line[1:]
                current_seq = []
            else:
                current_seq.append(line.upper())
        
        if current_header is not None:
            sequences.append((current_header, ''.join(current_seq)))
    
    return sequences


def load_csv_dataset(
    filepath: str,
    seq_column: str = 'sequence',
    label_column: str = 'label',
    sep: str = ',',
) -> Tuple[List[str], List[Any]]:
    """
    Load dataset from CSV file.
    
    Args:
        filepath: Path to CSV file.
        seq_column: Name of sequence column.
        label_column: Name of label column.
        sep: Separator character.
        
    Returns:
        Tuple of (sequences, labels).
    """
    df = pd.read_csv(filepath, sep=sep)
    sequences = df[seq_column].tolist()
    labels = df[label_column].tolist()
    return sequences, labels


def load_promoter_dataset(
    data_dir: str = 'data/promoter',
    use_synthetic: bool = True,
    num_samples: int = 2000,
    seed: int = 42,
) -> Tuple[DNADataset, DNADataset, DNADataset, DNADatasetConfig]:
    """
    Load promoter prediction dataset.
    
    Args:
        data_dir: Directory containing data files.
        use_synthetic: Use synthetic data if real data not available.
        num_samples: Number of synthetic samples.
        seed: Random seed.
        
    Returns:
        Tuple of (train_dataset, val_dataset, test_dataset, config).
    """
    data_path = Path(data_dir)
    
    # Try to load real data
    if data_path.exists() and (data_path / 'train.csv').exists():
        train_seqs, train_labels = load_csv_dataset(data_path / 'train.csv')
        val_seqs, val_labels = load_csv_dataset(data_path / 'val.csv')
        test_seqs, test_labels = load_csv_dataset(data_path / 'test.csv')
        
        config = DNADatasetConfig(
            name="promoter",
            task_type="binary",
            num_classes=2,
            class_names=["non_promoter", "promoter"],
        )
    elif use_synthetic:
        # Generate synthetic promoter data
        # Promoters often have TATA box (TATAAA) around -30 position
        random.seed(seed)
        np.random.seed(seed)
        
        sequences = []
        labels = []
        seq_length = 200
        
        for _ in range(num_samples):
            if random.random() < 0.5:
                # Non-promoter: random sequence
                seq = ''.join(random.choices("ATCG", k=seq_length))
                labels.append(0)
            else:
                # Promoter: sequence with TATA box
                seq = list(''.join(random.choices("ATCG", k=seq_length)))
                # Insert TATA box around position 160-180 (simulating -30 from TSS)
                tata_pos = random.randint(160, 175)
                seq[tata_pos:tata_pos + 6] = list("TATAAA")
                # Sometimes add CAAT box
                if random.random() < 0.5:
                    caat_pos = random.randint(100, 130)
                    seq[caat_pos:caat_pos + 4] = list("CAAT")
                seq = ''.join(seq)
                labels.append(1)
            sequences.append(seq)
        
        config = DNADatasetConfig(
            name="synthetic_promoter",
            task_type="binary",
            num_classes=2,
            class_names=["non_promoter", "promoter"],
        )
        
        # Split data
        train_data, val_data, test_data = split_dataset(
            sequences, labels, seed=seed
        )
        train_seqs, train_labels = train_data
        val_seqs, val_labels = val_data
        test_seqs, test_labels = test_data
    else:
        raise FileNotFoundError(f"Data not found at {data_dir}")
    
    train_dataset = DNADataset(train_seqs, train_labels, config)
    val_dataset = DNADataset(val_seqs, val_labels, config)
    test_dataset = DNADataset(test_seqs, test_labels, config)
    
    return train_dataset, val_dataset, test_dataset, config


def load_enhancer_dataset(
    data_dir: str = 'data/enhancer',
    use_synthetic: bool = True,
    num_samples: int = 2000,
    seed: int = 42,
) -> Tuple[DNADataset, DNADataset, DNADataset, DNADatasetConfig]:
    """
    Load enhancer prediction dataset.
    
    Args:
        data_dir: Directory containing data files.
        use_synthetic: Use synthetic data if real data not available.
        num_samples: Number of synthetic samples.
        seed: Random seed.
        
    Returns:
        Tuple of (train_dataset, val_dataset, test_dataset, config).
    """
    data_path = Path(data_dir)
    
    if data_path.exists() and (data_path / 'train.csv').exists():
        train_seqs, train_labels = load_csv_dataset(data_path / 'train.csv')
        val_seqs, val_labels = load_csv_dataset(data_path / 'val.csv')
        test_seqs, test_labels = load_csv_dataset(data_path / 'test.csv')
        
        config = DNADatasetConfig(
            name="enhancer",
            task_type="binary",
            num_classes=2,
            class_names=["non_enhancer", "enhancer"],
        )
    elif use_synthetic:
        # Generate synthetic enhancer data
        # Enhancers have high density of TF binding motifs
        random.seed(seed)
        np.random.seed(seed)
        
        sequences = []
        labels = []
        seq_length = 300
        
        tf_motifs = ["GATA", "CACGTG", "TGACC", "AGGTCA", "CCAAT"]
        
        for _ in range(num_samples):
            seq = list(''.join(random.choices("ATCG", k=seq_length)))
            
            if random.random() < 0.5:
                # Non-enhancer: random sequence, maybe 0-1 motifs
                num_motifs = random.randint(0, 1)
                labels.append(0)
            else:
                # Enhancer: multiple TF binding motifs
                num_motifs = random.randint(3, 6)
                labels.append(1)
            
            for _ in range(num_motifs):
                motif = random.choice(tf_motifs)
                pos = random.randint(0, seq_length - len(motif))
                seq[pos:pos + len(motif)] = list(motif)
            
            sequences.append(''.join(seq))
        
        config = DNADatasetConfig(
            name="synthetic_enhancer",
            task_type="binary",
            num_classes=2,
            class_names=["non_enhancer", "enhancer"],
        )
        
        train_data, val_data, test_data = split_dataset(
            sequences, labels, seed=seed
        )
        train_seqs, train_labels = train_data
        val_seqs, val_labels = val_data
        test_seqs, test_labels = test_data
    else:
        raise FileNotFoundError(f"Data not found at {data_dir}")
    
    train_dataset = DNADataset(train_seqs, train_labels, config)
    val_dataset = DNADataset(val_seqs, val_labels, config)
    test_dataset = DNADataset(test_seqs, test_labels, config)
    
    return train_dataset, val_dataset, test_dataset, config


def load_tf_binding_dataset(
    data_dir: str = 'data/tf_binding',
    use_synthetic: bool = True,
    num_samples: int = 2000,
    num_tfs: int = 5,
    seed: int = 42,
) -> Tuple[DNADataset, DNADataset, DNADataset, DNADatasetConfig]:
    """
    Load transcription factor binding prediction dataset.
    
    Args:
        data_dir: Directory containing data files.
        use_synthetic: Use synthetic data if real data not available.
        num_samples: Number of synthetic samples.
        num_tfs: Number of TFs for multi-label classification.
        seed: Random seed.
        
    Returns:
        Tuple of (train_dataset, val_dataset, test_dataset, config).
    """
    data_path = Path(data_dir)
    
    if data_path.exists() and (data_path / 'train.csv').exists():
        # Load real data
        df_train = pd.read_csv(data_path / 'train.csv')
        df_val = pd.read_csv(data_path / 'val.csv')
        df_test = pd.read_csv(data_path / 'test.csv')
        
        train_seqs = df_train['sequence'].tolist()
        val_seqs = df_val['sequence'].tolist()
        test_seqs = df_test['sequence'].tolist()
        
        # Assume label columns are TF names
        label_cols = [c for c in df_train.columns if c != 'sequence']
        train_labels = df_train[label_cols].values.tolist()
        val_labels = df_val[label_cols].values.tolist()
        test_labels = df_test[label_cols].values.tolist()
        
        config = DNADatasetConfig(
            name="tf_binding",
            task_type="multilabel",
            num_classes=len(label_cols),
            class_names=label_cols,
        )
    elif use_synthetic:
        # Generate synthetic TF binding data
        random.seed(seed)
        np.random.seed(seed)
        
        # TF motifs (simplified)
        tf_motifs = {
            "SP1": "GGGCGG",
            "AP1": "TGAGTCA",
            "CREB": "TGACGTCA",
            "NFkB": "GGGRNNYYCC",
            "GATA": "WGATAR",
        }
        tf_names = list(tf_motifs.keys())[:num_tfs]
        
        sequences = []
        labels = []
        seq_length = 200
        
        for _ in range(num_samples):
            seq = list(''.join(random.choices("ATCG", k=seq_length)))
            label = [0] * num_tfs
            
            for i, tf in enumerate(tf_names):
                motif = tf_motifs[tf]
                # Expand IUPAC codes for simplicity
                motif = motif.replace('R', random.choice('AG'))
                motif = motif.replace('Y', random.choice('CT'))
                motif = motif.replace('N', random.choice('ATCG'))
                motif = motif.replace('W', random.choice('AT'))
                
                if random.random() < 0.3:  # 30% chance each TF binds
                    pos = random.randint(0, seq_length - len(motif))
                    seq[pos:pos + len(motif)] = list(motif)
                    label[i] = 1
            
            sequences.append(''.join(seq))
            labels.append(label)
        
        config = DNADatasetConfig(
            name="synthetic_tf_binding",
            task_type="multilabel",
            num_classes=num_tfs,
            class_names=tf_names,
        )
        
        train_data, val_data, test_data = split_dataset(
            sequences, labels, seed=seed, stratify=False
        )
        train_seqs, train_labels = train_data
        val_seqs, val_labels = val_data
        test_seqs, test_labels = test_data
    else:
        raise FileNotFoundError(f"Data not found at {data_dir}")
    
    train_dataset = DNADataset(train_seqs, train_labels, config)
    val_dataset = DNADataset(val_seqs, val_labels, config)
    test_dataset = DNADataset(test_seqs, test_labels, config)
    
    return train_dataset, val_dataset, test_dataset, config


def load_variant_dataset(
    data_dir: str = 'data/variants',
    use_synthetic: bool = True,
    num_samples: int = 1000,
    seed: int = 42,
) -> Tuple[DNADataset, DNADataset, DNADataset, DNADatasetConfig]:
    """
    Load variant effect prediction dataset.
    
    Args:
        data_dir: Directory containing data files.
        use_synthetic: Use synthetic data if real data not available.
        num_samples: Number of synthetic samples.
        seed: Random seed.
        
    Returns:
        Tuple of (train_dataset, val_dataset, test_dataset, config).
    """
    data_path = Path(data_dir)
    
    if data_path.exists() and (data_path / 'train.csv').exists():
        train_seqs, train_labels = load_csv_dataset(
            data_path / 'train.csv', label_column='effect_score'
        )
        val_seqs, val_labels = load_csv_dataset(
            data_path / 'val.csv', label_column='effect_score'
        )
        test_seqs, test_labels = load_csv_dataset(
            data_path / 'test.csv', label_column='effect_score'
        )
        
        config = DNADatasetConfig(
            name="variant_effect",
            task_type="regression",
        )
    elif use_synthetic:
        # Generate synthetic variant effect data
        # Effect correlates with disruption of conserved motifs
        random.seed(seed)
        np.random.seed(seed)
        
        sequences = []
        labels = []
        seq_length = 200
        
        conserved_motifs = ["TATAAA", "CAAT", "GCGC", "CACGTG"]
        
        for _ in range(num_samples):
            # Generate sequence with some conserved motifs
            seq = list(''.join(random.choices("ATCG", k=seq_length)))
            
            # Insert some conserved motifs
            motif_positions = []
            for motif in conserved_motifs:
                if random.random() < 0.3:
                    pos = random.randint(0, seq_length - len(motif))
                    seq[pos:pos + len(motif)] = list(motif)
                    motif_positions.append((pos, pos + len(motif)))
            
            # Pick a random position for the "variant"
            var_pos = random.randint(0, seq_length - 1)
            
            # Effect score: negative if variant is in conserved region
            in_conserved = any(start <= var_pos < end for start, end in motif_positions)
            
            if in_conserved:
                effect = -abs(random.gauss(0.5, 0.2))  # Negative (deleterious)
            else:
                effect = random.gauss(0, 0.1)  # Neutral
            
            sequences.append(''.join(seq))
            labels.append(effect)
        
        config = DNADatasetConfig(
            name="synthetic_variant_effect",
            task_type="regression",
        )
        
        train_data, val_data, test_data = split_dataset(
            sequences, labels, seed=seed, stratify=False
        )
        train_seqs, train_labels = train_data
        val_seqs, val_labels = val_data
        test_seqs, test_labels = test_data
    else:
        raise FileNotFoundError(f"Data not found at {data_dir}")
    
    train_dataset = DNADataset(train_seqs, train_labels, config)
    val_dataset = DNADataset(val_seqs, val_labels, config)
    test_dataset = DNADataset(test_seqs, test_labels, config)
    
    return train_dataset, val_dataset, test_dataset, config


def load_classification_dataset(
    data_dir: str = 'data/classification',
    use_synthetic: bool = True,
    num_samples: int = 2000,
    num_classes: int = 4,
    seed: int = 42,
) -> Tuple[DNADataset, DNADataset, DNADataset, DNADatasetConfig]:
    """
    Load sequence classification dataset.
    
    Args:
        data_dir: Directory containing data files.
        use_synthetic: Use synthetic data if real data not available.
        num_samples: Number of synthetic samples.
        num_classes: Number of classes.
        seed: Random seed.
        
    Returns:
        Tuple of (train_dataset, val_dataset, test_dataset, config).
    """
    data_path = Path(data_dir)
    
    if data_path.exists() and (data_path / 'train.csv').exists():
        train_seqs, train_labels = load_csv_dataset(data_path / 'train.csv')
        val_seqs, val_labels = load_csv_dataset(data_path / 'val.csv')
        test_seqs, test_labels = load_csv_dataset(data_path / 'test.csv')
        
        unique_labels = sorted(set(train_labels))
        config = DNADatasetConfig(
            name="classification",
            task_type="multiclass",
            num_classes=len(unique_labels),
            class_names=[str(l) for l in unique_labels],
        )
    elif use_synthetic:
        # Generate synthetic classification data
        # Different classes have different characteristic patterns
        sequences, labels, config = generate_synthetic_dataset(
            task_type='multiclass',
            num_samples=num_samples,
            num_classes=num_classes,
            seed=seed,
        )
        
        train_data, val_data, test_data = split_dataset(
            sequences, labels, seed=seed
        )
        train_seqs, train_labels = train_data
        val_seqs, val_labels = val_data
        test_seqs, test_labels = test_data
    else:
        raise FileNotFoundError(f"Data not found at {data_dir}")
    
    train_dataset = DNADataset(train_seqs, train_labels, config)
    val_dataset = DNADataset(val_seqs, val_labels, config)
    test_dataset = DNADataset(test_seqs, test_labels, config)
    
    return train_dataset, val_dataset, test_dataset, config


def load_spliceai_dataset(
    data_dir: str = 'data/spliceai',
    use_synthetic: bool = True,
    num_samples: int = 2000,
    seq_length: int = 5000,
    seed: int = 42,
) -> Tuple[DNADataset, DNADataset, DNADataset, DNADatasetConfig]:
    """
    Load SpliceAI splice site prediction dataset.
    
    This dataset predicts splice donor and acceptor sites from DNA sequences.
    Labels are multi-class: 0 = neither, 1 = acceptor, 2 = donor.
    
    Original dataset from Illumina BaseSpace requires manual download.
    Reference: https://github.com/AIRI-Institute/GENA_LM/tree/main/downstream_tasks/SpliceAI
    
    Args:
        data_dir: Directory containing data files.
        use_synthetic: Use synthetic data if real data not available.
        num_samples: Number of synthetic samples.
        seq_length: Sequence length for synthetic data.
        seed: Random seed.
        
    Returns:
        Tuple of (train_dataset, val_dataset, test_dataset, config).
    """
    import gzip
    
    data_path = Path(data_dir)
    
    # Try to load real data
    train_file = data_path / 'train.csv.gz'
    train_csv = data_path / 'train.csv'
    
    if data_path.exists() and (train_file.exists() or train_csv.exists()):
        # Load gzipped or regular CSV files
        def load_spliceai_csv(filepath):
            """Load SpliceAI format CSV (may be gzipped)."""
            if str(filepath).endswith('.gz'):
                df = pd.read_csv(filepath, compression='gzip')
            else:
                df = pd.read_csv(filepath)
            
            # SpliceAI format has 'sequence' and position-wise labels
            # We'll convert to per-sequence classification
            sequences = df['sequence'].tolist()
            
            # Check for acceptor/donor columns or single label
            if 'acceptor' in df.columns and 'donor' in df.columns:
                # Convert to multi-class: 0=neither, 1=acceptor, 2=donor
                labels = []
                for _, row in df.iterrows():
                    if row.get('acceptor', 0) == 1:
                        labels.append(1)
                    elif row.get('donor', 0) == 1:
                        labels.append(2)
                    else:
                        labels.append(0)
            elif 'label' in df.columns:
                labels = df['label'].tolist()
            else:
                # Default: assume no splice site (for testing)
                labels = [0] * len(sequences)
            
            return sequences, labels
        
        if train_file.exists():
            train_seqs, train_labels = load_spliceai_csv(train_file)
            val_seqs, val_labels = load_spliceai_csv(data_path / 'val.csv.gz')
            test_seqs, test_labels = load_spliceai_csv(data_path / 'test.csv.gz')
        else:
            train_seqs, train_labels = load_spliceai_csv(train_csv)
            val_seqs, val_labels = load_spliceai_csv(data_path / 'val.csv')
            test_seqs, test_labels = load_spliceai_csv(data_path / 'test.csv')
        
        config = DNADatasetConfig(
            name="spliceai",
            task_type="multiclass",
            num_classes=3,
            class_names=["neither", "acceptor", "donor"],
            max_seq_length=seq_length,
        )
    elif use_synthetic:
        # Generate synthetic splice site data
        random.seed(seed)
        np.random.seed(seed)
        
        sequences = []
        labels = []
        
        # Splice site consensus sequences
        # Donor: GT (exon|intron boundary)
        # Acceptor: AG (intron|exon boundary)
        donor_motif = "GTAAGT"  # Consensus donor
        acceptor_motif = "CAGGT"  # Consensus acceptor
        
        for _ in range(num_samples):
            # Generate random sequence
            seq = list(''.join(random.choices("ATCG", k=seq_length)))
            
            label_choice = random.choices([0, 1, 2], weights=[0.5, 0.25, 0.25])[0]
            
            if label_choice == 0:
                # Neither - no splice site
                labels.append(0)
            elif label_choice == 1:
                # Acceptor site
                # Insert acceptor motif near the middle
                pos = random.randint(seq_length // 3, 2 * seq_length // 3)
                seq[pos:pos + len(acceptor_motif)] = list(acceptor_motif)
                labels.append(1)
            else:
                # Donor site
                # Insert donor motif near the middle
                pos = random.randint(seq_length // 3, 2 * seq_length // 3)
                seq[pos:pos + len(donor_motif)] = list(donor_motif)
                labels.append(2)
            
            sequences.append(''.join(seq))
        
        config = DNADatasetConfig(
            name="synthetic_spliceai",
            task_type="multiclass",
            num_classes=3,
            class_names=["neither", "acceptor", "donor"],
            max_seq_length=seq_length,
        )
        
        # Split data
        train_data, val_data, test_data = split_dataset(
            sequences, labels, seed=seed
        )
        train_seqs, train_labels = train_data
        val_seqs, val_labels = val_data
        test_seqs, test_labels = test_data
    else:
        raise FileNotFoundError(f"Data not found at {data_dir}")
    
    train_dataset = DNADataset(train_seqs, train_labels, config)
    val_dataset = DNADataset(val_seqs, val_labels, config)
    test_dataset = DNADataset(test_seqs, test_labels, config)
    
    return train_dataset, val_dataset, test_dataset, config


def load_deepsea_dataset(
    data_dir: str = 'data/deepsea',
    use_synthetic: bool = True,
    num_samples: int = 2000,
    seq_length: int = 1000,
    num_targets: int = 919,
    seed: int = 42,
) -> Tuple[DNADataset, DNADataset, DNADataset, DNADatasetConfig]:
    """
    Load DeepSea chromatin profiling dataset.
    
    This dataset predicts 919 chromatin features from 1000bp DNA sequences:
    - DNase I-hypersensitive sites: 125 features
    - Transcription factors: 690 features
    - Histone marks: 104 features
    
    Reference: Zhou & Troyanskaya, Nature Methods 2015
    https://github.com/AIRI-Institute/GENA_LM/tree/main/downstream_tasks/DeepSea
    
    Args:
        data_dir: Directory containing data files.
        use_synthetic: Use synthetic data if real data not available.
        num_samples: Number of synthetic samples.
        seq_length: Sequence length (default 1000bp for DeepSea).
        num_targets: Number of target features (default 919 for full DeepSea).
        seed: Random seed.
        
    Returns:
        Tuple of (train_dataset, val_dataset, test_dataset, config).
    """
    data_path = Path(data_dir)
    
    # Try to load real data
    train_file = data_path / 'train.csv.gz'
    train_csv = data_path / 'train.csv'
    
    if data_path.exists() and (train_file.exists() or train_csv.exists()):
        def load_deepsea_csv(filepath):
            """Load DeepSea format CSV (may be gzipped)."""
            if str(filepath).endswith('.gz'):
                df = pd.read_csv(filepath, compression='gzip')
            else:
                df = pd.read_csv(filepath)
            
            sequences = df['sequence'].tolist()
            
            # All columns except 'sequence' are targets
            target_cols = [c for c in df.columns if c != 'sequence']
            labels = df[target_cols].values.tolist()
            
            return sequences, labels, target_cols
        
        if train_file.exists():
            train_seqs, train_labels, target_names = load_deepsea_csv(train_file)
            val_seqs, val_labels, _ = load_deepsea_csv(data_path / 'valid.csv.gz')
            test_seqs, test_labels, _ = load_deepsea_csv(data_path / 'test.csv.gz')
        else:
            train_seqs, train_labels, target_names = load_deepsea_csv(train_csv)
            val_seqs, val_labels, _ = load_deepsea_csv(data_path / 'valid.csv')
            test_seqs, test_labels, _ = load_deepsea_csv(data_path / 'test.csv')
        
        config = DNADatasetConfig(
            name="deepsea",
            task_type="multilabel",
            num_classes=len(target_names),
            class_names=target_names,
            max_seq_length=seq_length,
        )
    elif use_synthetic:
        # Generate synthetic chromatin data
        random.seed(seed)
        np.random.seed(seed)
        
        sequences = []
        labels = []
        
        # Use a smaller number of targets for synthetic data
        synthetic_targets = min(num_targets, 100)
        
        # Simplified motifs associated with different features
        feature_motifs = [
            "GATA",      # GATA TF
            "CACGTG",    # E-box (bHLH TFs)
            "TGAGTCA",   # AP-1
            "GGGCGG",    # SP1
            "CCAAT",     # CAAT box
            "TATAAA",    # TATA box
            "CTCF",      # CTCF-like
            "AGATAA",    # GATA-like
        ]
        
        for _ in range(num_samples):
            seq = list(''.join(random.choices("ATCG", k=seq_length)))
            label = [0] * synthetic_targets
            
            # Randomly activate some features based on motif presence
            for i in range(synthetic_targets):
                if random.random() < 0.1:  # ~10% positive rate (imbalanced)
                    label[i] = 1
                    # Insert a relevant motif
                    motif = random.choice(feature_motifs)
                    pos = random.randint(0, seq_length - len(motif))
                    seq[pos:pos + len(motif)] = list(motif)
            
            sequences.append(''.join(seq))
            labels.append(label)
        
        config = DNADatasetConfig(
            name="synthetic_deepsea",
            task_type="multilabel",
            num_classes=synthetic_targets,
            class_names=[f"feature_{i}" for i in range(synthetic_targets)],
            max_seq_length=seq_length,
        )
        
        # Split data
        train_data, val_data, test_data = split_dataset(
            sequences, labels, seed=seed, stratify=False
        )
        train_seqs, train_labels = train_data
        val_seqs, val_labels = val_data
        test_seqs, test_labels = test_data
    else:
        raise FileNotFoundError(f"Data not found at {data_dir}")
    
    train_dataset = DNADataset(train_seqs, train_labels, config)
    val_dataset = DNADataset(val_seqs, val_labels, config)
    test_dataset = DNADataset(test_seqs, test_labels, config)
    
    return train_dataset, val_dataset, test_dataset, config


def create_dataloader(
    dataset: DNADataset,
    batch_size: int = 32,
    shuffle: bool = True,
    num_workers: int = 0,
    collate_fn: Optional[callable] = None,
) -> DataLoader:
    """
    Create a DataLoader from a DNADataset with fixed batch size.
    
    For better efficiency, consider using create_token_budget_dataloader()
    which groups sequences by total token count instead of sequence count.
    
    Args:
        dataset: The DNADataset.
        batch_size: Batch size (number of sequences per batch).
        shuffle: Whether to shuffle.
        num_workers: Number of worker processes.
        collate_fn: Custom collate function.
        
    Returns:
        DataLoader instance.
    """
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_fn,
    )


def create_token_budget_dataloader(
    dataset: DNADataset,
    max_tokens: int = 50000,
    shuffle: bool = True,
    sorted_batching: bool = False,
    num_workers: int = 0,
    collate_fn: Optional[callable] = None,
    pin_memory: bool = False,
    seed: int = 42,
) -> DataLoader:
    """
    Create a DataLoader with token-budget batching.
    
    Instead of using a fixed batch size (number of sequences), this creates
    batches by controlling the total number of tokens. This ensures:
    - Consistent computational load per batch
    - Better GPU memory utilization  
    - More stable training dynamics
    
    This implements the token-budget batching approach from the ESME paper.
    
    Args:
        dataset: The DNADataset.
        max_tokens: Maximum number of tokens per batch.
        shuffle: Whether to shuffle data each epoch.
        sorted_batching: Use length-sorted batching for better packing efficiency.
        num_workers: Number of data loading workers.
        collate_fn: Custom collation function.
        pin_memory: Pin memory for faster GPU transfer.
        seed: Random seed for shuffling.
        
    Returns:
        DataLoader configured with token-budget batch sampler.
        
    Example:
        >>> from benchmarks.utils.data_loading import (
        ...     load_promoter_dataset, 
        ...     create_token_budget_dataloader
        ... )
        >>> 
        >>> train_ds, val_ds, test_ds, config = load_promoter_dataset()
        >>> 
        >>> # Create token-budget dataloader
        >>> loader = create_token_budget_dataloader(
        ...     train_ds,
        ...     max_tokens=50000,
        ...     shuffle=True,
        ...     sorted_batching=True  # Better packing efficiency
        ... )
        >>> 
        >>> # Training loop with epoch management
        >>> for epoch in range(num_epochs):
        ...     loader.batch_sampler.set_epoch(epoch)  # For reproducible shuffling
        ...     for batch in loader:
        ...         sequences, labels = batch
        ...         # Process batch
    """
    try:
        from efficient_glm.batching import (
            TokenBudgetBatchSampler,
            SortedTokenBudgetBatchSampler,
        )
    except ImportError:
        raise ImportError(
            "Token-budget batching requires the efficient_glm package. "
            "Make sure efficient_glm.batching is available."
        )
    
    # Length function for DNADataset
    def length_fn(item):
        seq, _ = item
        return len(seq)
    
    # Create appropriate batch sampler
    if sorted_batching:
        batch_sampler = SortedTokenBudgetBatchSampler(
            dataset,
            max_tokens=max_tokens,
            length_fn=length_fn,
            shuffle_megabatches=shuffle,
            seed=seed,
        )
    else:
        batch_sampler = TokenBudgetBatchSampler(
            dataset,
            max_tokens=max_tokens,
            length_fn=length_fn,
            shuffle=shuffle,
            seed=seed,
        )
    
    return DataLoader(
        dataset,
        batch_sampler=batch_sampler,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=pin_memory,
    )


def estimate_max_tokens_for_dataset(
    dataset: DNADataset,
    target_batch_size: int = 32,
    safety_factor: float = 0.9,
) -> int:
    """
    Estimate max_tokens parameter from a dataset and desired batch size.
    
    Useful when migrating from fixed batch size to token-budget batching.
    
    Args:
        dataset: DNADataset to analyze.
        target_batch_size: Desired average number of sequences per batch.
        safety_factor: Reduce budget slightly for length variability (0.0-1.0).
        
    Returns:
        Recommended max_tokens value.
        
    Example:
        >>> train_ds, _, _, _ = load_promoter_dataset()
        >>> max_tokens = estimate_max_tokens_for_dataset(train_ds, target_batch_size=32)
        >>> loader = create_token_budget_dataloader(train_ds, max_tokens=max_tokens)
    """
    # Sample sequence lengths
    if len(dataset) > 1000:
        # Sample for efficiency
        import random
        indices = random.sample(range(len(dataset)), 1000)
        lengths = [len(dataset[i][0]) for i in indices]
    else:
        lengths = [len(dataset[i][0]) for i in range(len(dataset))]
    
    avg_length = sum(lengths) / len(lengths)
    return int(target_batch_size * avg_length * safety_factor)


# =============================================================================
# HuggingFace NT Benchmark Dataset Loading
# =============================================================================

# HuggingFace dataset name for NT benchmarks
HF_NT_BENCHMARK_DATASET = "InstaDeepAI/nucleotide_transformer_downstream_tasks_revised"

# Available tasks in the NT benchmark dataset
NT_BENCHMARK_TASKS = {
    "promoter_all": {
        "seq_length": 300,
        "num_classes": 2,
        "task_type": "binary",
        "description": "Promoter prediction (all promoters)",
        "metric": "f1",
    },
    "promoter_tata": {
        "seq_length": 300,
        "num_classes": 2,
        "task_type": "binary",
        "description": "TATA promoter prediction",
        "metric": "f1",
    },
    "promoter_no_tata": {
        "seq_length": 300,
        "num_classes": 2,
        "task_type": "binary",
        "description": "Non-TATA promoter prediction",
        "metric": "f1",
    },
    "enhancers": {
        "seq_length": 400,
        "num_classes": 2,
        "task_type": "binary",
        "description": "Enhancer element prediction",
        "metric": "f1",
    },
    "enhancers_types": {
        "seq_length": 400,
        "num_classes": 3,
        "task_type": "multiclass",
        "description": "Enhancer type prediction (tissue-specific/invariant/none)",
        "metric": "f1_macro",
    },
    "splice_sites_all": {
        "seq_length": 600,
        "num_classes": 3,
        "task_type": "multiclass",
        "description": "Splice site prediction (donor/acceptor/neither)",
        "metric": "f1_macro",
    },
    "splice_sites_acceptor": {
        "seq_length": 600,
        "num_classes": 2,
        "task_type": "binary",
        "description": "Splice acceptor site prediction",
        "metric": "f1",
    },
    "splice_sites_donor": {
        "seq_length": 600,
        "num_classes": 2,
        "task_type": "binary",
        "description": "Splice donor site prediction",
        "metric": "f1",
    },
    "H2AFZ": {
        "seq_length": 1000,
        "num_classes": 2,
        "task_type": "binary",
        "description": "H2AFZ histone variant prediction",
        "metric": "auroc",
    },
    "H3K27ac": {
        "seq_length": 1000,
        "num_classes": 2,
        "task_type": "binary",
        "description": "H3K27ac histone mark prediction",
        "metric": "auroc",
    },
    "H3K27me3": {
        "seq_length": 1000,
        "num_classes": 2,
        "task_type": "binary",
        "description": "H3K27me3 histone mark prediction",
        "metric": "auroc",
    },
    "H3K36me3": {
        "seq_length": 1000,
        "num_classes": 2,
        "task_type": "binary",
        "description": "H3K36me3 histone mark prediction",
        "metric": "auroc",
    },
    "H3K4me1": {
        "seq_length": 1000,
        "num_classes": 2,
        "task_type": "binary",
        "description": "H3K4me1 histone mark prediction",
        "metric": "auroc",
    },
    "H3K4me2": {
        "seq_length": 1000,
        "num_classes": 2,
        "task_type": "binary",
        "description": "H3K4me2 histone mark prediction",
        "metric": "auroc",
    },
    "H3K4me3": {
        "seq_length": 1000,
        "num_classes": 2,
        "task_type": "binary",
        "description": "H3K4me3 histone mark prediction",
        "metric": "auroc",
    },
    "H3K9ac": {
        "seq_length": 1000,
        "num_classes": 2,
        "task_type": "binary",
        "description": "H3K9ac histone mark prediction",
        "metric": "auroc",
    },
    "H3K9me3": {
        "seq_length": 1000,
        "num_classes": 2,
        "task_type": "binary",
        "description": "H3K9me3 histone mark prediction",
        "metric": "auroc",
    },
    "H4K20me1": {
        "seq_length": 1000,
        "num_classes": 2,
        "task_type": "binary",
        "description": "H4K20me1 histone mark prediction",
        "metric": "auroc",
    },
}


def load_nt_benchmark_dataset(
    task: str,
    split: str = "train",
    cache_dir: Optional[str] = None,
    streaming: bool = False,
) -> Tuple[List[str], List[int]]:
    """
    Load dataset from HuggingFace NT benchmark.
    
    Loads data from InstaDeepAI/nucleotide_transformer_downstream_tasks_revised.
    
    Available tasks:
    - promoter_all, promoter_tata, promoter_no_tata (300bp, binary)
    - enhancers (400bp, binary), enhancers_types (400bp, 3-class)
    - splice_sites_all (600bp, 3-class), splice_sites_acceptor, splice_sites_donor
    - H3K27ac, H3K27me3, H3K36me3, H3K4me1, H3K4me2, H3K4me3, H3K9ac, H3K9me3,
      H4K20me1, H2AFZ (all 1000bp, binary)
    
    Args:
        task: Task name (e.g., "promoter_all", "enhancers", "H3K27ac").
        split: Data split ("train" or "test").
        cache_dir: Optional cache directory for downloaded data.
        streaming: Whether to use streaming mode (for large datasets).
        
    Returns:
        Tuple of (sequences, labels).
        
    Raises:
        ValueError: If task is not valid.
        ImportError: If datasets library is not available.
    """
    if not HF_DATASETS_AVAILABLE:
        raise ImportError(
            "HuggingFace datasets library is required. "
            "Install with: pip install datasets"
        )
    
    if task not in NT_BENCHMARK_TASKS:
        available = ", ".join(NT_BENCHMARK_TASKS.keys())
        raise ValueError(
            f"Unknown task: {task}. "
            f"Available tasks: {available}"
        )
    
    # Load dataset from HuggingFace
    dataset = load_dataset(
        HF_NT_BENCHMARK_DATASET,
        split=split,
        cache_dir=cache_dir,
        streaming=streaming,
    )
    
    # Filter for the specific task
    filtered_dataset = dataset.filter(lambda example: example["task"] == task)
    
    # Extract sequences and labels
    if streaming:
        # For streaming, convert to list
        sequences = []
        labels = []
        for example in filtered_dataset:
            sequences.append(example["sequence"])
            labels.append(example["label"])
    else:
        sequences = filtered_dataset["sequence"]
        labels = filtered_dataset["label"]
    
    return list(sequences), list(labels)


def load_nt_benchmark_dataset_full(
    task: str,
    cache_dir: Optional[str] = None,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> Tuple[DNADataset, DNADataset, DNADataset, DNADatasetConfig]:
    """
    Load NT benchmark dataset with train/val/test splits.
    
    The original dataset only has train and test splits. This function
    creates a validation split from the training data.
    
    Args:
        task: Task name (e.g., "promoter_all", "enhancers", "H3K27ac").
        cache_dir: Optional cache directory for downloaded data.
        val_ratio: Fraction of training data to use for validation.
        seed: Random seed for validation split.
        
    Returns:
        Tuple of (train_dataset, val_dataset, test_dataset, config).
    """
    task_info = NT_BENCHMARK_TASKS.get(task)
    if task_info is None:
        available = ", ".join(NT_BENCHMARK_TASKS.keys())
        raise ValueError(f"Unknown task: {task}. Available: {available}")
    
    # Load train and test splits
    train_seqs, train_labels = load_nt_benchmark_dataset(
        task, split="train", cache_dir=cache_dir
    )
    test_seqs, test_labels = load_nt_benchmark_dataset(
        task, split="test", cache_dir=cache_dir
    )
    
    # Create validation split from training data
    random.seed(seed)
    np.random.seed(seed)
    
    n_train = len(train_seqs)
    n_val = int(n_train * val_ratio)
    
    indices = list(range(n_train))
    random.shuffle(indices)
    
    val_indices = indices[:n_val]
    train_indices = indices[n_val:]
    
    val_seqs = [train_seqs[i] for i in val_indices]
    val_labels = [train_labels[i] for i in val_indices]
    train_seqs = [train_seqs[i] for i in train_indices]
    train_labels = [train_labels[i] for i in train_indices]
    
    # Create config
    config = DNADatasetConfig(
        name=f"nt_benchmark_{task}",
        task_type=task_info["task_type"],
        num_classes=task_info["num_classes"],
        max_seq_length=task_info["seq_length"],
    )
    
    # Create datasets
    train_dataset = DNADataset(train_seqs, train_labels, config)
    val_dataset = DNADataset(val_seqs, val_labels, config)
    test_dataset = DNADataset(test_seqs, test_labels, config)
    
    return train_dataset, val_dataset, test_dataset, config


def get_nt_benchmark_task_info(task: str) -> Dict[str, Any]:
    """
    Get information about an NT benchmark task.
    
    Args:
        task: Task name.
        
    Returns:
        Dictionary with task information.
    """
    if task not in NT_BENCHMARK_TASKS:
        available = ", ".join(NT_BENCHMARK_TASKS.keys())
        raise ValueError(f"Unknown task: {task}. Available: {available}")
    
    return NT_BENCHMARK_TASKS[task].copy()


def list_nt_benchmark_tasks() -> List[str]:
    """
    List available NT benchmark tasks.
    
    Returns:
        List of task names.
    """
    return list(NT_BENCHMARK_TASKS.keys())


# =============================================================================
# Sequence Length Policy (4096 bp Support)
# =============================================================================

def apply_seq_length_policy(
    sequences: List[str],
    target_length: int = 4096,
    policy: str = 'center_pad',
    pad_char: str = 'N',
    log_warnings: bool = True,
) -> List[str]:
    """
    Apply sequence length policy to ensure consistent lengths for benchmarking.
    
    This function implements the sequence length handling policy for downstream
    tasks when extending support to 4096 bp, following the ESM-Efficient methodology.
    
    Policies:
    - 'center_pad': Pad shorter sequences by adding N's symmetrically to both ends.
                    Recommended for preserving sequence context.
    - 'right_pad': Pad on the right side only.
    - 'truncate_center': Truncate longer sequences by removing from center.
    - 'truncate_end': Truncate from the end.
    - 'tile': Repeat sequence to reach target length (for very short sequences).
    
    Args:
        sequences: List of DNA sequences.
        target_length: Target sequence length in nucleotides.
        policy: Sequence length policy to apply.
        pad_char: Character to use for padding (default: 'N').
        log_warnings: Whether to log warnings about truncated/padded sequences.
        
    Returns:
        List of sequences with consistent lengths.
    """
    processed = []
    n_padded = 0
    n_truncated = 0
    n_unchanged = 0
    
    for seq in sequences:
        current_len = len(seq)
        
        if current_len == target_length:
            processed.append(seq)
            n_unchanged += 1
            
        elif current_len < target_length:
            # Sequence needs padding
            n_padded += 1
            pad_needed = target_length - current_len
            
            if policy == 'center_pad':
                # Pad symmetrically on both sides
                left_pad = pad_needed // 2
                right_pad = pad_needed - left_pad
                processed.append(pad_char * left_pad + seq + pad_char * right_pad)
                
            elif policy == 'right_pad':
                processed.append(seq + pad_char * pad_needed)
                
            elif policy == 'tile':
                # Repeat sequence to reach target length
                repeats_needed = (target_length // current_len) + 1
                tiled = (seq * repeats_needed)[:target_length]
                processed.append(tiled)
                
            else:
                # Default to right pad
                processed.append(seq + pad_char * pad_needed)
                
        else:
            # Sequence needs truncation
            n_truncated += 1
            
            if policy in ('center_pad', 'truncate_center'):
                # Truncate from center (keep start and end)
                excess = current_len - target_length
                start = excess // 2
                processed.append(seq[:target_length//2] + seq[-(target_length - target_length//2):])
                
            else:
                # Truncate from end
                processed.append(seq[:target_length])
    
    if log_warnings and (n_padded > 0 or n_truncated > 0):
        import warnings
        warnings.warn(
            f"Sequence length policy '{policy}' applied: "
            f"{n_padded} padded, {n_truncated} truncated, {n_unchanged} unchanged "
            f"(target: {target_length} bp)"
        )
    
    return processed


# =============================================================================
# Collate Functions
# =============================================================================

def make_collate_fn(
    use_nt: bool = False,
    label_dtype: torch.dtype = torch.long,
):
    """
    Create a collate function for DNA sequence datasets.
    
    This is a shared collate function that can be used across all downstream
    tasks. It handles tokenization and batching of sequences with labels.
    
    Args:
        use_nt: Whether to use Nucleotide Transformer tokenization.
        label_dtype: Data type for labels (torch.long for classification,
                    torch.float32 for multilabel/regression).
        
    Returns:
        A collate function that takes a batch of (sequence, label) tuples
        and returns (tokens, attention_mask, labels) tensors.
        
    Example:
        >>> collate_fn = make_collate_fn(use_nt=False, label_dtype=torch.long)
        >>> loader = DataLoader(dataset, collate_fn=collate_fn, batch_size=16)
    """
    # Import tokenizers here to avoid circular imports
    from efficient_glm import tokenize, tokenize_nt
    
    def collate_fn(batch):
        """Collate function for DataLoader."""
        sequences, labels = zip(*batch)
        
        if use_nt:
            tokens, attention_mask = tokenize_nt(list(sequences))
        else:
            tokens, attention_mask = tokenize(list(sequences))
        
        labels = torch.tensor(labels, dtype=label_dtype)
        
        return tokens, attention_mask, labels
    
    return collate_fn


def get_seq_length_stats(sequences: List[str]) -> Dict[str, Any]:
    """
    Get statistics about sequence lengths in a dataset.
    
    Args:
        sequences: List of DNA sequences.
        
    Returns:
        Dictionary with min, max, mean, median, std of sequence lengths.
    """
    lengths = [len(seq) for seq in sequences]
    
    return {
        'count': len(lengths),
        'min': min(lengths),
        'max': max(lengths),
        'mean': float(np.mean(lengths)),
        'median': float(np.median(lengths)),
        'std': float(np.std(lengths)),
        'total_bp': sum(lengths),
    }


def log_seq_length_policy(
    sequences: List[str],
    target_length: int,
    policy: str,
    task_name: str = "unknown",
) -> None:
    """
    Log sequence length policy application for a task.
    
    This provides clear logging about how sequences are being processed,
    following the ESM-Efficient methodology requirement for explicit
    sequence length handling.
    
    Args:
        sequences: List of DNA sequences.
        target_length: Target sequence length.
        policy: Policy being applied.
        task_name: Name of the downstream task.
    """
    stats = get_seq_length_stats(sequences)
    
    print(f"\n{'='*60}")
    print(f"Sequence Length Policy: {task_name}")
    print(f"{'='*60}")
    print(f"Target length: {target_length} bp")
    print(f"Policy: {policy}")
    print(f"Dataset statistics:")
    print(f"  Count: {stats['count']}")
    print(f"  Min length: {stats['min']} bp")
    print(f"  Max length: {stats['max']} bp")
    print(f"  Mean length: {stats['mean']:.1f} bp")
    print(f"  Median length: {stats['median']:.1f} bp")
    
    n_shorter = sum(1 for seq in sequences if len(seq) < target_length)
    n_longer = sum(1 for seq in sequences if len(seq) > target_length)
    n_exact = sum(1 for seq in sequences if len(seq) == target_length)
    
    print(f"  Shorter than target: {n_shorter} ({100*n_shorter/len(sequences):.1f}%)")
    print(f"  Longer than target: {n_longer} ({100*n_longer/len(sequences):.1f}%)")
    print(f"  Exact match: {n_exact} ({100*n_exact/len(sequences):.1f}%)")
    print(f"{'='*60}\n")
