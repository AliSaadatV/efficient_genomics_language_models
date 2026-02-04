# Efficient Genomics Language Models

Efficient inference and fine-tuning for DNA language models (GENA-LM and Nucleotide Transformer).

## Features

- **FlashAttention** - O(n) memory attention for long sequences
- **Partition-Attention** - Efficient handling of variable-length sequences without padding overhead
- **Token-Budget Batching** - Consistent computational load across batches
- **LoRA Adapters** - Parameter-efficient fine-tuning (typically <1% trainable parameters)
- **Quantization** - 4-bit/8-bit/16-bit precision for memory reduction (up to 8x)
- **Activation Checkpointing** - Trade compute for memory during training
- **DeepSpeed ZeRO** - Distributed training with CPU offload support
- **Multiple Pooling Strategies** - CLS, Mean, Attention, Max, Weighted Layer pooling

## Supported Models

| Alias | HuggingFace Model | Parameters | Type |
|-------|-------------------|------------|------|
| `genalm-110m` | AIRI-Institute/gena-lm-bert-base-t2t-multi | 110M | GENA-LM |
| `genalm-336m` | AIRI-Institute/gena-lm-bert-large-t2t | 336M | GENA-LM |
| `nt-500m` | InstaDeepAI/nucleotide-transformer-500m-human-ref | 500M | Nucleotide Transformer |
| `nt-2.5b` | InstaDeepAI/nucleotide-transformer-2.5b-multi-species | 2.5B | Nucleotide Transformer |

## Installation

### Using Conda (Recommended)

```bash
# Create environment from yaml
conda env create -f environment.yml
conda activate efficient_glm

# Install flash-attn (requires CUDA)
pip install flash-attn --no-build-isolation

# Install the package in development mode
pip install -e .
```

### Using pip

```bash
# Create a virtual environment
python -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Install flash-attn (requires CUDA and compatible GPU)
pip install flash-attn --no-build-isolation

# Install the package
pip install -e .
```

**Note**: FlashAttention requires a CUDA-capable GPU (compute capability >= 7.0, e.g., V100, A100, H100).

## Quick Start

### Efficient Inference

```python
import torch
from efficient_glm import EfficientGENALM, tokenize_unpad

# Load model with FlashAttention
model = EfficientGENALM.from_pretrained(
    'AIRI-Institute/gena-lm-bert-base-t2t-multi',
    device='cuda',
    dtype=torch.bfloat16,
)
model.eval()

# DNA sequences
sequences = [
    "ATCGATCGATCGATCGATCGATCG" * 10,
    "GCTAGCTA",
    "AAAAGGGGCCCCTTTT" * 5,
]

# Tokenize without padding (Partition-Attention)
tokens, cu_seqlens, max_seqlen = tokenize_unpad(sequences)
tokens = tokens.to('cuda')
cu_seqlens = cu_seqlens.to('cuda')

# Get embeddings
with torch.no_grad():
    embeddings = model.forward_representation(
        tokens,
        pad_args=(cu_seqlens, max_seqlen),
    )

print(f"Embedding shape: {embeddings.shape}")
```

### Quantized Inference (4-bit)

```python
from efficient_glm import EfficientGENALM, tokenize_unpad

# Load with 4-bit quantization (8x memory reduction)
model = EfficientGENALM.from_pretrained(
    'AIRI-Institute/gena-lm-bert-base-t2t-multi',
    quantization='4bit',
    device='cuda',
)

sequences = ["ATCGATCGATCG"]
tokens, cu_seqlens, max_seqlen = tokenize_unpad(sequences)
tokens = tokens.to('cuda')
cu_seqlens = cu_seqlens.to('cuda')

with torch.no_grad():
    log_probs = model.predict_log_prob(
        tokens,
        pad_args=(cu_seqlens, max_seqlen),
    )
```

### Fine-tuning with LoRA

```python
import torch
from efficient_glm import EfficientGENALM, tokenize

# Load model
model = EfficientGENALM.from_pretrained(
    'AIRI-Institute/gena-lm-bert-base-t2t-multi',
    device='cuda',
    dtype=torch.float32,
    checkpointing=True,  # Enable gradient checkpointing
)

# Add LoRA adapters (only ~0.5% parameters trainable)
model.add_lora(
    rank=16,
    alpha=16,
    layers=('query', 'key', 'value'),
)

print(f"Total parameters: {model.total_parameters():,}")
print(f"Trainable parameters: {model.trainable_parameters():,}")

# Add classification head
model.add_classification_head(num_classes=2, pooling='cls')

# Training loop...
# After training, save LoRA weights
model.save_lora('my_lora_weights.safetensors')
```

### Nucleotide Transformer

```python
from efficient_glm import EfficientNT, tokenize_nt_unpad

# Load Nucleotide Transformer
model = EfficientNT.from_pretrained(
    'InstaDeepAI/nucleotide-transformer-500m-human-ref',
    device='cuda',
    dtype=torch.bfloat16,
)

sequences = ["ATCGATCG" * 100]
tokens, cu_seqlens, max_seqlen = tokenize_nt_unpad(sequences)

with torch.no_grad():
    embeddings = model.forward_representation(
        tokens.to('cuda'),
        pad_args=(cu_seqlens.to('cuda'), max_seqlen),
    )
```

## Benchmarks

The package includes comprehensive benchmarks comparing the efficient implementation against vanilla HuggingFace models. The 5 main benchmarks are:

### 1. Perplexity Validation

Validates that the efficient implementation preserves model behavior by comparing pseudo-perplexity between original and efficient implementations.

```bash
python -m benchmarks.run_all_experiments \
    --benchmark perplexity \
    --models genalm-110m genalm-336m nt-500m nt-2.5b \
    --output-dir results/inference_perplexity_bs16 \
    --device cuda
```

**Success criteria**: Correlation > 0.999 AND relative MAE < 1%

### 2. Throughput Benchmark

Measures inference speed (sequences/second) and peak memory usage across different sequence lengths.

```bash
python -m benchmarks.run_all_experiments \
    --inference \
    --models genalm-110m genalm-336m nt-500m nt-2.5b \
    --output-dir results/inference_throughput_bs16_seq256-2048 \
    --device cuda
```

**Outputs**: Speed scaling plots, memory usage, latency comparison

### 3. Memory Ablation Study

Compares training memory with progressive optimizations: Baseline -> +FlashAttention -> +Checkpointing -> +DeepSpeed ZeRO.

```bash
python -m benchmarks.run_all_experiments \
    --benchmark memory_ablation \
    --include-zero \
    --batch-size 16 \
    --models genalm-110m genalm-336m nt-500m nt-2.5b \
    --output-dir results/training_memory_ablation_bs16_seq1000 \
    --device cuda
```

**Outputs**: Memory ablation plots showing reduction at each optimization stage

### 4. Efficiency Comparison

Compares baseline HuggingFace vs efficient implementation on downstream tasks (promoter, enhancer prediction).

```bash
python -m benchmarks.run_all_experiments \
    --benchmark efficiency_comparison \
    --models genalm-110m genalm-336m nt-500m nt-2.5b \
    --output-dir results/finetuning_comparison_bs16 \
    --device cuda
```

**Outputs**: F1 score comparison, training speedup, memory reduction, parameter reduction

### 5. Quantization Embedding Analysis

Analyzes embedding quality under quantization by measuring cosine similarity between full precision and quantized embeddings.

```bash
python -m benchmarks.run_all_experiments \
    --inference \
    --quantization \
    --models genalm-110m genalm-336m nt-500m nt-2.5b \
    --output-dir results/inference_quantization_embedding_bs16 \
    --device cuda
```

**Outputs**: Embedding correlation analysis, memory-accuracy tradeoffs

### Running All Main Benchmarks

Use the SLURM submission script to run all main benchmarks:

```bash
./scripts/submit_all_benchmarks.sh --email your.email@example.com
```

Or run specific benchmark modes:

```bash
# Inference benchmarks only
./scripts/submit_all_benchmarks.sh --email your.email@example.com inference

# Training benchmarks only
./scripts/submit_all_benchmarks.sh --email your.email@example.com training

# Specific benchmarks
./scripts/submit_all_benchmarks.sh --email your.email@example.com perplexity memory_ablation
```

### Generating Figures

After benchmarks complete, regenerate publication figures:

```bash
python scripts/regenerate_figures.py --results-dir results/
```

## Project Structure

```
efficient_glm/
├── efficient_glm/           # Main package
│   ├── __init__.py          # Public API exports
│   ├── model.py             # EfficientGENALM implementation
│   ├── nt_model.py          # EfficientNT (Nucleotide Transformer)
│   ├── attention.py         # FlashAttention encoder
│   ├── lora.py              # LoRA adapter implementation
│   ├── pooling.py           # Pooling strategies (CLS, Mean, Attention)
│   ├── batching.py          # Token-budget batch sampler
│   ├── quantization.py      # 4-bit/8-bit quantization
│   ├── tokenization.py      # DNA tokenizers
│   ├── training.py          # DeepSpeed training utilities
│   ├── baseline.py          # Vanilla HuggingFace wrappers
│   ├── registry.py          # Model and dataset registries
│   └── utils.py             # Common utilities
├── benchmarks/              # Benchmark suite
│   ├── run_all_experiments.py  # Main benchmark runner
│   ├── generate_figures.py     # Publication figure generation
│   ├── inference/           # Inference benchmarks
│   │   ├── perplexity_benchmark.py
│   │   ├── speed_benchmark.py
│   │   ├── memory_benchmark.py
│   │   ├── memory_ablation.py
│   │   └── quantization_benchmark.py
│   ├── downstream/          # Downstream task benchmarks
│   │   ├── baseline_comparison.py
│   │   ├── promoter_prediction.py
│   │   ├── enhancer_prediction.py
│   │   └── ...
│   └── utils/               # Benchmark utilities
│       ├── visualization.py
│       ├── publication_plots.py
│       └── ...
├── configs/                 # Configuration files
│   ├── deepspeed_zero2.json
│   └── benchmark_defaults.py
├── examples/                # Usage examples
│   ├── inference_example.py
│   ├── finetuning_example.py
│   └── variant_effect_prediction.py
├── scripts/                 # Utility scripts
│   ├── submit_all_benchmarks.sh  # SLURM job submission
│   ├── regenerate_figures.py     # Figure regeneration
│   └── download_data.py
├── tests/                   # Unit tests
├── results/                 # Benchmark outputs (generated)
├── environment.yml          # Conda environment
├── requirements.txt         # pip dependencies
└── setup.py                 # Package installation
```

## Running on SLURM (HPC Clusters)

The `scripts/submit_all_benchmarks.sh` script handles SLURM job submission with configurable resources:

```bash
# Default settings
./scripts/submit_all_benchmarks.sh --email user@example.com

# Custom resources
./scripts/submit_all_benchmarks.sh \
    --email user@example.com \
    --time 24:00:00 \
    --mem 120G \
    --partition h100 \
    --gpus 1 \
    --conda-env efficient_glm

# Dry run (preview without submitting)
./scripts/submit_all_benchmarks.sh --dry-run --email user@example.com

# List available benchmarks
./scripts/submit_all_benchmarks.sh --list
```

### Default SLURM Configuration

| Parameter | Default |
|-----------|---------|
| Time | 12:00:00 |
| Memory | 120G |
| CPUs | 24 |
| GPUs | 1 |
| Partition | h100 |
| Conda env | efficient_glm |

### Job Monitoring

```bash
# Check job status
squeue -u $USER

# View job logs
ls -la log/

# Cancel all jobs
scancel -u $USER
```

## Precision Hierarchy

The package supports multiple precision levels:

| Precision | Memory vs FP32 | Use Case |
|-----------|----------------|----------|
| FP32 | 1x (baseline) | Correctness validation |
| BF16 | 2x reduction | Default efficient mode |
| FP16 | 2x reduction | Alternative 16-bit |
| 8-bit | 4x reduction | Memory-constrained inference |
| 4-bit | 8x reduction | Maximum memory savings |

## API Reference

### Model Classes

- `EfficientGENALM` - Efficient GENA-LM with FlashAttention
- `EfficientNT` - Efficient Nucleotide Transformer
- `VanillaGENALM` - Standard PyTorch GENA-LM (for benchmarking)
- `VanillaNT` - Standard PyTorch NT (for benchmarking)

### Tokenization

- `tokenize(sequences)` - Tokenize with padding (returns tokens, attention_mask)
- `tokenize_unpad(sequences)` - Tokenize without padding (returns tokens, cu_seqlens, max_seqlen)
- `tokenize_nt(sequences)` - NT tokenization with padding
- `tokenize_nt_unpad(sequences)` - NT tokenization without padding

### LoRA Functions

- `add_lora_to_model(model, rank, alpha)` - Add LoRA adapters
- `mark_only_lora_as_trainable(model)` - Freeze non-LoRA parameters
- `save_lora(model, path)` - Save LoRA weights
- `load_lora(model, path)` - Load LoRA weights

### Pooling

- `CLSPooling` - [CLS] token pooling
- `MeanPooling` - Mean of all token embeddings
- `AttentionPooling` - Learned attention weights
- `MaxPooling` - Max pooling over sequence
- `get_pooling(name, hidden_size)` - Factory function

## License

MIT License

## Acknowledgement

Some ideas and code were inspired and adapted from [this paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC12481099/) and [this github repository](https://github.com/uci-cbcl/esm-efficient).