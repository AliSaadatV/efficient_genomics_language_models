#!/usr/bin/env python
"""Test figure generation."""
import json
import sys
from pathlib import Path

# Note: Install package with `pip install -e .` from repo root

import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt

from benchmarks.utils.publication_plots import (
    generate_memory_ablation_figures,
    generate_perplexity_figures,
    generate_quantization_metrics_figures,
    generate_inference_scaling_figures
)

def find_path(*candidates):
    """Find first existing path from candidates."""
    for path in candidates:
        if Path(path).exists():
            return Path(path)
    return None

# Test memory ablation
print('Testing memory ablation figures...')
mem_path = find_path(
    'results/training_memory_ablation_bs16_seq1000/memory_ablation.json',  # Standardized
    'results/training_memory_ablation_bs16_seq1000/memory_ablation_results.json',
    'results/training_mem_ablation_bs16_seq1000/memory_ablation_results.json',  # Legacy
)
if mem_path:
    with open(mem_path) as f:
        results = json.load(f)
    paths = generate_memory_ablation_figures(results, mem_path.parent, formats=['png'])
    print(f'  Generated {len(paths)} figure(s)')
else:
    print('  Memory ablation results not found')

# Test perplexity  
print('Testing perplexity figures...')
ppl_path = find_path(
    'results/inference_perplexity_bs16/perplexity.json',  # Standardized
    'results/inference_perplexity_bs16/perplexity_benchmark_results.json',  # Legacy
)
if ppl_path:
    with open(ppl_path) as f:
        results = json.load(f)
    paths = generate_perplexity_figures(results, ppl_path.parent, formats=['png'])
    print(f'  Generated {len(paths)} figure(s)')
else:
    print('  Perplexity results not found')

# Test quantization
print('Testing quantization figures...')
quant_path = find_path(
    'results/inference_quantization_bs16/quantization.json',  # Standardized
    'results/inference_quantization_bs16/quantization_metrics_results.json',  # Legacy
)
if quant_path:
    with open(quant_path) as f:
        results = json.load(f)
    paths = generate_quantization_metrics_figures(results, quant_path.parent, formats=['png'])
    print(f'  Generated {len(paths)} figure(s)')
else:
    print('  Quantization results not found')

# Test inference scaling
print('Testing inference scaling figures...')
inf_path = find_path(
    'results/inference_throughput_bs16_seq256-2048',  # Standardized
    'results/inference_speed_memory_bs16_seq256-2048',  # Legacy
)
if inf_path:
    paths = generate_inference_scaling_figures(inf_path, inf_path, formats=['png'])
    print(f'  Generated {len(paths)} figure(s)')
else:
    print('  Inference results not found')

print('\nAll figure generation tests completed!')
