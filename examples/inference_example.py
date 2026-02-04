"""
Example: Efficient inference with GENA-LM.

This script demonstrates:
1. Loading the model with different configurations
2. Efficient tokenization without padding (Partition-Attention)
3. Getting embeddings and log probabilities
4. Comparing memory usage
"""

import torch
import time
from typing import List

# Import efficient GENA-LM
from efficient_glm import EfficientGENALM, tokenize, tokenize_unpad


def basic_inference_example():
    """Basic inference with standard tokenization."""
    print("=" * 60)
    print("Example 1: Basic Inference")
    print("=" * 60)
    
    # Load model
    print("\nLoading model...")
    model = EfficientGENALM.from_pretrained(
        'AIRI-Institute/gena-lm-bert-base-t2t-multi',
        device='cuda' if torch.cuda.is_available() else 'cpu',
        dtype=torch.bfloat16,
    )
    model.eval()
    
    device = next(model.parameters()).device
    print(f"Model loaded on: {device}")
    print(f"Total parameters: {model.total_parameters():,}")
    
    # Sample DNA sequences
    sequences = [
        "ATCGATCGATCGATCGATCGATCG",
        "GCTAGCTAGCTAGCTAGCTA",
        "AAAAGGGGCCCCTTTT",
    ]
    
    # Tokenize with padding
    tokens, attention_mask = tokenize(sequences)
    tokens = tokens.to(device)
    attention_mask = attention_mask.to(device)
    
    print(f"\nTokenized {len(sequences)} sequences")
    print(f"Token shape: {tokens.shape}")
    
    # Get embeddings
    with torch.no_grad():
        embeddings = model.forward_representation(
            tokens,
            attention_mask=attention_mask,
        )
    
    print(f"Embedding shape: {embeddings.shape}")
    print(f"Embedding dtype: {embeddings.dtype}")
    
    # Get log probabilities
    with torch.no_grad():
        log_probs = model.predict_log_prob(
            tokens,
            attention_mask=attention_mask,
        )
    
    print(f"Log prob shape: {log_probs.shape}")
    
    return model


def efficient_inference_example(model=None):
    """Efficient inference with Partition-Attention (no padding)."""
    print("\n" + "=" * 60)
    print("Example 2: Efficient Inference (Partition-Attention)")
    print("=" * 60)
    
    if model is None:
        model = EfficientGENALM.from_pretrained(
            'AIRI-Institute/gena-lm-bert-base-t2t-multi',
            device='cuda' if torch.cuda.is_available() else 'cpu',
            dtype=torch.bfloat16,
        )
        model.eval()
    
    device = next(model.parameters()).device
    
    # Sample DNA sequences of varying lengths
    sequences = [
        "ATCGATCGATCGATCGATCGATCG" * 10,  # Long sequence
        "GCTAGCTA",  # Short sequence
        "AAAAGGGGCCCCTTTT" * 5,  # Medium sequence
    ]
    
    print(f"\nSequence lengths: {[len(s) for s in sequences]}")
    
    # Tokenize WITHOUT padding (efficient!)
    tokens, cu_seqlens, max_seqlen = tokenize_unpad(sequences)
    tokens = tokens.to(device)
    cu_seqlens = cu_seqlens.to(device)
    
    print(f"Total tokens (no padding): {len(tokens)}")
    print(f"Cumulative sequence lengths: {cu_seqlens.tolist()}")
    print(f"Max sequence length: {max_seqlen}")
    
    # Get embeddings
    with torch.no_grad():
        embeddings = model.forward_representation(
            tokens,
            pad_args=(cu_seqlens, max_seqlen),
        )
    
    print(f"Embedding shape: {embeddings.shape}")
    
    # Get log probabilities
    with torch.no_grad():
        log_probs = model.predict_log_prob(
            tokens,
            pad_args=(cu_seqlens, max_seqlen),
        )
    
    print(f"Log prob shape: {log_probs.shape}")
    
    return model


def quantization_example():
    """Load model with 4-bit quantization."""
    print("\n" + "=" * 60)
    print("Example 3: 4-bit Quantization")
    print("=" * 60)
    
    if not torch.cuda.is_available():
        print("CUDA not available, skipping quantization example")
        return None
    
    print("\nLoading model with 4-bit quantization...")
    
    try:
        model = EfficientGENALM.from_pretrained(
            'AIRI-Institute/gena-lm-bert-base-t2t-multi',
            quantization='4bit',
            device='cuda',
        )
        model.eval()
        
        # Check memory usage
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            memory_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
            print(f"GPU memory used: {memory_gb:.2f} GB")
        
        # Test inference
        sequences = ["ATCGATCGATCG"]
        tokens, cu_seqlens, max_seqlen = tokenize_unpad(sequences)
        tokens = tokens.to('cuda')
        cu_seqlens = cu_seqlens.to('cuda')
        
        with torch.no_grad():
            log_probs = model.predict_log_prob(
                tokens,
                pad_args=(cu_seqlens, max_seqlen),
            )
        
        print(f"Inference successful! Output shape: {log_probs.shape}")
        
        return model
        
    except ImportError as e:
        print(f"bitsandbytes not installed: {e}")
        print("Install with: pip install bitsandbytes")
        return None


def benchmark_speed(model, num_sequences: int = 100, seq_length: int = 200):
    """Benchmark inference speed."""
    print("\n" + "=" * 60)
    print("Example 4: Speed Benchmark")
    print("=" * 60)
    
    device = next(model.parameters()).device
    
    # Generate random sequences
    import random
    bases = "ATCG"
    sequences = [
        ''.join(random.choices(bases, k=seq_length))
        for _ in range(num_sequences)
    ]
    
    print(f"\nBenchmarking with {num_sequences} sequences of length {seq_length}")
    
    # Benchmark unpadded (Partition-Attention)
    tokens, cu_seqlens, max_seqlen = tokenize_unpad(sequences)
    tokens = tokens.to(device)
    cu_seqlens = cu_seqlens.to(device)
    
    # Warmup
    with torch.no_grad():
        _ = model.forward_representation(tokens, pad_args=(cu_seqlens, max_seqlen))
    
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    
    # Timed run
    start = time.perf_counter()
    with torch.no_grad():
        for _ in range(10):
            _ = model.forward_representation(tokens, pad_args=(cu_seqlens, max_seqlen))
    
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    
    elapsed = time.perf_counter() - start
    throughput = (num_sequences * 10) / elapsed
    
    print(f"Partition-Attention throughput: {throughput:.1f} sequences/second")
    print(f"Average time per sequence: {1000/throughput:.2f} ms")


def main():
    """Run all examples."""
    print("Efficient GENA-LM Examples")
    print("=" * 60)
    
    # Example 1: Basic inference
    model = basic_inference_example()
    
    # Example 2: Efficient inference with Partition-Attention
    efficient_inference_example(model)
    
    # Example 3: Quantization (if CUDA available)
    quantization_example()
    
    # Example 4: Speed benchmark
    if model is not None:
        benchmark_speed(model)
    
    print("\n" + "=" * 60)
    print("All examples completed!")
    print("=" * 60)


if __name__ == "__main__":
    main()
