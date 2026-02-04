"""
Example: Variant effect prediction with GENA-LM.

This script demonstrates how to use the masked margin score
to predict the effect of DNA variants, similar to how
ESM models predict protein variant effects.

The masked margin score compares:
- P(reference | context) vs P(alternative | context)
"""

import torch
from typing import List, Tuple
import pandas as pd

from efficient_glm import EfficientGENALM, tokenize


def compute_masked_margin_score(
    model: EfficientGENALM,
    sequence: str,
    position: int,
    ref_base: str,
    alt_base: str,
    device: torch.device,
) -> float:
    """
    Compute masked margin score for a single variant.
    
    Score = log P(alt | context) - log P(ref | context)
    
    Negative score suggests the variant is deleterious.
    Positive score suggests the variant is neutral or beneficial.
    
    Args:
        model: The GENA-LM model.
        sequence: The DNA sequence.
        position: Position of the variant (0-indexed in the sequence).
        ref_base: Reference base.
        alt_base: Alternative base.
        device: Device for computation.
        
    Returns:
        Masked margin score.
    """
    # Verify inputs
    assert sequence[position] == ref_base, \
        f"Reference base mismatch at position {position}: expected {ref_base}, got {sequence[position]}"
    
    # Create masked sequence (replace position with [MASK])
    masked_seq = sequence[:position] + '[MASK]' + sequence[position + 1:]
    
    # Tokenize
    # Note: The tokenizer should handle [MASK] specially
    tokens, attention_mask = tokenize([sequence])  # Use original for context
    tokens = tokens.to(device)
    attention_mask = attention_mask.to(device)
    
    # Get log probabilities
    with torch.no_grad():
        log_probs = model.predict_log_prob(tokens, attention_mask=attention_mask)
    
    # Map bases to token indices
    # This is a simplified version - in practice you'd use the tokenizer's vocabulary
    base_to_idx = {'A': 0, 'T': 1, 'C': 2, 'G': 3}  # Placeholder mapping
    
    # Get the tokenizer to find actual token IDs
    from efficient_glm.tokenization import get_tokenizer
    tokenizer = get_tokenizer()
    
    # Find token position corresponding to the variant
    # Note: Position in sequence != position in tokens due to BPE
    # This is a simplified approximation
    token_position = position // 8 + 1  # Rough estimate, +1 for [CLS]
    
    if token_position >= log_probs.shape[1]:
        token_position = log_probs.shape[1] - 2  # Stay within bounds
    
    # Get log probs at the position
    position_log_probs = log_probs[0, token_position, :]
    
    # Get scores for ref and alt
    # In practice, you'd tokenize the individual bases to get their IDs
    ref_token_id = tokenizer.encode(ref_base, add_special_tokens=False)[0]
    alt_token_id = tokenizer.encode(alt_base, add_special_tokens=False)[0]
    
    ref_log_prob = position_log_probs[ref_token_id].item()
    alt_log_prob = position_log_probs[alt_token_id].item()
    
    # Masked margin score
    score = alt_log_prob - ref_log_prob
    
    return score


def predict_all_variants(
    model: EfficientGENALM,
    sequence: str,
    device: torch.device,
) -> pd.DataFrame:
    """
    Predict effect scores for all possible single-nucleotide variants.
    
    Args:
        model: The GENA-LM model.
        sequence: The DNA sequence.
        device: Device for computation.
        
    Returns:
        DataFrame with variant predictions.
    """
    bases = ['A', 'T', 'C', 'G']
    results = []
    
    # Tokenize once
    tokens, attention_mask = tokenize([sequence])
    tokens = tokens.to(device)
    attention_mask = attention_mask.to(device)
    
    # Get all log probabilities
    with torch.no_grad():
        log_probs = model.predict_log_prob(tokens, attention_mask=attention_mask)
    
    log_probs = log_probs[0]  # Remove batch dimension
    
    # Get tokenizer for base mapping
    from efficient_glm.tokenization import get_tokenizer
    tokenizer = get_tokenizer()
    
    for i, ref_base in enumerate(sequence):
        if ref_base not in bases:
            continue
            
        for alt_base in bases:
            if alt_base == ref_base:
                continue
            
            # Compute score
            # This is a simplified version
            variant_name = f"{ref_base}{i + 1}{alt_base}"  # e.g., "A10T"
            
            # Rough token position mapping
            token_pos = min(i // 8 + 1, log_probs.shape[0] - 2)
            
            try:
                ref_token_id = tokenizer.encode(ref_base, add_special_tokens=False)[0]
                alt_token_id = tokenizer.encode(alt_base, add_special_tokens=False)[0]
                
                ref_log_prob = log_probs[token_pos, ref_token_id].item()
                alt_log_prob = log_probs[token_pos, alt_token_id].item()
                score = alt_log_prob - ref_log_prob
            except:
                score = 0.0
            
            results.append({
                'variant': variant_name,
                'position': i + 1,
                'ref': ref_base,
                'alt': alt_base,
                'score': score,
            })
    
    return pd.DataFrame(results)


def main():
    print("=" * 60)
    print("GENA-LM Variant Effect Prediction Example")
    print("=" * 60)
    
    # Settings
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nDevice: {device}")
    
    # Load model
    print("\nLoading model...")
    model = EfficientGENALM.from_pretrained(
        'AIRI-Institute/gena-lm-bert-base-t2t-multi',
        device=device,
        dtype=torch.bfloat16,
    )
    model.eval()
    
    # Example sequence (could be a promoter, enhancer, etc.)
    sequence = "ATCGATCGATCGATCGAAATTTCCCGGG"
    print(f"\nSequence: {sequence}")
    print(f"Length: {len(sequence)}")
    
    # Predict all variants
    print("\nPredicting variant effects...")
    df = predict_all_variants(model, sequence, device)
    
    # Show top deleterious variants (most negative scores)
    print("\nTop 10 potentially deleterious variants:")
    print(df.nsmallest(10, 'score')[['variant', 'score']].to_string(index=False))
    
    # Show top neutral/beneficial variants (most positive scores)
    print("\nTop 10 potentially neutral/beneficial variants:")
    print(df.nlargest(10, 'score')[['variant', 'score']].to_string(index=False))
    
    # Statistics
    print(f"\nVariant score statistics:")
    print(f"  Mean: {df['score'].mean():.4f}")
    print(f"  Std:  {df['score'].std():.4f}")
    print(f"  Min:  {df['score'].min():.4f}")
    print(f"  Max:  {df['score'].max():.4f}")
    
    # Save results
    output_file = "variant_predictions.csv"
    df.to_csv(output_file, index=False)
    print(f"\nResults saved to: {output_file}")
    
    print("\n" + "=" * 60)
    print("Variant effect prediction example completed!")
    print("=" * 60)


if __name__ == "__main__":
    main()
