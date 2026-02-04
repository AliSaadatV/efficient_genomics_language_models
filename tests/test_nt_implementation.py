#!/usr/bin/env python3
"""
Tests for NT model implementation correctness.

These tests verify that EfficientNT produces the same outputs as VanillaNT,
which validates that the efficient implementation is correct.
"""

import os
import sys
import pytest
from pathlib import Path

# Note: Install package with `pip install -e .` from repo root

import torch
import numpy as np


# Skip all tests if no GPU
pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="These tests require GPU"
)


class TestNT500MImplementation:
    """Test NT-500M implementation correctness."""
    
    MODEL_NAME = 'InstaDeepAI/nucleotide-transformer-500m-human-ref'
    
    @pytest.fixture(scope='class')
    def models(self):
        """Load both models."""
        from efficient_glm import EfficientNT, VanillaNT
        
        device = 'cuda'
        dtype = torch.bfloat16
        
        vanilla = VanillaNT.from_pretrained(self.MODEL_NAME, device=device, dtype=dtype)
        vanilla.eval()
        
        efficient = EfficientNT.from_pretrained(self.MODEL_NAME, device=device, dtype=dtype)
        efficient.eval()
        
        return vanilla, efficient
    
    @pytest.fixture(scope='class')
    def tokenized_input(self, models):
        """Create tokenized test input."""
        from efficient_glm.tokenization import get_nt_tokenizer
        
        vanilla, _ = models
        device = next(vanilla.parameters()).device
        
        test_seq = "ATCGATCG" * 20  # 160bp
        tokenizer = get_nt_tokenizer(self.MODEL_NAME)
        
        encoded = tokenizer.tokenizer(
            test_seq,
            return_tensors='pt',
            padding=False,
            truncation=True,
            max_length=512
        )
        
        return (
            encoded['input_ids'].to(device),
            encoded['attention_mask'].to(device)
        )
    
    def test_embedding_weights_match(self, models):
        """Embedding weights should be identical."""
        vanilla, efficient = models
        
        v_emb = vanilla.state_dict()['embeddings.weight']
        e_emb = efficient.state_dict()['embeddings.word_embeddings.weight']
        
        assert v_emb.shape == e_emb.shape
        max_diff = (v_emb.float() - e_emb.float()).abs().max().item()
        assert max_diff < 1e-5, f"Embedding max diff: {max_diff}"
    
    def test_layer0_ffn_weights_match(self, models):
        """Layer 0 FFN weights should be identical."""
        vanilla, efficient = models
        
        v_state = vanilla.state_dict()
        e_state = efficient.state_dict()
        
        # Gate projection
        v_gate = v_state['encoder.layer.0.mlp.gate_proj.weight']
        e_gate = e_state['encoder.layer.0.mlp.gate_proj.weight']
        assert v_gate.shape == e_gate.shape, f"Shape mismatch: {v_gate.shape} vs {e_gate.shape}"
        max_diff = (v_gate.float() - e_gate.float()).abs().max().item()
        assert max_diff < 1e-5, f"Gate proj max diff: {max_diff}"
        
        # Up projection
        v_up = v_state['encoder.layer.0.mlp.up_proj.weight']
        e_up = e_state['encoder.layer.0.mlp.up_proj.weight']
        assert v_up.shape == e_up.shape
        max_diff = (v_up.float() - e_up.float()).abs().max().item()
        assert max_diff < 1e-5, f"Up proj max diff: {max_diff}"
        
        # Down projection
        v_down = v_state['encoder.layer.0.mlp.down_proj.weight']
        e_down = e_state['encoder.layer.0.mlp.down_proj.weight']
        assert v_down.shape == e_down.shape
        max_diff = (v_down.float() - e_down.float()).abs().max().item()
        assert max_diff < 1e-5, f"Down proj max diff: {max_diff}"
    
    def test_lm_head_weights_match(self, models):
        """LM head weights should be identical."""
        vanilla, efficient = models
        
        v_state = vanilla.state_dict()
        e_state = efficient.state_dict()
        
        v_dec = v_state['lm_head_decoder.weight']
        e_dec = e_state['lm_head.decoder.weight']
        
        assert v_dec.shape == e_dec.shape
        max_diff = (v_dec.float() - e_dec.float()).abs().max().item()
        assert max_diff < 1e-5, f"LM head decoder max diff: {max_diff}"
    
    def test_logits_match(self, models, tokenized_input):
        """Output logits should match closely."""
        vanilla, efficient = models
        input_ids, attention_mask = tokenized_input
        
        with torch.no_grad():
            v_out = vanilla(input_ids, attention_mask=attention_mask)
            v_logits = v_out.logits
            
            e_logits = efficient(input_ids, attention_mask=attention_mask)
        
        # Check shapes match
        assert v_logits.shape == e_logits.shape
        
        # Check values match (allow tolerance for FlashAttention numerical differences)
        max_diff = (v_logits.float() - e_logits.float()).abs().max().item()
        mean_diff = (v_logits.float() - e_logits.float()).abs().mean().item()
        
        # FlashAttention can have small numerical differences, but should be < 1
        assert max_diff < 1.0, f"Logits max diff too large: {max_diff}"
        assert mean_diff < 0.1, f"Logits mean diff too large: {mean_diff}"
    
    def test_pseudo_perplexity_ratio(self, models, tokenized_input):
        """Pseudo-perplexity ratio should be close to 1."""
        vanilla, efficient = models
        input_ids, attention_mask = tokenized_input
        
        from efficient_glm.tokenization import get_nt_tokenizer
        tokenizer = get_nt_tokenizer(self.MODEL_NAME)
        
        with torch.no_grad():
            v_out = vanilla(input_ids, attention_mask=attention_mask)
            v_logits = v_out.logits
            
            e_logits = efficient(input_ids, attention_mask=attention_mask)
        
        # Compute pseudo-perplexity for both
        def compute_ppl(logits, input_ids, skip_tokens):
            seq_len = input_ids.shape[1]
            log_probs_sum = 0.0
            num_tokens = 0
            
            for i in range(seq_len):
                token_id = input_ids[0, i].item()
                if token_id in skip_tokens:
                    continue
                
                probs = torch.softmax(logits[0, i].float(), dim=-1)
                token_prob = probs[token_id].item()
                
                if token_prob > 0:
                    log_probs_sum += np.log(token_prob)
                    num_tokens += 1
            
            if num_tokens > 0:
                avg_log_prob = log_probs_sum / num_tokens
                return np.exp(-avg_log_prob), num_tokens
            return float('inf'), 0
        
        skip_tokens = {
            tokenizer.tokenizer.cls_token_id,
            tokenizer.tokenizer.sep_token_id,
            tokenizer.tokenizer.pad_token_id,
        }
        
        v_ppl, _ = compute_ppl(v_logits, input_ids, skip_tokens)
        e_ppl, _ = compute_ppl(e_logits, input_ids, skip_tokens)
        
        ratio = e_ppl / v_ppl if v_ppl > 0 else float('inf')
        
        # Ratio should be very close to 1 (within 5%)
        assert 0.95 < ratio < 1.05, f"PPL ratio out of range: {ratio} (vanilla={v_ppl:.2f}, efficient={e_ppl:.2f})"


class TestNT25BImplementation(TestNT500MImplementation):
    """Test NT-2.5B implementation correctness.
    
    Inherits all tests from NT-500M but with different model.
    """
    
    MODEL_NAME = 'InstaDeepAI/nucleotide-transformer-2.5b-multi-species'
    
    @pytest.fixture(scope='class')
    def models(self):
        """Load both models - override for larger model."""
        from efficient_glm import EfficientNT, VanillaNT
        
        device = 'cuda'
        dtype = torch.bfloat16
        
        print(f"\nLoading VanillaNT {self.MODEL_NAME}...")
        vanilla = VanillaNT.from_pretrained(self.MODEL_NAME, device=device, dtype=dtype)
        vanilla.eval()
        
        print(f"Loading EfficientNT {self.MODEL_NAME}...")
        efficient = EfficientNT.from_pretrained(self.MODEL_NAME, device=device, dtype=dtype)
        efficient.eval()
        
        return vanilla, efficient


if __name__ == '__main__':
    pytest.main([__file__, '-v', '-s'])
