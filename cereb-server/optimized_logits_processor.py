#!/usr/bin/env python3

import torch
import numpy as np
from typing import Set
import time


class OptimizedVocabularyLogitsProcessor:
    """Optimized logits processor using pure tensor operations."""
    
    def __init__(self, tokenizer, initial_vocab: Set[str], model_vocab_size: int = None):
        self.tokenizer = tokenizer
        # Use actual model vocabulary size if provided, otherwise use tokenizer size
        self.vocab_size = model_vocab_size if model_vocab_size else len(tokenizer)
        
        # Pre-compute all token strings once
        print(f"Building token cache for {self.vocab_size} tokens...")
        start = time.time()
        self.token_strings = self._build_token_strings()
        print(f"Token cache built in {time.time() - start:.2f}s")
        
        # Cache for vocabulary masks
        self._vocab_cache = {}
        self._current_vocab_key = None
        
        # Initialize vocabulary
        self._update_vocabulary(initial_vocab)
        
    def _build_token_strings(self):
        """Pre-decode all tokens into strings."""
        token_strings = []
        batch_size = 1000
        
        for i in range(0, self.vocab_size, batch_size):
            batch_end = min(i + batch_size, self.vocab_size)
            batch_ids = [[j] for j in range(i, batch_end)]
            
            try:
                # Batch decode
                batch_strings = self.tokenizer.batch_decode(batch_ids, skip_special_tokens=False)
                token_strings.extend(batch_strings)
            except:
                # Fallback
                for j in range(i, batch_end):
                    try:
                        token_strings.append(self.tokenizer.decode([j], skip_special_tokens=False))
                    except:
                        token_strings.append("")
                        
        return token_strings
    
    def _update_vocabulary(self, vocab: Set[str]):
        """Update vocabulary and pre-compute mask tensor."""
        # Get all allowed characters
        allowed_chars = set()
        for word in vocab:
            allowed_chars.update(word)
            
        # Add punctuation
        punct_chars = '，。！？、；：""''（）《》【】…—·〈〉『』「」〔〕〖〗〘〙〚〛￥§№☆★○●◎◇◆□■△▲※→←↑↓〓＃＆＠＼＾＿￣―♂♀ \n\t\r'
        allowed_chars.update(punct_chars)
        
        # Pre-compute mask for all tokens
        print(f"Computing mask for {len(vocab)} words...")
        start = time.time()
        
        # Create boolean mask tensor
        self.allowed_mask = torch.zeros(self.vocab_size, dtype=torch.bool)
        
        # Vectorized check for each token
        for i, token_str in enumerate(self.token_strings):
            if token_str and all(char in allowed_chars for char in token_str):
                self.allowed_mask[i] = True
                
        # Pre-compute penalty mask (inverted)
        self.penalty_mask = ~self.allowed_mask
        
        # Move to GPU if available
        if torch.cuda.is_available():
            self.penalty_mask = self.penalty_mask.cuda()
            
        print(f"Mask computed in {time.time() - start:.2f}s")
        print(f"Allowed tokens: {self.allowed_mask.sum().item()}/{self.vocab_size}")
        
    def update_vocabulary(self, new_vocab: Set[str]):
        """Update vocabulary with new word set."""
        self._update_vocabulary(new_vocab)
        
    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        """Apply vocabulary constraints using pre-computed mask."""
        # Ensure mask is on same device as scores
        if self.penalty_mask.device != scores.device:
            self.penalty_mask = self.penalty_mask.to(scores.device)
            
        # Apply penalty using pre-computed mask
        # Use boolean indexing which handles the shape correctly
        scores[..., self.penalty_mask] = -1e10
        
        return scores


class FastDynamicChineseGenerator:
    """Optimized generator using tensor operations."""
    
    def __init__(self, model, tokenizer, initial_vocab: Set[str]):
        self.model = model
        self.tokenizer = tokenizer
        self.vocab = initial_vocab.copy()
        
        # Get actual model vocabulary size from config
        model_vocab_size = getattr(model.config, 'vocab_size', len(tokenizer))
        
        # Use optimized processor with correct vocab size
        self.logits_processor = OptimizedVocabularyLogitsProcessor(
            tokenizer, initial_vocab, model_vocab_size
        )
        
    def update_vocabulary(self, new_vocab: Set[str]):
        """Update vocabulary."""
        self.vocab = new_vocab.copy()
        self.logits_processor.update_vocabulary(new_vocab)
        
    def generate(self, prompt: str, **kwargs) -> str:
        """Generate text with vocabulary constraints."""
        inputs = self.tokenizer(prompt, return_tensors="pt")
        
        # Move to model device
        device = next(self.model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        # Generation parameters
        gen_kwargs = {
            'max_new_tokens': kwargs.get('max_new_tokens', 100),
            'temperature': kwargs.get('temperature', 0.8),
            'top_p': kwargs.get('top_p', 0.9),
            'do_sample': True,
            'logits_processor': [self.logits_processor],
            'pad_token_id': self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
        }
        
        # Generate
        with torch.no_grad():
            outputs = self.model.generate(**inputs, **gen_kwargs)
            
        # Decode
        generated = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Remove prompt
        if generated.startswith(prompt):
            generated = generated[len(prompt):].strip()
            
        return generated