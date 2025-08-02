#!/usr/bin/env python3

import re
import torch
from typing import Set, Optional, List, Dict, Any
from typing import Set, Optional, List, Dict, Any
import torch


class DynamicVocabularyLogitsProcessor:
    """Custom logits processor that allows dynamic vocabulary updates."""
    
    def __init__(self, tokenizer, initial_vocab: Set[str]):
        self.tokenizer = tokenizer
        self.allowed_chars = set()
        self.allowed_token_ids = set()
        self.disallowed_token_ids = set()
        
        # Cache tokenizer vocab for efficiency
        self.vocab_size = len(tokenizer)
        self._build_token_cache()
        
        # Initialize with the initial vocabulary
        self._update_allowed_tokens(initial_vocab)
        
    def _build_token_cache(self):
        """Build a cache of token -> chars mapping for efficiency."""
        self.token_to_chars = {}
        for token_id in range(self.vocab_size):
            try:
                token_str = self.tokenizer.decode([token_id], skip_special_tokens=False)
                self.token_to_chars[token_id] = token_str
            except:
                self.token_to_chars[token_id] = ""
                
    def _update_allowed_tokens(self, vocab: Set[str]):
        """Update the allowed characters and token IDs based on vocabulary."""
        # Get all allowed characters from vocabulary
        self.allowed_chars.clear()
        for word in vocab:
            self.allowed_chars.update(word)
            
        # Add punctuation characters
        punct_chars = '，。！？、；：""''（）《》【】…—·〈〉『』「」〔〕〖〗〘〙〚〛￥§№☆★○●◎◇◆□■△▲※→←↑↓〓＃＆＠＼＾＿￣―♂♀\\s\\n\\t\\r'
        self.allowed_chars.update(punct_chars.replace('\\s', ' ').replace('\\n', '\n').replace('\\t', '\t').replace('\\r', '\r'))
        
        # Update allowed token IDs
        self._rebuild_token_masks()
        
    def _rebuild_token_masks(self):
        """Rebuild the allowed/disallowed token ID sets."""
        self.allowed_token_ids.clear()
        self.disallowed_token_ids.clear()
        
        for token_id, token_chars in self.token_to_chars.items():
            if token_chars and all(char in self.allowed_chars for char in token_chars):
                self.allowed_token_ids.add(token_id)
            else:
                self.disallowed_token_ids.add(token_id)
                
    def add_words(self, new_words: Set[str]):
        """Add new words to the vocabulary."""
        # Add characters from new words
        for word in new_words:
            self.allowed_chars.update(word)
        self._rebuild_token_masks()
        
    def remove_words(self, words_to_remove: Set[str]):
        """Remove words from vocabulary (only removes chars not used by other words)."""
        # This is more complex - we need to rebuild from scratch
        # to ensure we don't remove chars used by other allowed words
        remaining_vocab = set()
        # We'd need to maintain the full vocabulary to implement this properly
        # For now, this is a placeholder
        raise NotImplementedError("Word removal requires maintaining full vocabulary")
        
    def update_vocabulary(self, new_vocab: Set[str]):
        """Completely replace the vocabulary."""
        self._update_allowed_tokens(new_vocab)
        
    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        """Apply vocabulary constraints to logits."""
        # Ensure tensors are on the same device
        device = scores.device
        
        # Create a mask tensor for disallowed tokens
        mask = torch.ones_like(scores, dtype=torch.bool, device=device)
        
        # Convert disallowed_token_ids to tensor on same device
        disallowed_ids = torch.tensor(list(self.disallowed_token_ids), device=device, dtype=torch.long)
        
        # Only mask tokens that are within vocabulary size
        valid_ids = disallowed_ids[disallowed_ids < scores.shape[-1]]
        
        if len(valid_ids) > 0:
            # Set mask to False for disallowed tokens
            mask[..., valid_ids] = False
            
            # Apply mask to scores
            scores = scores.masked_fill(~mask, -float('inf'))
                    
        return scores
    
    def reset(self):
        """Reset the processor state."""
        # Nothing to reset for this processor
        pass


class DynamicChineseGenerator:
    """Generator that allows dynamic vocabulary updates without recompilation."""
    
    def __init__(self, model, tokenizer, initial_vocab: Set[str]):
        self.model = model
        self.tokenizer = tokenizer
        self.vocab = initial_vocab.copy()
        
        # Create custom logits processor
        self.logits_processor = DynamicVocabularyLogitsProcessor(
            tokenizer, initial_vocab
        )
        
            
    def add_words(self, new_words: Set[str]):
        """Add new words to the allowed vocabulary."""
        self.vocab.update(new_words)
        self.logits_processor.add_words(new_words)
        
    def update_vocabulary(self, new_vocab: Set[str]):
        """Replace the entire vocabulary."""
        self.vocab = new_vocab.copy()
        self.logits_processor.update_vocabulary(new_vocab)
        
    def generate(self, prompt: str, **kwargs) -> str:
        """Generate text with the current vocabulary constraints."""
        # Use the model's generate method with our custom logits processor
        # This will depend on the specific model interface
        
        # For transformers models
        if hasattr(self.model, 'generate'):
            inputs = self.tokenizer(prompt, return_tensors="pt")
            
            # Move inputs to same device as model
            device = next(self.model.parameters()).device
            inputs = {k: v.to(device) for k, v in inputs.items()}
            
            # Handle different kwargs
            generation_kwargs = {
                'max_new_tokens': kwargs.get('max_new_tokens', 200),
                'temperature': kwargs.get('temperature', 0.8),
                'top_p': kwargs.get('top_p', 0.9),
                'do_sample': True,
                'logits_processor': [self.logits_processor]
            }
            
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    **generation_kwargs
                )
                
            generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            # Remove the prompt from the generated text
            if generated_text.startswith(prompt):
                generated_text = generated_text[len(prompt):].strip()
                
            return generated_text
        else:
            raise NotImplementedError(f"Generation not implemented for model type: {type(self.model)}")