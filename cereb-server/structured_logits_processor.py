#!/usr/bin/env python3

import torch
import numpy as np
from typing import Set, List, Optional, Dict, Tuple
import time
import re
import jieba


class StructuredVocabularyLogitsProcessor:
    """Logits processor that outputs structured word arrays."""
    
    def __init__(self, tokenizer, initial_vocab: Set[str], model_vocab_size: int = None):
        self.tokenizer = tokenizer
        self.vocab_size = model_vocab_size if model_vocab_size else len(tokenizer)
        self.vocabulary = initial_vocab
        
        # Pre-compute all token strings once
        print(f"Building token cache for {self.vocab_size} tokens...")
        start = time.time()
        self.token_strings = self._build_token_strings()
        print(f"Token cache built in {time.time() - start:.2f}s")
        
        # Build word-to-token mapping for vocabulary
        self._build_word_token_mapping()
        
        # Initialize vocabulary masks
        self._update_vocabulary(initial_vocab)
        
    def _build_token_strings(self):
        """Pre-decode all tokens into strings."""
        token_strings = []
        batch_size = 1000
        
        for i in range(0, self.vocab_size, batch_size):
            batch_end = min(i + batch_size, self.vocab_size)
            batch_ids = [[j] for j in range(i, batch_end)]
            
            try:
                batch_strings = self.tokenizer.batch_decode(batch_ids, skip_special_tokens=False)
                token_strings.extend(batch_strings)
            except:
                for j in range(i, batch_end):
                    try:
                        token_strings.append(self.tokenizer.decode([j], skip_special_tokens=False))
                    except:
                        token_strings.append("")
                        
        return token_strings
    
    def _build_word_token_mapping(self):
        """Build mapping from vocabulary words to their token IDs."""
        self.word_to_tokens = {}
        
        # For each word in vocabulary, find all tokens that could represent it
        for word in self.vocabulary:
            # Tokenize the word
            tokens = self.tokenizer.encode(word, add_special_tokens=False)
            self.word_to_tokens[word] = tokens
            
            # Also tokenize with spaces (for word boundaries)
            tokens_with_space = self.tokenizer.encode(" " + word, add_special_tokens=False)
            if tokens_with_space != tokens:
                self.word_to_tokens[word + "_space"] = tokens_with_space
    
    def _update_vocabulary(self, vocab: Set[str]):
        """Update vocabulary and pre-compute mask tensor."""
        self.vocabulary = vocab
        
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
        
        # Mark allowed tokens
        for i, token_str in enumerate(self.token_strings):
            if token_str and all(char in allowed_chars for char in token_str):
                self.allowed_mask[i] = True
                
        # Pre-compute penalty mask (inverted)
        self.penalty_mask = ~self.allowed_mask
        
        # Move to GPU if available
        if torch.cuda.is_available():
            self.penalty_mask = self.penalty_mask.cuda()
            self.allowed_mask = self.allowed_mask.cuda()
            
        print(f"Mask computed in {time.time() - start:.2f}s")
        print(f"Allowed tokens: {self.allowed_mask.sum().item()}/{self.vocab_size}")
        
        # Rebuild word-token mapping
        self._build_word_token_mapping()
        
    def update_vocabulary(self, new_vocab: Set[str]):
        """Update vocabulary with new word set."""
        self._update_vocabulary(new_vocab)
        
    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        """Apply vocabulary constraints using pre-computed mask."""
        # Ensure mask is on same device as scores
        if self.penalty_mask.device != scores.device:
            self.penalty_mask = self.penalty_mask.to(scores.device)
            self.allowed_mask = self.allowed_mask.to(scores.device)
            
        # Apply penalty like in the original demo (-1e10, not -inf)
        scores[..., self.penalty_mask] = -1e10
        
        # Boost allowed tokens slightly like in demo
        scores[..., self.allowed_mask] += 0.1
        
        return scores


class StructuredChineseGenerator:
    """Generator that outputs structured word arrays."""
    
    def __init__(self, model, tokenizer, initial_vocab: Set[str]):
        self.model = model
        self.tokenizer = tokenizer
        self.vocab = initial_vocab.copy()
        
        # Get actual model vocabulary size from config
        model_vocab_size = getattr(model.config, 'vocab_size', len(tokenizer))
        
        # Use structured processor
        self.logits_processor = StructuredVocabularyLogitsProcessor(
            tokenizer, initial_vocab, model_vocab_size
        )
        
        # Initialize jieba with vocabulary
        jieba.initialize()
        for word in initial_vocab:
            jieba.add_word(word)
        
    def update_vocabulary(self, new_vocab: Set[str]):
        """Update vocabulary."""
        self.vocab = new_vocab.copy()
        self.logits_processor.update_vocabulary(new_vocab)
        
        # Update jieba dictionary
        for word in new_vocab:
            jieba.add_word(word)
    
    def tokenize_to_words(self, text: str, filter_meta: bool = True) -> List[str]:
        """Convert text to word array using vocabulary-aware segmentation."""
        # Optionally remove meta-generation patterns
        if filter_meta:
            # Common patterns that indicate meta-generation
            meta_patterns = [
                r'请[^。]*写[^。]*',  # "请...写..."
                r'现在[^。]*',       # "现在..."
                r'接下来[^。]*',     # "接下来..."
                r'然后[^。]*',       # "然后..."
                r'要求[^。]*',       # "要求..."
            ]
            
            # Find where meta-generation might start
            for pattern in meta_patterns:
                import re
                match = re.search(pattern, text)
                if match and match.start() > len(text) * 0.5:  # Only if it's in the latter half
                    text = text[:match.start()].strip()
                    break
        
        # Use jieba for segmentation
        words = list(jieba.cut(text))
        
        # Filter out empty strings and normalize whitespace
        words = [w.strip() for w in words if w.strip()]
        
        return words
    
    def decode_to_word_array(self, token_ids: torch.Tensor) -> Tuple[List[str], str]:
        """Decode token IDs to both word array and raw text."""
        # Decode to text first
        text = self.tokenizer.decode(token_ids, skip_special_tokens=True)
        
        # Segment into words
        words = self.tokenize_to_words(text)
        
        return words, text
    
    def generate_structured(self, prompt: str, target_words: Optional[List[str]] = None, **kwargs) -> Dict[str, any]:
        """Generate text and return as structured word array."""
        # Set defaults
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        
        # Tokenize prompt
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
            'pad_token_id': self.tokenizer.pad_token_id,
            'repetition_penalty': kwargs.get('repetition_penalty', 1.1),
            'top_k': kwargs.get('top_k', 40),
            'return_dict_in_generate': True,
            'output_scores': True
        }
        
        # Generate
        with torch.no_grad():
            outputs = self.model.generate(**inputs, **gen_kwargs)
            
        # Get generated tokens (excluding prompt)
        generated_tokens = outputs.sequences[0][inputs['input_ids'].shape[1]:]
        
        # Decode to word array
        words, text = self.decode_to_word_array(generated_tokens)
        
        # Verify vocabulary compliance
        violations = []
        for word in words:
            # Skip punctuation
            if re.match(r'^[，。！？、；：""''（）《》【】…—·〈〉『』「」〔〕〖〗〘〙〚〛￥§№☆★○●◎◇◆□■△▲※→←↑↓〓＃＆＠＼＾＿￣―♂♀\s]+$', word):
                continue
            
            # Check if word is in vocabulary
            if word not in self.vocab:
                # Check if it's composed of vocabulary characters
                if not all(char in ''.join(self.vocab) for char in word):
                    violations.append(word)
        
        # Calculate target word usage
        target_usage = {}
        if target_words:
            for target in target_words:
                # Check in both text and word array
                count_in_text = text.count(target)
                count_in_words = words.count(target)
                target_usage[target] = {
                    'used': count_in_text > 0 or count_in_words > 0,
                    'count': max(count_in_text, count_in_words)
                }
        
        return {
            'words': words,
            'text': text,
            'word_count': len(words),
            'violations': violations,
            'compliant': len(violations) == 0,
            'target_usage': target_usage,
            'prompt': prompt
        }
    
    def generate(self, prompt: str, target_words: Optional[List[str]] = None, **kwargs) -> str:
        """Generate text (compatibility method)."""
        result = self.generate_structured(prompt, target_words, **kwargs)
        return result['text']