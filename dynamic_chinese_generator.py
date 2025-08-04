#!/usr/bin/env python3

import re
import time
import jieba
import torch
from typing import Set, Optional, List, Dict, Any, Tuple
from collections import Counter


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
            
            # Apply mask to scores with soft penalty instead of hard -inf
            # This allows some flexibility while strongly discouraging violations
            penalty = -1e10  # Very large negative value but not infinity
            scores = scores.masked_fill(~mask, penalty)
            
            # Boost scores for allowed tokens slightly to encourage their use
            allowed_ids = torch.tensor(list(self.allowed_token_ids), device=device, dtype=torch.long)
            valid_allowed_ids = allowed_ids[allowed_ids < scores.shape[-1]]
            if len(valid_allowed_ids) > 0:
                scores[..., valid_allowed_ids] += 0.1
                    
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
        
        # Initialize jieba for word segmentation
        jieba.initialize()
        
            
    def add_words(self, new_words: Set[str]):
        """Add new words to the allowed vocabulary."""
        self.vocab.update(new_words)
        self.logits_processor.add_words(new_words)
        
    def update_vocabulary(self, new_vocab: Set[str]):
        """Replace the entire vocabulary."""
        self.vocab = new_vocab.copy()
        self.logits_processor.update_vocabulary(new_vocab)
        
    def verify_vocabulary_compliance(self, text: str, allowed_words: Set[str]) -> Tuple[bool, List[str]]:
        """Verify that generated text only uses allowed vocabulary."""
        # Get all allowed characters from vocabulary
        allowed_chars = set()
        for word in allowed_words:
            allowed_chars.update(word)

        # Segment the text
        words = list(jieba.cut(text))

        # Check each word
        violations = []
        for word in words:
            # Skip punctuation and whitespace
            if word.strip() and not re.match(r'^[\\s，。！？、；：""''（）《》【】…—·〈〉『』「」〔〕〖〗〘〙〚〛￥§№☆★○●◎◇◆□■△▲※→←↑↓〓＃＆＠＼＾＿￣―♂♀]+$', word):
                if word in allowed_words:
                    continue
                # Check if the word is composed entirely of allowed characters
                elif all(char in allowed_chars for char in word):
                    # It's a compound word made of allowed characters - this is OK
                    continue
                else:
                    violations.append(word)

        is_compliant = len(violations) == 0

        return is_compliant, violations
    
    def calculate_word_usage(self, text: str, target_words: List[str]) -> Dict[str, Any]:
        """Calculate usage statistics for target words in generated text."""
        words = [w for w in jieba.cut(text) if w.strip() and not re.match(
            r'^[\\s，。！？、；：""''（）《》【】…—·]+$', w)]
        
        words_found = [w for w in target_words if w in text]
        word_coverage = len(words_found) / len(target_words) if target_words else 1.0
        
        # Count occurrences of each target word
        word_counts = Counter()
        for word in target_words:
            word_counts[word] = text.count(word)
            
        return {
            'words_found': words_found,
            'word_coverage': word_coverage,
            'word_counts': dict(word_counts),
            'total_words': len(words)
        }
    
    def enhance_prompt(self, base_prompt: str, target_words: List[str], attempt: int = 0) -> str:
        """Enhance prompt to encourage use of target words."""
        new_words_str = '、'.join(target_words)
        
        # Different prompt strategies for different attempts
        prompt_templates = [
            # First attempt: Direct instruction
            f"""请写一个中文小故事，必须自然地包含以下词语：{new_words_str}。
故事开始：
{base_prompt}""",
            
            # Second attempt: More emphasis
            f"""请写一个中文小故事。注意：必须使用这些词语：{new_words_str}
每个词都要自然地融入故事中。
故事开始：{base_prompt}
记住使用：{new_words_str}。""",
            
            # Third attempt: Context hints
            f"""用以下词语写故事：{new_words_str}
开头：{base_prompt}
继续写，确保包含所有词语（{new_words_str}）："""
        ]
        
        return prompt_templates[min(attempt, len(prompt_templates) - 1)]
        
    def generate_with_retries(self, prompt: str, target_words: List[str] = None, 
                            max_attempts: int = 3, **kwargs) -> Dict[str, Any]:
        """Generate text with retry logic and quality scoring."""
        best_result = None
        best_score = -1
        
        # Default generation parameters with quality focus
        generation_params = {
            'max_new_tokens': kwargs.get('max_new_tokens', 200),
            'temperature': kwargs.get('temperature', 0.8),
            'top_p': kwargs.get('top_p', 0.9),
            'do_sample': True,
            'repetition_penalty': kwargs.get('repetition_penalty', 1.1),
            'top_k': kwargs.get('top_k', 40)
        }
        
        for attempt in range(max_attempts):
            # Enhance prompt if target words provided
            if target_words:
                enhanced_prompt = self.enhance_prompt(prompt, target_words, attempt)
            else:
                enhanced_prompt = prompt
                
            # Adjust temperature for later attempts
            if attempt > 0:
                generation_params['temperature'] = min(1.0, generation_params['temperature'] + 0.1)
                
            start_time = time.time()
            
            try:
                # Generate text
                generated_text = self.generate(enhanced_prompt, **generation_params)
                
                generation_time = time.time() - start_time
                
                # Verify compliance
                is_compliant, violations = self.verify_vocabulary_compliance(
                    generated_text, self.vocab)
                
                # Calculate usage statistics if target words provided
                if target_words:
                    usage_stats = self.calculate_word_usage(generated_text, target_words)
                    score = usage_stats['word_coverage'] * (1.0 if is_compliant else 0.5)
                else:
                    usage_stats = {}
                    score = 1.0 if is_compliant else 0.0
                
                result = {
                    'text': generated_text,
                    'generation_time': generation_time,
                    'is_compliant': is_compliant,
                    'violations': violations,
                    'usage_stats': usage_stats,
                    'score': score,
                    'attempt': attempt + 1
                }
                
                if score > best_score:
                    best_score = score
                    best_result = result
                
                # Perfect result achieved
                if is_compliant and (not target_words or usage_stats['word_coverage'] == 1.0):
                    break
                    
            except Exception as e:
                print(f"Generation attempt {attempt + 1} failed: {e}")
                continue
                
        return best_result if best_result else {
            'text': '',
            'generation_time': 0,
            'is_compliant': False,
            'violations': [],
            'usage_stats': {},
            'score': 0,
            'error': 'All generation attempts failed'
        }
        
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
                'logits_processor': [self.logits_processor],
                'repetition_penalty': kwargs.get('repetition_penalty', 1.0),
                'top_k': kwargs.get('top_k', 0)
            }
            
            # Remove None values
            generation_kwargs = {k: v for k, v in generation_kwargs.items() if v is not None}
            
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