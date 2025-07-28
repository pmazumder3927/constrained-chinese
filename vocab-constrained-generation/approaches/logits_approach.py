"""Elegant multi-interpretation logits processor for vocabulary constraints."""

import time
from typing import Set, Dict, List, Tuple
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, LogitsProcessor
import jieba


class VocabularyConstrainedLogitsProcessor(LogitsProcessor):
    """Logits processor that only allows sequences forming valid vocabulary words."""
    
    def __init__(self, tokenizer, allowed_words: Set[str], eos_token_id: int):
        self.tokenizer = tokenizer
        self.allowed_words = allowed_words
        self.eos_token_id = eos_token_id
        
        # Punctuation that separates words
        self.punctuation = set(['，', '。', '！', '？', '、', '；', '：', 
                               '"', '"', ''', ''', '（', '）', '《', '》', 
                               '【', '】', ' ', '\n', '\t'])
        
        # Build mappings
        self.build_token_mappings()
        
    def build_token_mappings(self):
        """Build comprehensive mappings between words and tokens."""
        # Word to token sequences
        self.word_to_tokens = {}
        
        # Token sequence to word mapping (for exact matches)
        self.tokens_to_word = {}
        
        # Punctuation tokens
        self.punctuation_tokens = set()
        
        # Map punctuation
        for punct in self.punctuation:
            tokens = self.tokenizer.encode(punct, add_special_tokens=False)
            for token in tokens:
                self.punctuation_tokens.add(token)
        
        # Map vocabulary words
        for word in self.allowed_words:
            tokens = tuple(self.tokenizer.encode(word, add_special_tokens=False))
            if tokens:
                self.word_to_tokens[word] = tokens
                self.tokens_to_word[tokens] = word
        
        # Always allow EOS
        self.punctuation_tokens.add(self.eos_token_id)
    
    def can_form_valid_words(self, token_ids: List[int]) -> bool:
        """Check if a token sequence can be segmented into valid vocabulary words."""
        if not token_ids:
            return True
        
        # Decode the tokens to get the actual text
        text = self.tokenizer.decode(token_ids, skip_special_tokens=True)
        if not text:
            return True
            
        # Use jieba to segment the text
        segments = list(jieba.cut(text))
        
        # Check if all segments are in vocabulary or punctuation
        for seg in segments:
            if seg.strip() and seg not in self.allowed_words and seg not in self.punctuation:
                return False
                
        return True
    
    def get_valid_continuations(self, token_ids: List[int]) -> Set[int]:
        """Get all valid next tokens that maintain valid word sequences."""
        valid_tokens = set()
        
        # Always allow punctuation and EOS
        valid_tokens.update(self.punctuation_tokens)
        
        # Get current text
        current_text = self.tokenizer.decode(token_ids, skip_special_tokens=True)
        
        # For each vocabulary word, check if it can follow current text
        for word in self.allowed_words:
            # Skip if it's punctuation (already added)
            if word in self.punctuation:
                continue
                
            # Get tokens for this word
            word_tokens = self.tokenizer.encode(word, add_special_tokens=False)
            if not word_tokens:
                continue
                
            # Test if adding this word would be valid
            test_text = current_text + word
            test_segments = list(jieba.cut(test_text))
            
            # Check if the segmentation is valid
            valid = True
            for seg in test_segments:
                if seg.strip() and seg not in self.allowed_words and seg not in self.punctuation:
                    valid = False
                    break
                    
            if valid:
                # Add the first token of this word
                valid_tokens.add(word_tokens[0])
        
        return valid_tokens
    
    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        """Apply vocabulary constraints."""
        batch_size = scores.shape[0]
        
        for batch_idx in range(batch_size):
            current_ids = input_ids[batch_idx].tolist()
            
            # Remove prompt tokens to only consider generated text
            # This is important to avoid issues with the prompt
            if hasattr(self, '_prompt_length'):
                current_ids = current_ids[self._prompt_length:]
            
            # Get valid next tokens
            valid_tokens = self.get_valid_continuations(current_ids)
            
            # Create mask
            mask = torch.full_like(scores[batch_idx], float('-inf'))
            for token_id in valid_tokens:
                mask[token_id] = 0
            
            scores[batch_idx] = scores[batch_idx] + mask
        
        return scores


class LogitsApproach:
    """Approach using vocabulary-constrained logits processor."""
    
    def __init__(self, model_name: str = "Qwen/Qwen2.5-0.5B-Instruct"):
        self.model_name = model_name
        self.model = None
        self.tokenizer = None
        
    def load_model(self):
        """Load the model and tokenizer."""
        print("Loading model for Logits approach...")
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True
        )
        
    def generate(self, prompt: str, known_words: Set[str], unknown_words: Set[str], 
                 max_length: int = 100) -> Dict:
        """Generate text with vocabulary constraints."""
        if self.model is None:
            self.load_model()
        
        all_words = known_words | unknown_words
        
        # Add words to jieba for better segmentation
        for word in all_words:
            jieba.add_word(word)
        
        # Create logits processor
        logits_processor = VocabularyConstrainedLogitsProcessor(
            self.tokenizer,
            all_words,
            self.tokenizer.eos_token_id
        )
        
        # Prepare input - simpler prompt that encourages continuation
        full_prompt = f"请用简单的中文继续这个故事：{prompt}"
        inputs = self.tokenizer(full_prompt, return_tensors="pt").to(self.model.device)
        
        # Store prompt length in the processor
        logits_processor._prompt_length = inputs['input_ids'].shape[1]
        
        # Generate with timing
        start_time = time.time()
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_length,
                logits_processor=[logits_processor],
                do_sample=True,
                temperature=0.8,
                top_p=0.95,
                pad_token_id=self.tokenizer.eos_token_id,
                repetition_penalty=1.1
            )
        
        end_time = time.time()
        generation_time = end_time - start_time
        
        # Decode output
        generated_ids = outputs[0][inputs['input_ids'].shape[1]:]
        generated_text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
        
        # Validate with jieba
        segments = list(jieba.cut(generated_text))
        violations = []
        for seg in segments:
            if seg.strip() and seg not in all_words and seg not in '，。！？、；：""''（）《》【】 \n\t':
                violations.append(seg)
        
        return {
            'text': generated_text,
            'generation_time': generation_time,
            'method': 'logits_processor',
            'violations': violations,
            'valid': len(violations) == 0
        }