import time
from typing import Set, Dict
import torch
from transformers import AutoTokenizer
import guidance
from guidance import models, gen
import re


class GuidanceRegexApproach:
    def __init__(self, model_name: str = "Qwen/Qwen2.5-0.5B-Instruct"):
        self.model_name = model_name
        self.model = None
        self.tokenizer = None

    def load_model(self):
        """Load the model for Guidance."""
        print("Loading model for Guidance Regex approach...")
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name, trust_remote_code=True)

        # Load model for Guidance
        self.model = models.Transformers(
            self.model_name,
            echo=False
        )

    def generate(self, prompt: str, known_words: Set[str], unknown_words: Set[str],
                 max_length: int = 100) -> Dict:
        """Generate text constrained to vocabulary using Guidance with regex."""
        if self.model is None:
            self.load_model()

        all_words = known_words | unknown_words
        
        # Create strict word boundary pattern
        sorted_words = sorted(all_words, key=len, reverse=True)
        escaped_words = [re.escape(word) for word in sorted_words]
        word_pattern = '|'.join(escaped_words)
        punct_chars = '，。！？、；：""''（）《》【】\\s\\n\\t'
        
        # Strict pattern: only exact vocabulary words, no character combinations
        # This prevents "看" + "书" → "看书" if "看书" is not in vocabulary
        regex_pattern = f'(({word_pattern})|[{punct_chars}])+'
        
        start_time = time.time()
        
        # Format prompt to encourage continuation
        full_prompt = f"请用简单的中文继续这个故事：{prompt}"
        
        # Generate using regex constraint
        # Note: max_tokens is approximate since Chinese words can be multiple tokens
        lm = self.model + full_prompt + gen(name='story', regex=regex_pattern, max_tokens=max_length, temperature=0.8)
        
        generated_text = lm['story']
        
        end_time = time.time()
        generation_time = end_time - start_time

        # Calculate tokens per second
        num_tokens = len(self.tokenizer.encode(generated_text))
        tokens_per_second = num_tokens / generation_time if generation_time > 0 else 0

        return {
            'text': generated_text,
            'generation_time': generation_time,
            'tokens_per_second': tokens_per_second,
            'method': 'guidance_regex'
        }