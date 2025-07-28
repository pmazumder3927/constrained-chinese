import time
from typing import Set, Dict
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from outlines import Generator, from_transformers, regex as regex_constraint


class OutlinesApproach:
    def __init__(self, model_name: str = "Qwen/Qwen2.5-0.5B-Instruct"):
        self.model_name = model_name
        self.model = None
        self.tokenizer = None
        self.outlines_model = None

    def load_model(self):
        """Load the model and tokenizer."""
        print("Loading model for Outlines approach...")
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name, trust_remote_code=True)
        base_model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True
        )
        # Create Outlines model from transformers model
        self.outlines_model = from_transformers(base_model, self.tokenizer)

    def generate(self, prompt: str, known_words: Set[str], unknown_words: Set[str],
                 max_length: int = 100, regex_pattern: str = None) -> Dict:
        """Generate text constrained to vocabulary using regex."""
        if self.outlines_model is None:
            self.load_model()

        all_words = known_words | unknown_words

        if regex_pattern is None:
            # Create strict word boundary pattern
            import re
            sorted_words = sorted(all_words, key=len, reverse=True)
            escaped_words = [re.escape(word) for word in sorted_words]
            word_pattern = '|'.join(escaped_words)
            punct_pattern = r'，。！？、；：""''（）《》【】\\s\\n\\t'
            # Strict pattern: only exact vocabulary words, no character combinations
            # Note: Outlines doesn't need ^ and $ anchors
            regex_pattern = f'(({word_pattern})|[{punct_pattern}])+'

        # Create regex constraint
        constraint = regex_constraint(regex_pattern)
        
        # Create constrained generator
        generator = Generator(self.outlines_model, constraint)

        # Generate with timing
        start_time = time.time()

        # Format prompt to encourage continuation
        full_prompt = f"请用简单的中文继续这个故事：{prompt}"

        # Generate text with better sampling
        generated_text = generator(full_prompt, max_new_tokens=max_length, temperature=0.8)

        end_time = time.time()
        generation_time = end_time - start_time

        # Calculate tokens per second (approximate)
        num_tokens = len(self.tokenizer.encode(generated_text)) - \
            len(self.tokenizer.encode(full_prompt))
        tokens_per_second = num_tokens / generation_time if generation_time > 0 else 0

        return {
            'text': generated_text.replace(full_prompt, '').strip(),
            'generation_time': generation_time,
            'tokens_per_second': tokens_per_second,
            'method': 'outlines_regex'
        }