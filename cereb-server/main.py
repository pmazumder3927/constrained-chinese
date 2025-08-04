#!/usr/bin/env python3

import time
import torch
from typing import Optional
from transformers import AutoTokenizer, AutoModelForCausalLM
from dynamic_chinese_generator import DynamicChineseGenerator
from vocabulary import VocabularyManager

# Global variables for model caching - initialized at module level
print("Loading model at module level...")
start_time = time.time()

# Initialize vocabulary manager
vocab_manager = VocabularyManager()

# Load model and tokenizer
model_name = "Qwen/Qwen3-4B"
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype='auto',
    device_map="auto",
    trust_remote_code=True,
)

# Initialize with empty vocabulary (will be set per request)
generator = DynamicChineseGenerator(model, tokenizer, set())

print(f"Model initialization completed in {time.time() - start_time:.2f}s")


def run(
    prompt: str,
    vocabulary: list,
    target_words: Optional[list] = None,
    max_tokens: int = 200,
    temperature: float = 0.8,
    top_p: float = 0.9,
    max_attempts: int = 3
):
    """
    Main endpoint for Cerebrium deployment.
    
    This function is called for each request to generate Chinese stories
    with vocabulary constraints.
    """
    
    # Validate inputs
    if not prompt:
        return {
            "error": "Prompt is required",
            "generated_text": ""
        }
    
    if not vocabulary:
        return {
            "error": "Vocabulary is required",
            "generated_text": ""
        }
    
    try:
        # Prepare vocabulary
        vocab_set = set(vocabulary)
        
        # Update generator vocabulary
        generator.update_vocabulary(vocab_set)
        
        # Generate story
        generation_start = time.time()
        
        if target_words and max_attempts > 1:
            # Use retry logic for target words
            result = generator.generate_with_retries(
                prompt=prompt,
                target_words=target_words,
                max_attempts=max_attempts,
                max_new_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                repetition_penalty=1.1
            )
            
            return {
                "generated_text": result['text'],
                "generation_time": result['generation_time'],
                "vocabulary_size": len(vocab_set),
                "attempts_used": result.get('attempt', 1)
            }
        else:
            # Simple generation without retries
            generated_text = generator.generate(
                prompt=prompt,
                max_new_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                repetition_penalty=1.1
            )
            
            return {
                "generated_text": generated_text,
                "generation_time": time.time() - generation_start,
                "vocabulary_size": len(vocab_set),
                "attempts_used": 1
            }
            
    except Exception as e:
        print(f"Error during generation: {str(e)}")
        return {
            "error": f"Generation failed: {str(e)}",
            "generated_text": ""
        }