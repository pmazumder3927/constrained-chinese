#!/usr/bin/env python3

import time
from typing import Optional
from fast_loader import get_generator
from vocabulary import VocabularyManager

# Initialize vocabulary manager (lightweight)
vocab_manager = VocabularyManager()

# Preload model during container initialization
# This runs once when the container starts, not on each request
print("Preloading model during container startup...")
generator = get_generator()
print("Model preloaded successfully!")


def run(
    prompt: str,
    vocabulary: list,
    target_words: Optional[list] = None,
    max_tokens: int = 100,  # Reduced default for speed
    temperature: float = 0.8,
    top_p: float = 0.9,
    max_attempts: int = 2  # Reduced default attempts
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
        # Use the preloaded generator (no initialization delay)
        # generator is already loaded during container startup
        
        # Prepare vocabulary
        vocab_set = set(vocabulary)
        
        # Update generator vocabulary
        generator.update_vocabulary(vocab_set)
        
        # Generate story
        generation_start = time.time()
        
        # Generate text
        generated_text = generator.generate(
            prompt=prompt,
            max_new_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p
        )
        
        return {
            "generated_text": generated_text,
            "generation_time": time.time() - generation_start,
            "vocabulary_size": len(vocab_set)
        }
            
    except Exception as e:
        print(f"Error during generation: {str(e)}")
        return {
            "error": f"Generation failed: {str(e)}",
            "generated_text": ""
        }