#!/usr/bin/env python3

import time
import os
from typing import Optional

# Track cold start timing
COLD_START_BEGIN = time.time()
print(f"[{time.time() - COLD_START_BEGIN:.2f}s] Python started, importing libraries...")

# Check if GPU is available early
import torch
print(f"[{time.time() - COLD_START_BEGIN:.2f}s] PyTorch imported. CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"[{time.time() - COLD_START_BEGIN:.2f}s] GPU: {torch.cuda.get_device_name(0)}")
    # Force CUDA initialization
    torch.cuda.init()
    print(f"[{time.time() - COLD_START_BEGIN:.2f}s] CUDA initialized")

from fast_loader import get_generator
from vocabulary import VocabularyManager

print(f"[{time.time() - COLD_START_BEGIN:.2f}s] All imports completed")

# Initialize vocabulary manager (lightweight)
vocab_manager = VocabularyManager()
print(f"[{time.time() - COLD_START_BEGIN:.2f}s] Vocabulary manager initialized")

# Preload model during container initialization
# This runs once when the container starts, not on each request
print(f"[{time.time() - COLD_START_BEGIN:.2f}s] Starting model preload...")
generator = get_generator()
print(f"[{time.time() - COLD_START_BEGIN:.2f}s] Model preloaded successfully! Total startup time: {time.time() - COLD_START_BEGIN:.2f}s")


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