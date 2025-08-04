#!/usr/bin/env python3

import time
import torch
from typing import List, Optional, Dict, Any
from transformers import AutoTokenizer, AutoModelForCausalLM
from dynamic_chinese_generator import DynamicChineseGenerator
from vocabulary import VocabularyManager

# Global variables for model caching
model = None
tokenizer = None
generator = None
vocab_manager = None


def initialize_model():
    """Initialize model, tokenizer, and generator once on startup."""
    global model, tokenizer, generator, vocab_manager

    if model is None:
        print("Initializing Chinese story generator...")
        start_time = time.time()

        # Initialize vocabulary manager
        vocab_manager = VocabularyManager()

        # Load model and tokenizer
        model_name = "Qwen/Qwen3-4B"
        tokenizer = AutoTokenizer.from_pretrained(
            model_name, trust_remote_code=True)

        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype='auto',
            device_map="auto",
            trust_remote_code=True,
        )

        # Initialize with empty vocabulary (will be set per request)
        generator = DynamicChineseGenerator(model, tokenizer, set())

        print(
            f"Model initialization completed in {time.time() - start_time:.2f}s")


def generate_story(
    prompt: str,
    vocabulary: Optional[List[str]] = None,
    target_words: Optional[List[str]] = None,
    max_tokens: int = 200,
    temperature: float = 0.8,
    top_p: float = 0.9,
    max_attempts: int = 3
) -> Dict[str, Any]:
    """
    Generate or continue a Chinese story with vocabulary constraints.

    Args:
        prompt: The story prompt or beginning text
        vocabulary: List of allowed vocabulary words (optional)
        target_words: List of words that should appear in the story (optional)
        max_tokens: Maximum number of tokens to generate
        temperature: Sampling temperature (0.0-1.0)
        top_p: Top-p sampling parameter
        max_attempts: Maximum attempts for including target words

    Returns:
        Dict containing generated text and metadata
    """
    # Initialize model if needed
    initialize_model()

    try:
        # Prepare vocabulary
        vocab_set = set()
        if vocabulary:
            vocab_set.update(vocabulary)
        else:
            # Default to empty vocabulary if none provided
            return {
                "error": "Vocabulary is required",
                "generated_text": ""
            }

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


def run(
    prompt: str,
    vocabulary: Optional[List[str]] = None,
    target_words: Optional[List[str]] = None,
    max_tokens: int = 200,
    temperature: float = 0.8,
    top_p: float = 0.9,
    max_attempts: int = 3
) -> Dict[str, Any]:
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

    # Generate story
    result = generate_story(
        prompt=prompt,
        vocabulary=vocabulary,
        target_words=target_words,
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        max_attempts=max_attempts
    )

    return result

# Example usage:
# cerebrium run main.py::run --prompt "今天天气很好" --hsk_level 1 --target_words '["朋友", "高兴"]'
