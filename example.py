#!/usr/bin/env python3
"""Example usage of the Outlines vocabulary-constrained generation."""

from outlines_constrained import OutlinesApproach
from vocabulary import VocabularyManager

def main():
    # Load HSK vocabulary
    vocab_manager = VocabularyManager()
    vocab = vocab_manager.load_vocabulary("data/hsk1_vocab.txt", "data/hsk2_vocab.txt")
    
    print(f"Loaded {len(vocab['all'])} vocabulary words")
    
    # Initialize the approach
    approach = OutlinesApproach()
    
    # Example prompts
    prompts = [
        "今天天气",
        "我的朋友",
        "在学校"
    ]
    
    for prompt in prompts:
        print(f"\nPrompt: {prompt}")
        print("-" * 50)
        
        result = approach.generate(
            prompt=prompt,
            known_words=vocab['all'],
            unknown_words=set(),
            max_length=50
        )
        
        print(f"Generated: {result['text']}")
        print(f"Time: {result['generation_time']:.2f}s")
        print(f"Speed: {result['tokens_per_second']:.2f} tokens/s")

if __name__ == "__main__":
    main()