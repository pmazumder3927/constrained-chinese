#!/usr/bin/env python3
"""
Demo of structured output API for the Chinese story generator.
Shows how word arrays provide precise segmentation.
"""

import json
from vocabulary import VocabularyManager

# Simulate the API call
def test_structured_api():
    from main import run
    
    vocab_manager = VocabularyManager()
    
    # Example 1: Basic structured output
    print("Example 1: Basic structured output (HSK2)")
    print("="*60)
    
    result = run(
        prompt="昨天我去了图书馆，",
        vocabulary=list(vocab_manager.load_hsk_level(2)),
        target_words=["学习", "考试", "准备"],
        max_tokens=80,
        structured_output=True  # Enable structured output
    )
    
    print(f"Prompt: 昨天我去了图书馆，")
    print(f"\nGenerated text: {result['generated_text']}")
    print(f"\nWord array ({result['word_count']} words):")
    print(json.dumps(result['word_array'][:20], ensure_ascii=False, indent=2))  # First 20 words
    print("... (truncated)")
    
    print(f"\nVocabulary compliance: {'✓ Yes' if result['compliant'] else '✗ No'}")
    print(f"Target word usage:")
    for word, usage in result['target_usage'].items():
        print(f"  {word}: {'✓ Used' if usage['used'] else '✗ Not used'} ({usage['count']} times)")
    
    # Example 2: Compare with non-structured output
    print("\n\nExample 2: Non-structured output (same parameters)")
    print("="*60)
    
    result2 = run(
        prompt="昨天我去了图书馆，",
        vocabulary=list(vocab_manager.load_hsk_level(2)),
        target_words=["学习", "考试", "准备"],
        max_tokens=80,
        structured_output=False  # Standard output
    )
    
    print(f"Generated text: {result2['generated_text']}")
    print("(No word array available in standard mode)")
    
    # Example 3: Using word array for analysis
    print("\n\nExample 3: Word frequency analysis")
    print("="*60)
    
    if 'word_array' in result:
        from collections import Counter
        word_freq = Counter(result['word_array'])
        
        # Filter out punctuation
        word_freq = {w: c for w, c in word_freq.items() 
                     if not all(char in '，。！？、；：""''（）《》【】…—·' for char in w)}
        
        print("Top 10 most frequent words:")
        for word, count in word_freq.most_common(10):
            print(f"  {word}: {count} times")

if __name__ == "__main__":
    test_structured_api()