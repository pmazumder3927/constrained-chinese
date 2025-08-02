#!/usr/bin/env python3

from chinese_story_generator import ChineseStoryGenerator
from vocabulary import VocabularyManager

def main():
    # Load HSK vocabulary
    vocab_manager = VocabularyManager()
    # Load HSK1 vocabulary for faster demo
    vocab_set = vocab_manager.load_cumulative_hsk(1)
    
    print(f"Loaded {len(vocab_set)} vocabulary words")
    
    # Initialize the generator
    generator = ChineseStoryGenerator()
    
    # Example prompts with some new words from HSK2
    examples = [
        ("今天天气", ["晴天", "热", "冷"]),
        ("我的朋友", ["一起", "玩", "开心"]),
        ("在学校", ["老师", "学生", "上课"])
    ]
    
    for prompt, new_words in examples:
        print(f"\nPrompt: {prompt}")
        print(f"New words: {', '.join(new_words)}")
        print("-" * 50)
        
        result = generator.generate_with_forced_words(
            prompt=prompt,
            known_words=vocab_set,
            new_words=new_words,
            min_length=50,
            max_length=100,
            max_attempts=1  # Just one attempt for speed
        )
        
        if result['text']:
            print(f"Generated: {result['text']}")
            print(f"Time: {result['generation_time']:.2f}s")
            print(f"New words used: {', '.join(result['new_words_used'])}")
        else:
            print("Generation failed")

if __name__ == "__main__":
    main()