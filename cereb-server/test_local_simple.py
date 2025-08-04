#!/usr/bin/env python3

import time
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from optimized_logits_processor import FastDynamicChineseGenerator
from vocabulary import VocabularyManager

# Initialize components
print("Loading model and tokenizer...")
model_name = "Qwen/Qwen3-4B"  # Using smaller model for testing
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype='auto',
    device_map="auto",
    trust_remote_code=True
)

# Initialize generator
generator = FastDynamicChineseGenerator(model, tokenizer, set())
vocab_manager = VocabularyManager()

# Test function that mimics the server's run function
def run(prompt: str, vocabulary: list, target_words: list = None, max_tokens: int = 100, temperature: float = 0.8, top_p: float = 0.9):
    """Test function that mimics the server's run function."""
    
    # Prepare vocabulary
    vocab_set = set(vocabulary)
    
    # Update generator vocabulary
    generator.update_vocabulary(vocab_set)
    
    # Generate story
    generation_start = time.time()
    
    # Generate text
    generated_text = generator.generate(
        prompt=prompt,
        target_words=target_words,
        max_new_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        repetition_penalty=1.1,
        top_k=40
    )
    
    return {
        "generated_text": generated_text,
        "generation_time": time.time() - generation_start,
        "vocabulary_size": len(vocab_set)
    }

# Test all HSK levels
test_cases = [
    {
        "level": 1,
        "prompt": "今天天气很好，我和朋友去公园玩。",
        "target_words": ["公园", "朋友", "开心"]
    },
    {
        "level": 2,
        "prompt": "昨天我去了图书馆，在那里我看到很多人在学习。",
        "target_words": ["学习", "考试", "准备"]
    },
    {
        "level": 3,
        "prompt": "春节快到了，家家户户都在准备过年。",
        "target_words": ["传统", "庆祝", "团圆"]
    },
    {
        "level": 4,
        "prompt": "环境保护是现代社会的重要问题，每个人都应该尽自己的一份力量。",
        "target_words": ["污染", "改善", "责任"]
    },
    {
        "level": 5,
        "prompt": "随着科技的发展，人们的生活变得越来越方便。",
        "target_words": ["创新", "智能", "便利"]
    },
    {
        "level": 6,
        "prompt": "在全球化的背景下，各国之间的交流日益密切。",
        "target_words": ["融合", "挑战", "机遇"]
    }
]

print("\nStarting tests...")
for test in test_cases:
    print(f"\n{'='*60}")
    print(f"Test HSK{test['level']}")
    print(f"{'='*60}")
    
    # Load vocabulary for this HSK level
    vocabulary = list(vocab_manager.load_hsk_level(test['level']))
    
    print(f"Vocabulary size: {len(vocabulary)} words")
    print(f"Prompt: {test['prompt']}")
    print(f"Target words: {', '.join(test['target_words'])}")
    
    result = run(
        prompt=test['prompt'],
        vocabulary=vocabulary,
        target_words=test['target_words'],
        max_tokens=100,  # Increased for better story generation
        temperature=0.8
    )
    
    print(f"\nGenerated text:")
    generated_text = result.get('generated_text', 'No text generated')
    print(generated_text)
    print(f"\nGeneration time: {result['generation_time']:.2f}s")
    
    # Check target word usage
    print(f"\nTarget word usage:")
    for word in test['target_words']:
        if word in generated_text:
            print(f"  ✓ {word} - USED")
        else:
            print(f"  ✗ {word} - NOT USED")
    
    if 'error' in result:
        print(f"Error: {result['error']}")