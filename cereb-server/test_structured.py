#!/usr/bin/env python3

import json
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from structured_logits_processor import StructuredChineseGenerator
from vocabulary import VocabularyManager

# Initialize
print("Loading model...")
model_name = "Qwen/Qwen3-4B"
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype='auto',
    device_map="auto",
    trust_remote_code=True
)

vocab_manager = VocabularyManager()

# Test with different HSK levels
test_cases = [
    {
        "level": 1,
        "prompt": "今天天气很好，我和朋友去公园玩。",
        "target_words": ["公园", "朋友", "开心"]
    },
    {
        "level": 2,
        "prompt": "昨天我去了图书馆，",
        "target_words": ["学习", "考试", "准备"]
    },
    {
        "level": 3,
        "prompt": "春节快到了，",
        "target_words": ["传统", "庆祝", "团圆"]
    }
]

print("\nTesting structured output...")
for test in test_cases:
    print(f"\n{'='*60}")
    print(f"HSK Level {test['level']}")
    print(f"{'='*60}")
    
    # Load vocabulary
    vocabulary = vocab_manager.load_hsk_level(test['level'])
    generator = StructuredChineseGenerator(model, tokenizer, vocabulary)
    
    print(f"Prompt: {test['prompt']}")
    print(f"Target words: {', '.join(test['target_words'])}")
    print(f"Vocabulary size: {len(vocabulary)} words")
    
    # Generate with structured output
    result = generator.generate_structured(
        prompt=test['prompt'],
        target_words=test['target_words'],
        max_new_tokens=50,
        temperature=0.8
    )
    
    print(f"\nGenerated text: {result['text']}")
    print(f"\nWord array ({result['word_count']} words):")
    print(json.dumps(result['words'], ensure_ascii=False, indent=2))
    
    print(f"\nVocabulary compliance: {'✓ Compliant' if result['compliant'] else '✗ Has violations'}")
    if result['violations']:
        print(f"Violations: {', '.join(result['violations'])}")
    
    print(f"\nTarget word usage:")
    for word, usage in result['target_usage'].items():
        status = '✓' if usage['used'] else '✗'
        print(f"  {status} {word} - {'USED' if usage['used'] else 'NOT USED'} (count: {usage['count']})")