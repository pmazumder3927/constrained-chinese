#!/usr/bin/env python3

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from optimized_logits_processor import FastDynamicChineseGenerator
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

# Test each HSK level
for level in range(1, 4):  # Testing HSK 1-3 for speed
    print(f"\n{'='*60}")
    print(f"Testing HSK{level}")
    print(f"{'='*60}")
    
    vocabulary = vocab_manager.load_hsk_level(level)
    generator = FastDynamicChineseGenerator(model, tokenizer, vocabulary)
    
    # Test cases with target words
    if level == 1:
        prompt = "今天天气很好，"
        target_words = ["公园", "朋友", "开心"]
    elif level == 2:
        prompt = "昨天我去了图书馆，"
        target_words = ["学习", "考试", "准备"]
    else:  # level 3
        prompt = "春节快到了，"
        target_words = ["传统", "庆祝", "团圆"]
    
    print(f"Prompt: {prompt}")
    print(f"Target words: {', '.join(target_words)}")
    
    # Generate
    result = generator.generate(
        prompt=prompt,
        target_words=target_words,
        max_new_tokens=80,
        temperature=0.8,
        top_p=0.9,
        repetition_penalty=1.1,
        top_k=40
    )
    
    print(f"\nGenerated:")
    print(result)
    
    # Check if target words were used
    print(f"\nTarget word usage:")
    for word in target_words:
        if word in result:
            print(f"✓ {word} - USED")
        else:
            print(f"✗ {word} - NOT USED")