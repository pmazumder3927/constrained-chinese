#!/usr/bin/env python3

import time
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from dynamic_chinese_generator import DynamicChineseGenerator
from vocabulary import VocabularyManager

print("Loading model...")
model_name = "Qwen/Qwen3-4B"
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
vocab_manager = VocabularyManager()
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype='auto',
    device_map="auto",
    trust_remote_code=True
)

# Define initial vocabulary
initial_vocab = vocab_manager.load_hsk_level(1)

print("\nCreating optimized dynamic generator...")
generator = DynamicChineseGenerator(model, tokenizer, initial_vocab)

# Test 1: Basic generation with vocabulary constraints
print("\n=== Test 1: Basic Generation ===")
start = time.time()
text1 = generator.generate("今天是个好天气，", max_new_tokens=50)
print(f"Time: {time.time() - start:.2f}s")
print(f"Generated: {text1}")

# Test 2: Generation with target words (using retry logic)
print("\n=== Test 2: Generation with Target Words ===")
target_words = ["朋友", "高兴", "一起"]
start = time.time()
result = generator.generate_with_retries(
    "今天我和", 
    target_words=target_words,
    max_new_tokens=100,
    max_attempts=3
)
print(f"Total time: {time.time() - start:.2f}s")
print(f"Generated: {result['text']}")
print(f"Target words found: {result['usage_stats']['words_found']}")
print(f"Word coverage: {result['usage_stats']['word_coverage']:.0%}")
print(f"Attempts needed: {result['attempt']}")

# Test 3: Expanded vocabulary with quality focus
print("\n=== Test 3: Expanded Vocabulary ===")
# Add HSK2 words
new_words = set(vocab_manager.load_hsk_level(2)) - initial_vocab
generator.add_words(new_words)

# Select some specific new words to target
hsk2_targets = ["旅行", "运动", "健康", "音乐"]
start = time.time()
result2 = generator.generate_with_retries(
    "春天来了，阳光明媚，",
    target_words=hsk2_targets,
    max_new_tokens=150,
    max_attempts=3,
    temperature=0.9,
    repetition_penalty=1.2
)
print(f"Total time: {time.time() - start:.2f}s")
print(f"Generated: {result2['text']}")
print(f"Target words found: {result2['usage_stats']['words_found']}")
print(f"Word coverage: {result2['usage_stats']['word_coverage']:.0%}")
print(f"Vocabulary compliant: {result2['is_compliant']}")

# Test 4: Compare quality vs speed trade-offs
print("\n=== Test 4: Quality Comparison ===")

# Fast mode (single attempt, no retries)
print("\nFast mode:")
start = time.time()
fast_text = generator.generate("小明是个学生，他", max_new_tokens=80)
fast_time = time.time() - start
print(f"Time: {fast_time:.2f}s")
print(f"Text: {fast_text}")

# Quality mode (with retries and target words)
print("\nQuality mode:")
quality_targets = ["学习", "老师", "课"]
start = time.time()
quality_result = generator.generate_with_retries(
    "小明是个学生，他",
    target_words=quality_targets,
    max_new_tokens=80,
    max_attempts=3
)
quality_time = time.time() - start
print(f"Time: {quality_time:.2f}s")
print(f"Text: {quality_result['text']}")
print(f"Target words included: {quality_result['usage_stats']['words_found']}")
print(f"Speed difference: {quality_time/fast_time:.1f}x slower")

print("\nDemo complete!")