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

print("\nCreating dynamic generator...")
generator = DynamicChineseGenerator(model, tokenizer, initial_vocab)

print("\nGenerating with initial vocabulary...")
start = time.time()
text1 = generator.generate("今天是个好天气，", max_new_tokens=50)
print(f"Time: {time.time() - start:.2f}s")
print(f"Generated: {text1}")

print("\nAdding new words...")
# add differece between hsk2 and hsk1
generator.add_words(set(vocab_manager.load_hsk_level(2)) - initial_vocab)

print("\nGenerating with expanded vocabulary...")
start = time.time()
text2 = generator.generate("春天来了，阳光明媚，", max_new_tokens=50)
print(f"Time: {time.time() - start:.2f}s")
print(f"Generated: {text2}")

print("\nDemo complete!")
