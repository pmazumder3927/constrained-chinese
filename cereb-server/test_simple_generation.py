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

# Test without vocabulary constraints first
print("\nTest 1: Generation without constraints")
inputs = tokenizer("今天天气很好，", return_tensors="pt")
with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_new_tokens=50,
        temperature=0.8,
        top_p=0.9,
        do_sample=True,
        repetition_penalty=1.1
    )
generated = tokenizer.decode(outputs[0], skip_special_tokens=True)
print(f"Generated: {generated}")

# Test with vocabulary constraints
print("\nTest 2: Generation with HSK1 constraints")
vocab_manager = VocabularyManager()
hsk1_vocab = vocab_manager.load_hsk_level(1)
generator = FastDynamicChineseGenerator(model, tokenizer, hsk1_vocab)

generated = generator.generate(
    prompt="今天天气很好，",
    max_new_tokens=50,
    temperature=0.8,
    top_p=0.9,
    repetition_penalty=1.1,
    top_k=40
)
print(f"Generated: {generated}")