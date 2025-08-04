#!/usr/bin/env python3

import os
import time
import torch
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM
from tensorizer import TensorSerializer, TensorDeserializer
from tensorizer.utils import no_init_or_tensor
from optimized_logits_processor import FastDynamicChineseGenerator


# Storage path for cached model
STORAGE_PATH = os.environ.get("PERSISTENT_STORAGE_PATH", "/persistent-storage")
MODEL_NAME = "Qwen/Qwen3-4B"
TENSORIZED_PATH = f"{STORAGE_PATH}/qwen3-4b-tensorized"
TOKENIZER_PATH = f"{STORAGE_PATH}/qwen3-4b-tokenizer"

# Fallback to /tmp if persistent storage not available
if not os.path.exists(STORAGE_PATH):
    STORAGE_PATH = "/tmp"
    TENSORIZED_PATH = f"{STORAGE_PATH}/qwen3-4b-tensorized"
    TOKENIZER_PATH = f"{STORAGE_PATH}/qwen3-4b-tokenizer"


def download_and_tensorize_model():
    """Download model and save in tensorized format for fast loading."""
    print("Downloading and tensorizing model (first time only)...")
    start = time.time()

    # Ensure storage directories exist
    os.makedirs(TENSORIZED_PATH, exist_ok=True)
    os.makedirs(TOKENIZER_PATH, exist_ok=True)

    # Download and save tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME, trust_remote_code=True)
    tokenizer.save_pretrained(TOKENIZER_PATH)

    # Download model
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16,
        trust_remote_code=True
    )

    # Tensorize and save model
    serializer = TensorSerializer(f"{TENSORIZED_PATH}/model.tensors")
    serializer.write_module(model)
    serializer.close()

    print(f"Model tensorized and saved in {time.time() - start:.2f}s")
    return model, tokenizer


def load_tensorized_model():
    """Load model from tensorized format (30-50% faster)."""
    print("Loading model from tensorized format...")
    start = time.time()

    # Load tokenizer (fast)
    tokenizer = AutoTokenizer.from_pretrained(
        TOKENIZER_PATH, trust_remote_code=True)

    # Load model structure with no initialization
    with no_init_or_tensor():
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            torch_dtype='auto',
            trust_remote_code=True
        )

    # Deserialize weights directly to GPU
    deserializer = TensorDeserializer(
        f"{TENSORIZED_PATH}/model.tensors",
        plaid_mode=True  # Zero-copy deserialization
    )
    deserializer.load_into_module(model)
    deserializer.close()

    # Move to GPU
    if torch.cuda.is_available():
        model = model.cuda()

    print(f"Model loaded in {time.time() - start:.2f}s")
    return model, tokenizer


def initialize_fast():
    """Initialize model with optimized loading."""
    # Check if tensorized model exists
    if os.path.exists(f"{TENSORIZED_PATH}/model.tensors"):
        return load_tensorized_model()
    else:
        # First time - download and tensorize
        return download_and_tensorize_model()


# Global model instance
model = None
tokenizer = None
generator = None


def get_generator():
    """Get or initialize the generator."""
    global model, tokenizer, generator

    if generator is None:
        print("Initializing Chinese story generator...")
        start = time.time()

        # Fast model loading
        model, tokenizer = initialize_fast()

        # Initialize generator
        generator = FastDynamicChineseGenerator(model, tokenizer, set())

        print(f"Total initialization time: {time.time() - start:.2f}s")
        
        # Pre-compile for faster first inference
        print("Running warmup inference...")
        try:
            dummy_prompt = "测试"
            dummy_tokens = tokenizer(dummy_prompt, return_tensors="pt").to(model.device)
            with torch.no_grad():
                model.generate(**dummy_tokens, max_new_tokens=5)
            print("Warmup complete - model ready for inference")
        except Exception as e:
            print(f"Warmup failed (non-critical): {e}")

    return generator
