#!/usr/bin/env python3

import os
import time
import torch
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM
from tensorizer import TensorSerializer, TensorDeserializer
from tensorizer.utils import no_init_or_tensor
from optimized_logits_processor import FastDynamicChineseGenerator


# Storage path for cached model - Cerebrium mounts at /persistent-storage
STORAGE_PATH = "/persistent-storage"
MODEL_NAME = "Qwen/Qwen3-14B"  # Change model here

# Auto-generate paths based on model name
model_safe_name = MODEL_NAME.replace("/", "-").lower()
TENSORIZED_PATH = f"{STORAGE_PATH}/models/{model_safe_name}-tensorized"
TOKENIZER_PATH = f"{STORAGE_PATH}/models/{model_safe_name}-tokenizer"

# Ensure the models directory exists
os.makedirs(f"{STORAGE_PATH}/models", exist_ok=True)

# Clean up old models that aren't the current one


def cleanup_old_models():
    """Remove old model files to save space."""
    try:
        models_dir = f"{STORAGE_PATH}/models"
        if os.path.exists(models_dir):
            for item in os.listdir(models_dir):
                item_path = os.path.join(models_dir, item)
                # Keep only current model files
                if model_safe_name not in item.lower():
                    print(f"Removing old model: {item}")
                    if os.path.isdir(item_path):
                        import shutil
                        shutil.rmtree(item_path)
                    else:
                        os.remove(item_path)
    except Exception as e:
        print(f"Cleanup error (non-critical): {e}")


# Run cleanup on startup
cleanup_old_models()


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

    # Download model with optimized settings
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.bfloat16,  # Better compatibility than float16
        trust_remote_code=True,
        device_map="auto"  # Automatically place on GPU
    )

    # Tensorize and save model
    serializer = TensorSerializer(f"{TENSORIZED_PATH}/model.tensors")
    serializer.write_module(model)
    serializer.close()

    print(f"Model tensorized and saved in {time.time() - start:.2f}s")
    return model, tokenizer


def load_tensorized_model():
    """Load model from tensorized format (30-50% faster)."""
    print("[Model Loading] Starting tensorized model load...")
    start = time.time()

    print(f"[Model Loading] Loading tokenizer from {TOKENIZER_PATH}...")
    tokenizer_start = time.time()

    # Load tokenizer (fast)
    tokenizer = AutoTokenizer.from_pretrained(
        TOKENIZER_PATH, trust_remote_code=True)
    print(
        f"[Model Loading] Tokenizer loaded in {time.time() - tokenizer_start:.2f}s")

    # Load model structure with no initialization
    print("[Model Loading] Creating model structure...")
    structure_start = time.time()
    with no_init_or_tensor():
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            torch_dtype='auto',
            trust_remote_code=True
        )
    print(
        f"[Model Loading] Model structure created in {time.time() - structure_start:.2f}s")

    # Deserialize weights directly to GPU
    print(
        f"[Model Loading] Loading tensorized weights from {TENSORIZED_PATH}/model.tensors...")

    # Check file size for debugging
    import os
    file_size = os.path.getsize(f"{TENSORIZED_PATH}/model.tensors") / (1024**3)
    print(f"[Model Loading] Tensorized file size: {file_size:.2f} GB")

    weights_start = time.time()

    # Use lazy loading to reduce memory pressure
    deserializer = TensorDeserializer(
        f"{TENSORIZED_PATH}/model.tensors",
        plaid_mode=False,  # Disable plaid mode - sometimes slower on certain systems
        device="cuda" if torch.cuda.is_available() else "cpu"  # Load directly to GPU
    )
    deserializer.load_into_module(model)
    deserializer.close()

    read_speed = file_size / (time.time() - weights_start)
    print(
        f"[Model Loading] Weights loaded in {time.time() - weights_start:.2f}s (speed: {read_speed:.2f} GB/s)")

    # Move to GPU
    if torch.cuda.is_available():
        gpu_start = time.time()
        model = model.cuda()
        print(
            f"[Model Loading] Model moved to GPU in {time.time() - gpu_start:.2f}s")

    print(f"[Model Loading] Total model load time: {time.time() - start:.2f}s")
    return model, tokenizer


def initialize_fast():
    """Initialize model with optimized loading."""
    print(f"Checking for cached model at: {TENSORIZED_PATH}/model.tensors")

    # Check if tensorized model exists
    if os.path.exists(f"{TENSORIZED_PATH}/model.tensors"):
        print("Found cached tensorized model - loading from persistent storage")
        return load_tensorized_model()
    else:
        # First time - download and tensorize
        print("No cached model found - downloading and tensorizing (this will be cached for next time)")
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
            dummy_tokens = tokenizer(
                dummy_prompt, return_tensors="pt").to(model.device)
            with torch.no_grad():
                model.generate(**dummy_tokens, max_new_tokens=5)
            print("Warmup complete - model ready for inference")
        except Exception as e:
            print(f"Warmup failed (non-critical): {e}")

    return generator
