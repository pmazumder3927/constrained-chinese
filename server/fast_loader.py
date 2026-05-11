"""Fast model loading for Cerebrium cold-start optimization.

The first deploy downloads the model and re-serialises it with ``tensorizer``;
subsequent boots load the tensorized weights directly to GPU, which is roughly
30-50% faster than a stock ``from_pretrained`` cold start.
"""

from __future__ import annotations

import os
import shutil
import time
from pathlib import Path

import torch
from tensorizer import TensorDeserializer, TensorSerializer
from tensorizer.utils import no_init_or_tensor
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerBase

# Cerebrium mounts persistent storage at /persistent-storage.
STORAGE_PATH = Path("/persistent-storage")
MODEL_NAME = os.environ.get("MODEL_NAME", "Qwen/Qwen3-14B")

_SAFE_NAME = MODEL_NAME.replace("/", "-").lower()
_TENSOR_PATH = STORAGE_PATH / "models" / f"{_SAFE_NAME}-tensorized"
_TOKENIZER_PATH = STORAGE_PATH / "models" / f"{_SAFE_NAME}-tokenizer"


def _stamp(label: str, since: float | None = None) -> None:
    if since is not None:
        print(f"[loader] {label} in {time.perf_counter() - since:.2f}s")
    else:
        print(f"[loader] {label}")


def _cleanup_other_models() -> None:
    """Drop any cached model that isn't ``MODEL_NAME`` to reclaim disk."""
    models_dir = STORAGE_PATH / "models"
    if not models_dir.exists():
        return
    for entry in models_dir.iterdir():
        if _SAFE_NAME in entry.name.lower():
            continue
        _stamp(f"removing stale cache: {entry.name}")
        try:
            if entry.is_dir():
                shutil.rmtree(entry)
            else:
                entry.unlink()
        except OSError as exc:
            _stamp(f"cleanup failed (non-fatal): {exc}")


def _download_and_tensorize() -> tuple[torch.nn.Module, PreTrainedTokenizerBase]:
    """First-boot path: pull the model from HF and serialise it locally."""
    _stamp("downloading + tensorizing (first boot)")
    t0 = time.perf_counter()

    _TENSOR_PATH.mkdir(parents=True, exist_ok=True)
    _TOKENIZER_PATH.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    tokenizer.save_pretrained(_TOKENIZER_PATH)

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        device_map="auto",
    )

    serializer = TensorSerializer(str(_TENSOR_PATH / "model.tensors"))
    serializer.write_module(model)
    serializer.close()

    _stamp("download + tensorize", since=t0)
    return model, tokenizer


def _load_tensorized() -> tuple[torch.nn.Module, PreTrainedTokenizerBase]:
    """Warm-boot path: load the previously tensorized weights."""
    _stamp("loading tensorized model")
    t0 = time.perf_counter()

    tokenizer = AutoTokenizer.from_pretrained(_TOKENIZER_PATH, trust_remote_code=True)

    with no_init_or_tensor():
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME, torch_dtype="auto", trust_remote_code=True
        )

    deserializer = TensorDeserializer(
        str(_TENSOR_PATH / "model.tensors"),
        plaid_mode=False,
        device="cuda" if torch.cuda.is_available() else "cpu",
    )
    deserializer.load_into_module(model)
    deserializer.close()

    if torch.cuda.is_available():
        model = model.cuda()

    _stamp("tensorized load", since=t0)
    return model, tokenizer


def load_model_fast() -> tuple[torch.nn.Module, PreTrainedTokenizerBase]:
    """Either load from the tensorized cache or do a one-time conversion."""
    STORAGE_PATH.joinpath("models").mkdir(parents=True, exist_ok=True)
    _cleanup_other_models()

    if (_TENSOR_PATH / "model.tensors").exists():
        return _load_tensorized()
    return _download_and_tensorize()
