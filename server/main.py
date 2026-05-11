"""Cerebrium entry point.

The container preloads the model once at startup and keeps it warm for each
request. The actual constrained-generation logic lives in
``constrained_chinese`` — this file is a thin RPC adapter.
"""

from __future__ import annotations

import time
from typing import Any

import torch

# --- Cold-start timing ------------------------------------------------------
COLD_START = time.time()


def _stamp(label: str) -> None:
    print(f"[{time.time() - COLD_START:5.2f}s] {label}")


_stamp("python started")
_stamp(f"torch cuda available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    _stamp(f"gpu: {torch.cuda.get_device_name(0)}")
    torch.cuda.init()
    _stamp("cuda initialised")

from server.fast_loader import load_model_fast

from constrained_chinese import ConstrainedGenerator, VocabularyManager

_stamp("imports complete")

# --- One-time model load ----------------------------------------------------
_model, _tokenizer = load_model_fast()
_generator = ConstrainedGenerator(_model, _tokenizer, vocabulary=set(), verbose=True)
_vocab_manager = VocabularyManager()
_stamp(f"generator ready (total startup: {time.time() - COLD_START:.2f}s)")


def run(
    prompt: str,
    vocabulary: list[str] | None = None,
    target_words: list[str] | None = None,
    hsk_level: int | None = None,
    max_tokens: int = 150,
    temperature: float = 0.8,
    top_p: float = 0.9,
    top_k: int = 40,
    repetition_penalty: float = 1.1,
    max_attempts: int = 2,
) -> dict[str, Any]:
    """Cerebrium endpoint: constrained Chinese story generation.

    Args:
        prompt:          Starting text (required).
        vocabulary:      Explicit allowed-word list. Mutually exclusive with
                         ``hsk_level``; if both omitted, defaults to HSK 1.
        target_words:    Words the generator should try to include.
        hsk_level:       HSK level 1-6 to use as the vocabulary set.
        max_tokens:      Maximum new tokens to generate.
        temperature:     Sampling temperature.
        top_p:           Nucleus sampling parameter.
        top_k:           Top-k sampling parameter.
        repetition_penalty: Repetition penalty.
        max_attempts:    Retry budget for ``generate_with_targets``.
    """
    if not prompt:
        return {"error": "prompt is required", "generated_text": ""}

    if vocabulary:
        word_set = set(vocabulary)
    elif hsk_level is not None:
        word_set = _vocab_manager.load_hsk_level(hsk_level)
    else:
        word_set = _vocab_manager.load_hsk_level(1)

    if target_words:
        word_set = word_set | set(target_words)

    _generator.update_vocabulary(word_set)

    t0 = time.perf_counter()
    try:
        if target_words:
            result = _generator.generate_with_targets(
                prompt=prompt,
                target_words=target_words,
                max_attempts=max_attempts,
                max_new_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                repetition_penalty=repetition_penalty,
            )
        else:
            result = _generator.generate(
                prompt=prompt,
                max_new_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                repetition_penalty=repetition_penalty,
            )
    except Exception as exc:  # pragma: no cover — surfaced to the caller
        print(f"generation failed: {exc}")
        return {
            "error": f"generation failed: {exc}",
            "generated_text": "",
            "generation_time": time.perf_counter() - t0,
        }

    return {
        "generated_text": result.text,
        "words": result.words,
        "word_count": len(result.words),
        "is_compliant": result.is_compliant,
        "violations": result.violations,
        "target_words_used": result.target_words,
        "target_coverage": result.target_coverage,
        "known_ratio": result.known_ratio,
        "new_ratio": result.new_ratio,
        "vocabulary_size": len(word_set),
        "attempts": result.attempt,
        "generation_time": time.perf_counter() - t0,
    }
