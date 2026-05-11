"""HuggingFace generator wrapping ``ChineseConstraint``.

The user-facing surface is intentionally small:

* ``ConstrainedGenerator.generate(...)``                – one constrained pass
* ``ConstrainedGenerator.generate_with_targets(...)``   – retry until target
                                                          words are included
* ``ConstrainedGenerator.update_vocabulary(...)``       – hot-swap vocabulary
                                                          (no constraint rebuild)

All public methods return ``GenerationResult`` dataclasses so callers can
inspect compliance, target-word coverage, and timing without re-segmenting.
"""

from __future__ import annotations

import re
import time
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

import jieba
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from constrained_chinese.constraints import PUNCTUATION, ChineseConstraint, build_constraint

# Words consisting only of these characters are skipped during compliance
# checking and word ratio calculation.
_PUNCT_RE = re.compile(f"^[{re.escape(PUNCTUATION)}]+$")


@dataclass
class GenerationResult:
    """Outcome of a single constrained-generation call."""

    text: str
    words: list[str]
    is_compliant: bool
    violations: list[str]
    target_words: list[str]
    target_coverage: float
    known_ratio: float
    new_ratio: float
    generation_time: float
    attempt: int = 1
    extra: dict[str, Any] = field(default_factory=dict)


class ConstrainedGenerator:
    """A causal-LM wrapper that emits only text in an allowed Chinese vocabulary.

    Args:
        model:            A HuggingFace ``AutoModelForCausalLM`` (loaded).
        tokenizer:        Its matching tokenizer.
        vocabulary:       Initial set of allowed jieba words.
        constraint:       Optionally inject a prebuilt ``ChineseConstraint``
                          (advanced; useful for sharing one mask across
                          multiple generators).
    """

    def __init__(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizerBase,
        vocabulary: Iterable[str],
        *,
        constraint: ChineseConstraint | None = None,
        verbose: bool = False,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer

        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        vocab_size = getattr(model.config, "vocab_size", len(tokenizer))
        self.constraint = constraint or build_constraint(
            tokenizer, vocab_size, vocabulary, verbose=verbose
        )

        jieba.initialize()
        for word in self.constraint.allowed_words:
            jieba.add_word(word)

    # ------------------------------------------------------------------
    # Class constructors
    # ------------------------------------------------------------------
    @classmethod
    def from_pretrained(
        cls,
        model_name: str,
        vocabulary: Iterable[str],
        *,
        torch_dtype: str | torch.dtype = "auto",
        device_map: str | dict | None = "auto",
        trust_remote_code: bool = True,
        verbose: bool = False,
    ) -> ConstrainedGenerator:
        """Load a model and tokenizer by name and return a ready generator."""
        if verbose:
            print(f"[generator] loading {model_name}...")
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=trust_remote_code)
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch_dtype,
            device_map=device_map,
            trust_remote_code=trust_remote_code,
        )
        return cls(model, tokenizer, vocabulary, verbose=verbose)

    # ------------------------------------------------------------------
    # Vocabulary updates
    # ------------------------------------------------------------------
    @property
    def vocabulary(self) -> set[str]:
        return self.constraint.allowed_words

    def update_vocabulary(self, words: Iterable[str]) -> None:
        """Replace the allowed-word set. The token-level mask is recomputed."""
        word_set = set(words)
        self.constraint.update_vocabulary(word_set)
        for word in word_set:
            jieba.add_word(word)

    def add_words(self, words: Iterable[str]) -> None:
        """Append additional words without dropping the existing vocabulary."""
        word_set = set(words)
        self.constraint.add_words(word_set)
        for word in word_set:
            jieba.add_word(word)

    # ------------------------------------------------------------------
    # Generation
    # ------------------------------------------------------------------
    def generate(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 200,
        temperature: float = 0.8,
        top_p: float = 0.9,
        top_k: int = 40,
        repetition_penalty: float = 1.1,
        target_words: list[str] | None = None,
    ) -> GenerationResult:
        """Single constrained generation pass."""
        t0 = time.perf_counter()
        inputs = self.tokenizer(prompt, return_tensors="pt")
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                do_sample=True,
                repetition_penalty=repetition_penalty,
                logits_processor=[self.constraint],
                pad_token_id=self.tokenizer.pad_token_id,
            )

        full = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        text = full[len(prompt) :].strip() if full.startswith(prompt) else full.strip()
        elapsed = time.perf_counter() - t0
        return self._build_result(text, target_words or [], elapsed)

    def generate_with_targets(
        self,
        prompt: str,
        target_words: list[str],
        *,
        max_attempts: int = 3,
        prompt_strategy: str = "instruct",
        **generate_kwargs: Any,
    ) -> GenerationResult:
        """Generate, retrying with prompt rewrites until target words appear.

        ``prompt_strategy`` controls how the prompt is augmented per attempt:

        * ``"instruct"``  – prepend a Chinese instruction listing target words
        * ``"continuation"`` – seed the model by appending a phrase that
                               naturally introduces one target word
        * ``"raw"``        – pass the prompt through unchanged
        """
        best: GenerationResult | None = None
        for attempt in range(max_attempts):
            augmented = _augment_prompt(prompt, target_words, attempt, prompt_strategy)
            # Bump temperature slightly each retry to escape repeating failures.
            kwargs = dict(generate_kwargs)
            base_temp = kwargs.get("temperature", 0.8)
            kwargs["temperature"] = min(1.1, base_temp + 0.1 * attempt)

            result = self.generate(augmented, target_words=target_words, **kwargs)
            result.attempt = attempt + 1
            if best is None or _score(result) > _score(best):
                best = result
            if result.is_compliant and result.target_coverage >= 1.0:
                return result

        assert best is not None
        return best

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------
    def _build_result(self, text: str, target_words: list[str], elapsed: float) -> GenerationResult:
        words = [w for w in jieba.cut(text) if w.strip() and not _PUNCT_RE.match(w)]
        allowed_words = self.constraint.allowed_words
        allowed_chars = self.constraint.allowed_chars

        violations: list[str] = []
        known_count = 0
        new_count = 0
        new_set = set(target_words)
        for word in words:
            if word in new_set:
                new_count += 1
                continue
            if word in allowed_words:
                known_count += 1
                continue
            if all(ch in allowed_chars for ch in word):
                # Compound word built from allowed characters — accept it.
                known_count += 1
                continue
            violations.append(word)

        total = max(len(words), 1)
        target_used = [w for w in target_words if w in text]
        coverage = len(target_used) / len(target_words) if target_words else 1.0

        return GenerationResult(
            text=text,
            words=words,
            is_compliant=not violations,
            violations=violations,
            target_words=target_used,
            target_coverage=coverage,
            known_ratio=known_count / total,
            new_ratio=new_count / total,
            generation_time=elapsed,
        )


# ----------------------------------------------------------------------
# Prompt augmentation
# ----------------------------------------------------------------------
_INSTRUCT_TEMPLATES: tuple[str, ...] = (
    "请写一个中文小故事，必须自然地包含以下词语：{words}。\n故事开始：\n{prompt}",
    "请写一个中文小故事。注意：必须使用这些词语：{words}\n"
    "每个词都要自然地融入故事中。\n故事开始：{prompt}\n记住使用：{words}。",
    "用以下词语写故事：{words}\n开头：{prompt}\n继续写，确保包含所有词语（{words}）：",
)


def _augment_prompt(prompt: str, target_words: list[str], attempt: int, strategy: str) -> str:
    if not target_words or strategy == "raw":
        return prompt
    joined = "、".join(target_words)
    if strategy == "continuation":
        return f"{prompt}我们在{target_words[0]}里"
    if strategy == "instruct":
        template = _INSTRUCT_TEMPLATES[min(attempt, len(_INSTRUCT_TEMPLATES) - 1)]
        return template.format(words=joined, prompt=prompt)
    raise ValueError(f"unknown prompt strategy: {strategy!r}")


def _score(result: GenerationResult) -> float:
    """Heuristic for selecting the best retry — coverage dominates compliance."""
    return result.target_coverage * (1.0 if result.is_compliant else 0.5)
