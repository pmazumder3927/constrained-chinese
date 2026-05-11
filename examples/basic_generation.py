"""Minimal example: generate a short story constrained to HSK-1 + 3 target words.

Run::

    python examples/basic_generation.py

Requires a CUDA-enabled GPU (or a few minutes of patience on CPU).
"""

from __future__ import annotations

from constrained_chinese import ConstrainedGenerator, VocabularyManager


def main() -> None:
    vocab = VocabularyManager()
    known = vocab.load_hsk_level(1)

    # Three "new" words the model is required to use.
    target_words = ["公园", "散步", "开心"]

    # Register the new words so they're allowed by the constraint and recognised
    # by jieba for downstream validation.
    vocab.register_words(target_words)

    gen = ConstrainedGenerator.from_pretrained(
        "Qwen/Qwen3-4B",
        vocabulary=known | set(target_words),
        verbose=True,
    )

    result = gen.generate_with_targets(
        prompt="今天是星期天",
        target_words=target_words,
        max_new_tokens=180,
        max_attempts=3,
    )

    print("\n=== Generated story ===")
    print(result.text)
    print("\n=== Stats ===")
    print(f"compliant:        {result.is_compliant}")
    print(f"violations:       {result.violations}")
    print(f"target coverage:  {result.target_coverage:.0%}")
    print(f"target words hit: {result.target_words}")
    print(f"known/new ratio:  {result.known_ratio:.1%} / {result.new_ratio:.1%}")
    print(f"time:             {result.generation_time:.2f}s on attempt {result.attempt}")


if __name__ == "__main__":
    main()
