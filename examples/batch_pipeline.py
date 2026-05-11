"""Batch generation: three themed HSK-3 stories with new words from HSK-4.

Outputs go to ``examples/output/``. Re-run with a different ``seed`` for
different stories.
"""

from __future__ import annotations

from constrained_chinese import (
    ConstrainedGenerator,
    StoryPipeline,
    StoryRequest,
    VocabularyManager,
)


def main() -> None:
    vocab = VocabularyManager()
    known, _ = vocab.hsk_split(3)

    gen = ConstrainedGenerator.from_pretrained(
        "Qwen/Qwen3-4B",
        vocabulary=known,
        verbose=True,
    )
    pipeline = StoryPipeline(generator=gen, vocab_manager=vocab, seed=42)

    requests = [
        StoryRequest(prompt="早上，小明的妈妈", theme="family", new_word_count=3),
        StoryRequest(prompt="在教室里", theme="school", new_word_count=4),
        StoryRequest(prompt="春天的公园里", theme="nature", new_word_count=3),
    ]

    results = pipeline.run(requests, hsk_level=3, output_dir="examples/output")
    pipeline.write_study_materials(results, "examples/output/study_materials.md")

    for r in results:
        print(
            f"[story {r.extra['story_id']}] "
            f"theme={r.extra['theme']!r} "
            f"compliant={r.is_compliant} "
            f"coverage={r.target_coverage:.0%} "
            f"({r.generation_time:.1f}s)"
        )


if __name__ == "__main__":
    main()
