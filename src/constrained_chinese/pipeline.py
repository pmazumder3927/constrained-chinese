"""Batch story generation for spaced-repetition vocabulary practice.

Given a target HSK level, the pipeline:

1. Loads the cumulative HSK vocabulary as ``known`` words.
2. Selects a small number of "new" words from the next HSK level.
3. Generates a constrained story per ``StoryRequest`` and validates output.
4. Optionally writes per-story JSON and a combined Markdown study sheet.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from constrained_chinese.generator import ConstrainedGenerator, GenerationResult
from constrained_chinese.vocabulary import VocabularyManager


@dataclass
class StoryRequest:
    """One story to generate."""

    prompt: str
    theme: str = "general"
    new_word_count: int = 3
    new_words: list[str] | None = None  # if provided, overrides random selection
    max_new_tokens: int = 200


@dataclass
class StoryPipeline:
    """End-to-end batch generator wrapping a ``ConstrainedGenerator``."""

    generator: ConstrainedGenerator
    vocab_manager: VocabularyManager = field(default_factory=VocabularyManager)
    seed: int | None = None

    def __post_init__(self) -> None:
        if self.seed is not None:
            random.seed(self.seed)

    def run(
        self,
        requests: list[StoryRequest],
        *,
        hsk_level: int = 4,
        output_dir: str | Path | None = None,
    ) -> list[GenerationResult]:
        """Generate one story per request and (optionally) write to disk."""
        known, new = self.vocab_manager.hsk_split(hsk_level)
        out_path = Path(output_dir) if output_dir is not None else None
        if out_path is not None:
            out_path.mkdir(parents=True, exist_ok=True)

        results: list[GenerationResult] = []
        for index, req in enumerate(requests, start=1):
            targets = req.new_words or _sample(new, req.new_word_count)
            self.generator.update_vocabulary(known | set(targets))
            result = self.generator.generate_with_targets(
                req.prompt,
                target_words=targets,
                max_new_tokens=req.max_new_tokens,
            )
            result.extra.update(
                {
                    "story_id": index,
                    "theme": req.theme,
                    "prompt": req.prompt,
                    "hsk_level": hsk_level,
                    "timestamp": datetime.utcnow().isoformat() + "Z",
                }
            )
            results.append(result)

            if out_path is not None and result.text:
                _write_json(out_path / f"story_{index:03d}.json", result)

        if out_path is not None:
            _write_summary(out_path / "batch_summary.json", results, hsk_level)

        return results

    @staticmethod
    def write_study_materials(results: list[GenerationResult], path: str | Path) -> None:
        """Render a Markdown study sheet for a batch of completed stories."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8") as f:
            f.write("# 中文故事学习材料 / Chinese Story Study Materials\n\n")
            for result in results:
                if not result.text:
                    continue
                meta = result.extra
                f.write(
                    f"## Story {meta.get('story_id', '?')} — {meta.get('theme', 'general')}\n\n"
                )
                f.write("### Story\n")
                f.write(result.text + "\n\n")
                if result.target_words:
                    f.write("### New vocabulary\n")
                    for w in result.target_words:
                        f.write(f"- {w}\n")
                    f.write("\n")
                f.write("### Stats\n")
                f.write(f"- Compliant: `{result.is_compliant}`\n")
                f.write(f"- Known ratio: {result.known_ratio:.1%}\n")
                f.write(f"- New ratio:   {result.new_ratio:.1%}\n")
                f.write(f"- Coverage:    {result.target_coverage:.1%}\n\n---\n\n")


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------
def _sample(pool: set[str], count: int) -> list[str]:
    if not pool:
        return []
    return random.sample(sorted(pool), k=min(count, len(pool)))


def _write_json(path: Path, result: GenerationResult) -> None:
    payload = {
        "text": result.text,
        "words": result.words,
        "is_compliant": result.is_compliant,
        "violations": result.violations,
        "target_words": result.target_words,
        "target_coverage": result.target_coverage,
        "known_ratio": result.known_ratio,
        "new_ratio": result.new_ratio,
        "generation_time": result.generation_time,
        "attempt": result.attempt,
        "metadata": result.extra,
    }
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def _write_summary(path: Path, results: list[GenerationResult], hsk_level: int) -> None:
    summary = {
        "generated_at": datetime.utcnow().isoformat() + "Z",
        "hsk_level": hsk_level,
        "story_count": len(results),
        "successful": sum(1 for r in results if r.text),
        "compliant": sum(1 for r in results if r.is_compliant),
    }
    with path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
