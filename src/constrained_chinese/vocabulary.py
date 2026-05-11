"""Vocabulary loading for HSK levels (and arbitrary word lists)."""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path

import jieba

# Default data location is the ``data/`` directory at the repository root.
_DEFAULT_DATA_DIR = Path(__file__).resolve().parents[2] / "data"


class VocabularyManager:
    """Loads cumulative HSK word lists and registers them with jieba.

    The bundled HSK files (``data/hsk-{1..6}.json``) are already cumulative:
    ``hsk-3.json`` contains all words from HSK 1, 2, and 3. Each level is
    loaded at most once and cached.

    Registering each loaded word with ``jieba.add_word`` ensures the segmenter
    treats multi-character vocabulary words as single units when validating
    generated output.
    """

    def __init__(self, data_dir: str | Path | None = None) -> None:
        self.data_dir = Path(data_dir) if data_dir is not None else _DEFAULT_DATA_DIR
        self._cache: dict[int, set[str]] = {}

    # ------------------------------------------------------------------
    # HSK helpers
    # ------------------------------------------------------------------
    def load_hsk_level(self, level: int) -> set[str]:
        """Load the cumulative word set for the given HSK level (1-6)."""
        if level in self._cache:
            return self._cache[level]

        path = self.data_dir / f"hsk-{level}.json"
        if not path.exists():
            raise FileNotFoundError(f"HSK level {level} not found at {path}")

        with path.open("r", encoding="utf-8") as f:
            entries = json.load(f)

        words: set[str] = set()
        for entry in entries:
            word = entry.get("simplified", "").strip()
            if not word:
                continue
            words.add(word)
            jieba.add_word(word)

        self._cache[level] = words
        return words

    def hsk_split(self, level: int) -> tuple[set[str], set[str]]:
        """Return ``(known, new)`` — known is up to ``level``, new is level+1."""
        known = self.load_hsk_level(level)
        new: set[str] = set()
        if level < 6:
            new = self.load_hsk_level(level + 1) - known
        return known, new

    # ------------------------------------------------------------------
    # Generic word lists
    # ------------------------------------------------------------------
    def register_words(self, words: Iterable[str]) -> set[str]:
        """Register an arbitrary iterable of words with jieba and return the set."""
        word_set: set[str] = set()
        for word in words:
            w = word.strip()
            if not w:
                continue
            word_set.add(w)
            jieba.add_word(w)
        return word_set

    def hsk_summary(self) -> dict[str, int]:
        """Counts at each HSK level — useful for logging in the README."""
        stats: dict[str, int] = {}
        previous: set[str] = set()
        for level in range(1, 7):
            try:
                vocab = self.load_hsk_level(level)
            except FileNotFoundError:
                continue
            stats[f"hsk{level}_total"] = len(vocab)
            stats[f"hsk{level}_new"] = len(vocab - previous)
            previous = vocab
        return stats
