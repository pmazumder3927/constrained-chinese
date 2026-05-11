"""Word-level vocabulary constraints for Chinese causal-LM generation.

The naive way to constrain a model to a vocabulary is to mark every token whose
string form is not in the vocabulary as forbidden. That works for English. It
does not work for Chinese, because most Chinese words are multiple BPE tokens.
``解决`` ("solve") is the single jieba word the learner cares about, but Qwen
tokenises it as two tokens. Forbidding "non-vocab tokens" therefore forbids
half of every legal word.

The trick this module uses:

1. Take the set of allowed jieba words.
2. Decompose them into the set of allowed *characters* (plus punctuation).
3. A token is allowed iff every character its detokenised string contains is
   in that allowed-character set.

That keeps multi-token words emittable while still blocking out-of-vocab
characters. Final compliance is verified after generation by re-segmenting the
output with jieba and checking each segment against the allowed word set (with
the same "all characters allowed" fall-through for compound words formed from
known characters).
"""

from __future__ import annotations

import time
from collections.abc import Iterable
from dataclasses import dataclass, field

import torch
from transformers import PreTrainedTokenizerBase
from transformers.generation.logits_process import LogitsProcessor

# Allowed punctuation and whitespace. Generation should be able to produce any
# of these regardless of the lexical vocabulary.
PUNCTUATION: str = (
    "，。！？、；：“”‘’（）《》【】…—·〈〉『』「」"
    "〔〕〖〗〘〙〚〛￥§№☆★○●◎◇◆□■△▲※→←↑↓〓＃＆＠＼＾＿￣―♂♀"
    " \n\t\r"
)


@dataclass
class ChineseConstraint(LogitsProcessor):
    """A HuggingFace ``LogitsProcessor`` enforcing a Chinese word vocabulary.

    The constraint is character-derived: any token whose decoded string
    contains only allowed characters (vocabulary characters plus punctuation)
    is permitted. Disallowed tokens receive a large negative bias; allowed
    tokens receive a small positive bias to nudge sampling toward them.

    The boolean mask is precomputed once per vocabulary update so each call to
    ``__call__`` is a single tensor slice and assignment.

    Attributes:
        tokenizer:       The model's tokenizer.
        vocab_size:      The model's logit dimension (``model.config.vocab_size``).
        allowed_words:   Active jieba word set (informational; not used in the mask).
        allowed_chars:   Active character set (the actual masking criterion).
        allowed_mask:    Bool tensor of shape ``(vocab_size,)``, ``True`` where allowed.
        forbidden_bias:  Logit added to disallowed tokens (default very negative).
        allowed_bias:    Logit added to allowed tokens (default small positive).
    """

    tokenizer: PreTrainedTokenizerBase
    vocab_size: int
    allowed_words: set[str] = field(default_factory=set)
    forbidden_bias: float = -1e10
    allowed_bias: float = 0.1

    allowed_chars: set[str] = field(init=False, default_factory=set)
    allowed_mask: torch.Tensor = field(init=False, repr=False)
    _token_strings: list[str] = field(init=False, repr=False, default_factory=list)

    def __post_init__(self) -> None:
        self._token_strings = self._build_token_cache()
        self.update_vocabulary(self.allowed_words)

    # ------------------------------------------------------------------
    # Construction helpers
    # ------------------------------------------------------------------
    def _build_token_cache(self) -> list[str]:
        """Decode every token id in the model's logit dimension once.

        Batched ``batch_decode`` is roughly an order of magnitude faster than
        per-token ``decode`` on tokenizers backed by sentencepiece / tiktoken.
        """
        strings: list[str] = []
        batch = 1024
        for start in range(0, self.vocab_size, batch):
            end = min(start + batch, self.vocab_size)
            ids = [[tid] for tid in range(start, end)]
            try:
                strings.extend(self.tokenizer.batch_decode(ids, skip_special_tokens=False))
            except Exception:
                # Some tokenizers raise on unknown ids in a batch; fall back.
                for tid in range(start, end):
                    try:
                        strings.append(self.tokenizer.decode([tid], skip_special_tokens=False))
                    except Exception:
                        strings.append("")
        return strings

    # ------------------------------------------------------------------
    # Vocabulary management
    # ------------------------------------------------------------------
    def update_vocabulary(self, words: Iterable[str]) -> None:
        """Replace the current allowed-word set and recompute the token mask."""
        self.allowed_words = set(words)
        chars: set[str] = set(PUNCTUATION)
        for word in self.allowed_words:
            chars.update(word)
        self.allowed_chars = chars
        self.allowed_mask = self._compute_mask(chars)

    def add_words(self, words: Iterable[str]) -> None:
        """Extend the current vocabulary with additional words."""
        self.update_vocabulary(self.allowed_words | set(words))

    def _compute_mask(self, allowed_chars: set[str]) -> torch.Tensor:
        """Build the boolean ``(vocab_size,)`` allow-mask for the current chars."""
        mask = torch.zeros(self.vocab_size, dtype=torch.bool)
        for token_id, token_str in enumerate(self._token_strings):
            if not token_str:
                continue
            if all(ch in allowed_chars for ch in token_str):
                mask[token_id] = True
        return mask

    # ------------------------------------------------------------------
    # LogitsProcessor protocol
    # ------------------------------------------------------------------
    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        mask = self.allowed_mask
        if mask.device != scores.device:
            mask = mask.to(scores.device)
            self.allowed_mask = mask

        # Pad / truncate to scores' last dim if the model's effective logit
        # dimension drifted (rare, but happens with LoRA + resized embeds).
        n = scores.shape[-1]
        if mask.shape[0] != n:
            adjusted = torch.zeros(n, dtype=torch.bool, device=scores.device)
            cutoff = min(mask.shape[0], n)
            adjusted[:cutoff] = mask[:cutoff]
            mask = adjusted

        scores[..., ~mask] = self.forbidden_bias
        scores[..., mask] += self.allowed_bias
        return scores

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------
    def stats(self) -> dict[str, int | float]:
        """Return basic mask statistics for logging / sanity checks."""
        allowed = int(self.allowed_mask.sum().item())
        return {
            "vocab_size": self.vocab_size,
            "allowed_tokens": allowed,
            "blocked_tokens": self.vocab_size - allowed,
            "allowed_words": len(self.allowed_words),
            "allowed_chars": len(self.allowed_chars),
            "allow_ratio": allowed / self.vocab_size if self.vocab_size else 0.0,
        }


def build_constraint(
    tokenizer: PreTrainedTokenizerBase,
    model_vocab_size: int,
    words: Iterable[str],
    *,
    verbose: bool = False,
) -> ChineseConstraint:
    """Convenience factory: build a ``ChineseConstraint`` for a model + words.

    Pass ``model.config.vocab_size`` rather than ``len(tokenizer)`` — the two
    can differ (added special tokens, padding to multiple of 64).
    """
    t0 = time.perf_counter()
    constraint = ChineseConstraint(
        tokenizer=tokenizer,
        vocab_size=model_vocab_size,
        allowed_words=set(words),
    )
    if verbose:
        elapsed = time.perf_counter() - t0
        stats = constraint.stats()
        print(
            f"[constraint] built in {elapsed:.2f}s — "
            f"{stats['allowed_tokens']}/{stats['vocab_size']} tokens allowed "
            f"({stats['allow_ratio']:.1%}) for {stats['allowed_words']} words"
        )
    return constraint
