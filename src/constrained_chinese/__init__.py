"""Word-level constrained Chinese text generation.

Most "constrained generation" demos work at the BPE-token level. That breaks
Chinese text, because most Chinese words are multiple tokens. This package
constrains generation by checking whether every character a token decodes to
belongs to a character set derived from a jieba-segmented vocabulary, then
validates output with jieba on the way out.

Public API:
    VocabularyManager      load HSK or arbitrary word lists
    ChineseConstraint      compile a vocabulary into a token-level mask
    ConstrainedGenerator   wrap a HF causal-LM with the constraint above
    StoryPipeline          higher-level batch story generation helpers
"""

from constrained_chinese.constraints import ChineseConstraint
from constrained_chinese.generator import ConstrainedGenerator, GenerationResult
from constrained_chinese.pipeline import StoryPipeline, StoryRequest
from constrained_chinese.vocabulary import VocabularyManager

__all__ = [
    "ChineseConstraint",
    "ConstrainedGenerator",
    "GenerationResult",
    "StoryPipeline",
    "StoryRequest",
    "VocabularyManager",
]
