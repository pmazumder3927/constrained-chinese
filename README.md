# constrained-chinese

Word-level vocabulary-constrained Chinese text generation for spaced-repetition
language learning. The model can only emit characters drawn from a chosen
vocabulary, and is steered to include a small set of *new* words inside an
otherwise *known* text — the language-learning equivalent of an `i+1` flashcard.

## Why this is not just "constrained decoding"

Standard token-level constrained decoding (Outlines, Guidance, regex
finite-state masks) works token-by-token. For English, that lines up with words.
For Chinese, it does not. Most Chinese words are **multiple BPE tokens** in a
modern tokenizer:

```
解决  ("solve")    →  ['解', '决']         (2 tokens, 1 jieba word)
图书馆 ("library")  →  ['图书', '馆']        (2 tokens, 1 jieba word)
朋友  ("friend")    →  ['朋友']             (1 token,  1 jieba word)
```

If you mask the logits to "only tokens whose string is in the vocabulary," you
lose every word whose component tokens don't independently occur as standalone
vocab entries — i.e. most of them.

This repo solves that with a different trick:

1. Take the set of allowed jieba words.
2. Decompose them into the set of allowed **characters** (plus punctuation).
3. A token is allowed iff every character it decodes to is in that character set.

That keeps multi-token words emittable while still hard-blocking out-of-vocab
characters. After generation, the output is re-segmented with jieba and
validated at the **word** level (with a fall-through that accepts any
compound built from allowed characters — Chinese is happy to coin new words
from known morphemes).

## Quick example

```python
from constrained_chinese import ConstrainedGenerator, VocabularyManager

vocab = VocabularyManager()
known = vocab.load_hsk_level(2)           # ~300 cumulative HSK-2 words
new   = ["公园", "散步", "开心"]            # words to force into the output

gen = ConstrainedGenerator.from_pretrained(
    "Qwen/Qwen3-4B",
    vocabulary=known | set(new),
)

result = gen.generate_with_targets(
    prompt="今天是星期天",
    target_words=new,
    max_new_tokens=180,
    max_attempts=3,
)

print(result.text)
# 今天是星期天，妈妈带我去公园散步。我们看到了很多花和树，
# 大家都很开心。我跑得很快，妈妈说我像一只小鸟。...

print(result.target_words, result.target_coverage)  # ['公园', '散步', '开心'] 1.0
print(result.is_compliant, result.known_ratio)      # True 0.94
```

## How it works

```
┌──────────────┐    ┌─────────────────┐    ┌──────────────────┐    ┌────────┐
│ HSK / custom │───▶│ jieba.add_word  │───▶│ allowed chars =  │    │  Qwen  │
│ vocabulary   │    │ register words  │    │  ⋃ word chars +  │    │ causal │
└──────────────┘    └─────────────────┘    │  punctuation     │    │   LM   │
                                           └────────┬─────────┘    └───┬────┘
                                                    │                  │
                                                    ▼                  ▼
                                           ┌──────────────────┐    ┌────────┐
                                           │ ChineseConstraint│───▶│ logits │
                                           │ (LogitsProcessor)│    │  mask  │
                                           └────────┬─────────┘    └───┬────┘
                                                    │                  │
                                                    ▼                  ▼
                                           ┌──────────────────┐    ┌────────┐
                                           │ jieba post-      │◀───│  text  │
                                           │ validation       │    │ output │
                                           └──────────────────┘    └────────┘
```

The interesting code is in
[`src/constrained_chinese/constraints.py`](src/constrained_chinese/constraints.py).
The constraint precomputes a single `(vocab_size,)` boolean mask the first
time it sees a vocabulary, then each generation step is one tensor slice plus
one assign — no per-step Python work. Hot-swapping the vocabulary
(`generator.update_vocabulary(...)`) rebuilds the mask in one pass over the
tokenizer cache; no FSM compilation, no re-loading the model.

## Repository layout

```
src/constrained_chinese/
  constraints.py        # the LogitsProcessor — the interesting bit
  generator.py          # HF wrapper, retry/scoring logic
  pipeline.py           # batch story generation + JSON/MD output
  vocabulary.py         # HSK loader, jieba registration

examples/
  basic_generation.py   # 10-line API demo
  batch_pipeline.py     # 3 themed stories with study-sheet output

data/                   # bundled HSK 1-6 word lists (cumulative)
server/                 # Cerebrium deployment + tensorizer cold-start tricks
```

## Install

```bash
pip install -e .                # local install (preferred — the package is in src/)
pip install -e .[server]        # also pulls tensorizer + requests for the deploy
```

The bundled HSK files cover levels 1-6. Plug in any other word list by passing
it to `VocabularyManager.register_words(...)` or building a
`ChineseConstraint` directly.

## Tested with

`Qwen/Qwen3-4B` (default) and `Qwen/Qwen3-14B` (the server config). Any
HuggingFace causal-LM whose tokenizer can `batch_decode` per-id should work;
character-level tokenizers are pointless (the constraint becomes a no-op), but
BPE / SentencePiece / tiktoken are all fine.

## License

MIT — see [`LICENSE`](LICENSE).
