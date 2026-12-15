# constrained-chinese

qwen, but it's only allowed to write with the chinese words you already know.

- **vocab-locked decoding.** a huggingface `LogitsProcessor` puts a `-1e10` bias on every token containing a character outside your word list, so out-of-vocab characters don't get sampled.
- **word-level, not token-level.** most chinese words are several bpe tokens, so the usual "token must be in the vocab" mask forbids half of every legal word. this masks by allowed *characters* instead, then re-checks the output word by word with jieba.
- **built for i+1 reading.** hand it the words you know plus a few new ones; it retries with prompt rewrites until the new ones show up, and reports compliance, target coverage and known/new ratio.

```python
from constrained_chinese import ConstrainedGenerator, VocabularyManager

vocab = VocabularyManager()
known = vocab.load_hsk_level(1)             # bundled, cumulative hsk lists
new   = ["公园", "散步", "开心"]              # words to force into the story
vocab.register_words(new)

gen = ConstrainedGenerator.from_pretrained("Qwen/Qwen3-4B", vocabulary=known | set(new))
result = gen.generate_with_targets(prompt="今天是星期天", target_words=new, max_new_tokens=180)

print(result.text)
print(result.is_compliant, result.target_coverage, result.known_ratio)
```

## quickstart

```bash
pip install -e .
python examples/basic_generation.py    # hsk-1 + 3 target words
python examples/batch_pipeline.py      # 3 themed hsk-3 stories -> examples/output/
```

wants a cuda gpu (or a few minutes of patience on cpu). the model is pulled from huggingface on first run. no env vars.

## why this is not just "constrained decoding"

token-level constrained decoding (outlines, guidance, regex fsm masks) works token by token. for english that roughly lines up with words. for chinese it doesn't: `解决` ("solve") is one word to a learner and to jieba, but qwen tokenises it as two tokens. mask to "only tokens whose string is in the vocabulary" and you lose every word whose pieces aren't standalone vocab entries.

so instead:

1. take the set of allowed jieba words.
2. decompose them into the set of allowed **characters** (plus punctuation).
3. a token is allowed iff every character it decodes to is in that set.

multi-token words stay emittable, out-of-vocab characters stay blocked. after generation the text is re-segmented with jieba and validated at the **word** level, with a fall-through that accepts any compound built from allowed characters (chinese is happy to coin words from known morphemes).

the interesting code is [`src/constrained_chinese/constraints.py`](src/constrained_chinese/constraints.py). the boolean mask over the tokenizer vocab is precomputed once per vocabulary, so each generation step is a tensor slice and an assign. swapping the vocabulary (`generator.update_vocabulary(...)`) rebuilds the mask without reloading the model.

## what's here

- `src/constrained_chinese/` — `constraints.py` (the logits processor), `generator.py` (hf wrapper, retry + scoring), `pipeline.py` (batch stories, json + markdown study sheets), `vocabulary.py` (hsk loader, jieba registration)
- `data/` — hsk 1–6 word lists, cumulative: 511 entries at level 1 up to 5,384 at level 6. for anything else, pass your own list to `VocabularyManager.register_words(...)`
- `examples/` — the two scripts above
- `server/` — cerebrium deployment with tensorizer model loading, see [`server/README.md`](server/README.md). `pip install -e .[server]` for its extras

the examples use `Qwen/Qwen3-4B`; the server defaults to `Qwen/Qwen3-14B`.

## related

- [logit-test](https://github.com/pmazumder3927/logit-test) — scratch notebook from the same week: the naive exact-match version of the mask, which leaves 64 usable tokens on a 14-word test list
- [inclusion-bench](https://github.com/pmazumder3927/inclusion-bench) — how api models do at the same job with only a prompt

## license

mit — see [`LICENSE`](LICENSE).
