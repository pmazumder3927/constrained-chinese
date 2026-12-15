# constrained-chinese

generates chinese stories with qwen using only words from a given list (e.g. hsk 1), plus a few new target words you want the story to include.

most chinese words are several bpe tokens (`解决` is two tokens in qwen), so masking to "tokens that are in the word list" blocks most real words. instead this turns the word list into a set of allowed characters, and a token is allowed if every character in it is in that set. after generation the text is split with jieba and checked word by word. the logits processor is in [`src/constrained_chinese/constraints.py`](src/constrained_chinese/constraints.py).

```python
from constrained_chinese import ConstrainedGenerator, VocabularyManager

vocab = VocabularyManager()
known = vocab.load_hsk_level(1)
new = ["公园", "散步", "开心"]   # words the story has to use
vocab.register_words(new)

gen = ConstrainedGenerator.from_pretrained("Qwen/Qwen3-4B", vocabulary=known | set(new))
result = gen.generate_with_targets(prompt="今天是星期天", target_words=new, max_new_tokens=180)

print(result.text)
print(result.is_compliant, result.target_coverage, result.known_ratio)
```

if the target words don't show up it retries with a reworded prompt (`max_attempts`, default 3).

## running it

```bash
pip install -e .
python examples/basic_generation.py   # hsk 1 + 3 target words
python examples/batch_pipeline.py     # 3 hsk 3 stories, written to examples/output/
```

needs a cuda gpu, or a few minutes of patience on cpu. the model downloads from huggingface on first run.

`data/` has cumulative hsk 1-6 word lists. for any other list, pass it to `VocabularyManager.register_words(...)`.

`server/` is a cerebrium deployment (`pip install -e .[server]`, see [`server/README.md`](server/README.md)). it defaults to `Qwen/Qwen3-14B`.

related: [logit-test](https://github.com/pmazumder3927/logit-test) is the earlier naive version of the mask, and [inclusion-bench](https://github.com/pmazumder3927/inclusion-bench) tests api models on the same task with just a prompt.

MIT license.
