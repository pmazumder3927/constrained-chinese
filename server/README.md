# Cerebrium server

GPU-backed HTTP wrapper around the `constrained_chinese` package. The model
preloads once during container init; each request just updates the
vocabulary and runs `generate_with_targets`.

## Deploy

```bash
pip install cerebrium && cerebrium login
cd server && cerebrium deploy
```

The first cold boot downloads the model from HuggingFace and re-serialises
it with [tensorizer](https://github.com/coreweave/tensorizer) into
`/persistent-storage/models/`. Subsequent boots load the tensorized weights
directly to GPU (~30-50% faster than `from_pretrained`). The active model is
controlled by `MODEL_NAME` in `fast_loader.py` (default `Qwen/Qwen3-14B`).

## Request

`POST https://api.cortex.cerebrium.ai/v4/{project-id}/chinese-story-generator/run`

```json
{
  "prompt": "今天天气很好，",
  "hsk_level": 2,
  "target_words": ["朋友", "高兴"],
  "max_tokens": 150,
  "temperature": 0.8,
  "max_attempts": 2
}
```

`vocabulary` and `hsk_level` are mutually exclusive; `vocabulary` takes
precedence if both are sent.

## Response

```json
{
  "generated_text": "今天天气很好，我和朋友一起去公园玩。我们都很高兴...",
  "words": ["今天", "天气", ...],
  "is_compliant": true,
  "violations": [],
  "target_words_used": ["朋友", "高兴"],
  "target_coverage": 1.0,
  "known_ratio": 0.98,
  "new_ratio": 0.02,
  "vocabulary_size": 300,
  "attempts": 1,
  "generation_time": 2.34
}
```

## Local testing

```bash
python server/test_api.py                       # runs every HSK case in-process
python server/test_api.py --remote <endpoint>   # hits a deployed instance
```

## Hardware

`ADA_L4` (24 GB VRAM) is sized for Qwen3-14B in bf16. Drop to `T4` or
`A10` for the 4B / 7B variants.

## Cost notes

- `min_replicas = 0` — pay only for warm-time, but each cold start eats
  one boot's worth of tensorizer load (~10-15 s once the cache is hot).
- Set `min_replicas = 1` for latency-sensitive use; you'll pay full-time.
