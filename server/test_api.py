"""Smoke tests for the deployed Cerebrium endpoint.

Local mode imports ``run`` from ``main.py`` (loads the model). Remote mode
hits an HTTP endpoint instead — useful after ``cerebrium deploy``.

Usage::

    python server/test_api.py                       # local in-process
    python server/test_api.py --remote <endpoint>   # deployed instance
"""

from __future__ import annotations

import argparse
import time

import requests

from constrained_chinese import VocabularyManager

vocab_manager = VocabularyManager()

CASES = [
    {"level": 1, "prompt": "今天天气很好，", "target_words": ["公园", "朋友", "开心"]},
    {"level": 2, "prompt": "昨天我去了图书馆，", "target_words": ["学习", "考试", "准备"]},
    {"level": 3, "prompt": "春节快到了，", "target_words": ["传统", "庆祝", "团圆"]},
    {
        "level": 4,
        "prompt": "环境保护是现代社会的重要问题，",
        "target_words": ["污染", "改善", "责任"],
    },
    {"level": 5, "prompt": "随着科技的发展，", "target_words": ["创新", "智能", "便利"]},
    {"level": 6, "prompt": "在全球化的背景下，", "target_words": ["融合", "挑战", "机遇"]},
]


def _report(case: dict, payload: dict) -> None:
    print(f"\n=== HSK{case['level']} ===")
    print(f"prompt:    {case['prompt']}")
    print(f"targets:   {case['target_words']}")
    print(f"output:    {payload.get('generated_text', '<no text>')}")
    if "target_words_used" in payload:
        used = payload["target_words_used"]
        missed = [w for w in case["target_words"] if w not in used]
        print(f"used:      {used}")
        if missed:
            print(f"missed:    {missed}")
    if "generation_time" in payload:
        print(f"latency:   {payload['generation_time']:.2f}s")
    if "error" in payload:
        print(f"error:     {payload['error']}")


def test_local() -> None:
    """Run every HSK case in-process — this loads the model."""
    from main import run  # local import: heavy

    for case in CASES:
        vocab = list(vocab_manager.load_hsk_level(case["level"]))
        result = run(
            prompt=case["prompt"],
            vocabulary=vocab,
            target_words=case["target_words"],
            max_tokens=120,
        )
        _report(case, result)


def test_remote(endpoint: str, token: str | None = None) -> None:
    """POST each HSK case to a deployed endpoint."""
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    for case in CASES:
        payload = {
            "prompt": case["prompt"],
            "vocabulary": list(vocab_manager.load_hsk_level(case["level"])),
            "target_words": case["target_words"],
            "max_tokens": 120,
        }
        try:
            resp = requests.post(endpoint, json=payload, headers=headers, timeout=120)
            resp.raise_for_status()
            _report(case, resp.json())
        except Exception as exc:
            print(f"[HSK{case['level']}] request failed: {exc}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Test the Cerebrium endpoint.")
    parser.add_argument("--remote", help="Deployed endpoint URL")
    parser.add_argument("--token", help="Bearer token (if auth is enabled)")
    args = parser.parse_args()

    t0 = time.perf_counter()
    if args.remote:
        test_remote(args.remote, args.token)
    else:
        test_local()
    print(f"\ntotal time: {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
