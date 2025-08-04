#!/usr/bin/env python3

import json
import time
import requests
import argparse
from vocabulary import VocabularyManager

vocab_manager = VocabularyManager()


def test_local():
    """Test the API locally using cerebrium run."""
    from main import run

    # Test all HSK levels
    test_cases = [
        {
            "level": 1,
            "prompt": "今天天气很好，",
            "target_words": ["公园", "朋友", "开心"]
        },
        {
            "level": 2,
            "prompt": "昨天我去了图书馆，",
            "target_words": ["学习", "考试", "准备"]
        },
        {
            "level": 3,
            "prompt": "春节快到了，",
            "target_words": ["传统", "庆祝", "团圆"]
        },
        {
            "level": 4,
            "prompt": "环境保护是现代社会的重要问题，",
            "target_words": ["污染", "改善", "责任"]
        },
        {
            "level": 5,
            "prompt": "随着科技的发展，",
            "target_words": ["创新", "智能", "便利"]
        },
        {
            "level": 6,
            "prompt": "在全球化的背景下，",
            "target_words": ["融合", "挑战", "机遇"]
        }
    ]
    
    for test in test_cases:
        print(f"\n{'='*60}")
        print(f"Test HSK{test['level']}")
        print(f"{'='*60}")
        
        # Load vocabulary for this HSK level
        vocabulary = list(vocab_manager.load_hsk_level(test['level']))
        
        print(f"Vocabulary size: {len(vocabulary)} words")
        print(f"Prompt: {test['prompt']}")
        print(f"Target words: {', '.join(test['target_words'])}")
        
        start_time = time.time()
        result = run(
            prompt=test['prompt'],
            vocabulary=vocabulary,
            target_words=test['target_words'],
            max_tokens=150,
            temperature=0.8
        )
        generation_time = time.time() - start_time
        
        print(f"\nGenerated text:")
        print(result.get('generated_text', 'No text generated'))
        print(f"\nGeneration time: {generation_time:.2f}s")
        
        if 'error' in result:
            print(f"Error: {result['error']}")


def test_remote(endpoint_url, auth_token=None):
    """Test the deployed API endpoint."""

    # Test cases
    test_cases = [
        {
            "name": "HSK1",
            "payload": {
                "prompt": "春天的花园里",
                "vocabulary": list(vocab_manager.load_hsk_level(1)),
                "target_words": ["蝴蝶", "美丽"],
                "temperature": 0.9
            }
        },
        {
            "name": "HSK4",
            "payload": {
                "prompt": "春天的花园里",
                "vocabulary": list(vocab_manager.load_hsk_level(4)),
                "target_words": ["蝴蝶", "美丽"],
                "temperature": 0.9
            }
        },
        {
            "name": "HSK6",
            "payload": {
                "prompt": "春天的花园里",
                "vocabulary": list(vocab_manager.load_hsk_level(6)),
                "target_words": ["蝴蝶", "美丽"],
                "temperature": 0.9
            }
        }
    ]

    headers = {"Content-Type": "application/json"}
    if auth_token:
        headers["Authorization"] = f"Bearer {auth_token}"

    for test in test_cases:
        print(f"\n{test['name']}:")
        print(f"Request: {json.dumps(test['payload'], ensure_ascii=False)}")

        try:
            response = requests.post(
                endpoint_url,
                json=test['payload'],
                headers=headers
            )
            response.raise_for_status()
            result = response.json()
            print(
                f"Response: {json.dumps(result, ensure_ascii=False, indent=2)}")
        except Exception as e:
            print(f"Error: {e}")
            if hasattr(e, 'response') and e.response is not None:
                print(f"Response text: {e.response.text}")


def main():
    parser = argparse.ArgumentParser(
        description="Test Chinese Story Generator API")
    parser.add_argument("--remote", type=str,
                        help="Remote endpoint URL for testing deployed API")
    parser.add_argument("--token", type=str,
                        help="Authorization token for API")
    args = parser.parse_args()

    start_time = time.time()

    if args.remote:
        print(f"Testing remote endpoint: {args.remote}")
        test_remote(args.remote, args.token)
    else:
        print("Testing locally...")
        test_local()

    end_time = time.time()
    print(f"Time taken: {end_time - start_time} seconds")


if __name__ == "__main__":
    main()
