#!/usr/bin/env python3

import json
import requests
import argparse
from vocabulary import VocabularyManager

vocab_manager = VocabularyManager()


def test_local():
    """Test the API locally using cerebrium run."""
    from main import run

    # Test 1: HSK1
    print("Test 1: HSK1")
    result = run(
        prompt="春天的花园里",
        vocabulary=["春天", "花", "园", "里", "美丽", "蝴蝶", "飞", "在"],
        target_words=["蝴蝶", "美丽"]
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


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
            "name": "HSK2",
            "payload": {
                "prompt": "春天的花园里",
                "vocabulary": list(vocab_manager.load_hsk_level(2)),
                "target_words": ["蝴蝶", "美丽"],
                "temperature": 0.9
            }
        },
        {
            "name": "HSK3",
            "payload": {
                "prompt": "春天的花园里",
                "vocabulary": list(vocab_manager.load_hsk_level(3)),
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

    if args.remote:
        print(f"Testing remote endpoint: {args.remote}")
        test_remote(args.remote, args.token)
    else:
        print("Testing locally...")
        test_local()


if __name__ == "__main__":
    main()
