#!/usr/bin/env python3

import json
import requests
import argparse


def test_local():
    """Test the API locally using cerebrium run."""
    from main import run

    # Test 1: Custom vocabulary
    print("Test 1: Custom vocabulary")
    result = run(
        prompt="春天的花园里",
        vocabulary=["春天", "花", "园", "里", "美丽", "蝴蝶", "飞", "在"],
        target_words=["蝴蝶", "美丽"]
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


def test_remote(endpoint_url):
    """Test the deployed API endpoint."""

    # Test cases
    test_cases = [
        {
            "name": "Custom vocabulary with targets",
            "payload": {
                "prompt": "春天的花园里",
                "vocabulary": ["春天", "花", "园", "里", "美丽", "蝴蝶", "飞", "在", "看见", "很", "多"],
                "target_words": ["蝴蝶", "美丽"],
                "temperature": 0.9
            }
        }
    ]

    for test in test_cases:
        print(f"\n{test['name']}:")
        print(f"Request: {json.dumps(test['payload'], ensure_ascii=False)}")

        try:
            response = requests.post(
                endpoint_url,
                json=test['payload'],
                headers={"Content-Type": "application/json"}
            )
            response.raise_for_status()
            result = response.json()
            print(
                f"Response: {json.dumps(result, ensure_ascii=False, indent=2)}")
        except Exception as e:
            print(f"Error: {e}")


def main():
    parser = argparse.ArgumentParser(
        description="Test Chinese Story Generator API")
    parser.add_argument("--remote", type=str,
                        help="Remote endpoint URL for testing deployed API")
    args = parser.parse_args()

    if args.remote:
        print(f"Testing remote endpoint: {args.remote}")
        test_remote(args.remote)
    else:
        print("Testing locally...")
        test_local()


if __name__ == "__main__":
    main()
