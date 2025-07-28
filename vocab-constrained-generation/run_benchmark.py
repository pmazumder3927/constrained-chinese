#!/usr/bin/env python3
"""Run the comprehensive benchmark with all features."""

import sys
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).parent))

from comprehensive_benchmark import run_comprehensive_benchmark
from utils.vocabulary import VocabularyManager


def main():
    """Run the benchmark and display results."""
    print("Starting comprehensive vocabulary-constrained generation benchmark...")
    print()
    
    # Check HSK vocabulary files
    vocab_manager = VocabularyManager()
    print("Checking HSK vocabulary files...")
    
    try:
        stats = vocab_manager.get_hsk_statistics()
        print("\nHSK Vocabulary Statistics:")
        for level in range(1, 7):
            level_words = stats.get(f'hsk{level}_words', 0)
            cumulative = stats.get(f'hsk{level}_cumulative', 0)
            print(f"  HSK {level}: {level_words:,} words (cumulative: {cumulative:,})")
    except Exception as e:
        print(f"Error loading vocabulary: {e}")
        return
    
    print("\n" + "="*60 + "\n")
    
    # Run the benchmark
    try:
        run_comprehensive_benchmark()
    except KeyboardInterrupt:
        print("\n\nBenchmark interrupted by user.")
    except Exception as e:
        print(f"\nError during benchmark: {e}")
        raise


if __name__ == "__main__":
    main()