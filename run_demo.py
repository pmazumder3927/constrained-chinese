#!/usr/bin/env python3
import os
from chinese_story_generator import ChineseStoryGenerator
from story_pipeline import StoryPipeline
from test_accuracy import AccuracyTester
from vocabulary import VocabularyManager


def print_header(title):
    print("\n" + "="*60)
    print(f"  {title}")
    print("="*60 + "\n")


def demo_basic_generation():
    print_header("1. BASIC STORY GENERATION")

    generator = ChineseStoryGenerator()
    vocab_manager = VocabularyManager()

    # Load HSK1 vocabulary (inclusive)
    vocab_set = vocab_manager.load_cumulative_hsk(1)
    vocab = {
        'all': vocab_set,
        'known': vocab_set,
        'unknown': set()
    }

    print(f"Loaded vocabulary: {len(vocab['all'])} words")

    # Generate a simple story
    result = generator.generate_with_forced_words(
        prompt="今天是星期天",
        known_words=vocab['all'],
        new_words=["公园", "散步", "开心"],
        max_length=150,
        target_new_ratio=0.05
    )

    print(f"\nPrompt: 今天是星期天")
    print(f"Required new words: 公园, 散步, 开心")
    print(f"\nGenerated story:")
    print("-" * 40)
    print(result['text'])
    print("-" * 40)
    print(f"\n✓ Vocabulary compliant: {result['is_compliant']}")
    print(f"✓ New words used: {', '.join(result['new_words_used'])}")
    print(
        f"✓ Word ratios - Known: {result['ratios']['known_ratio']:.1%}, New: {result['ratios']['new_ratio']:.1%}")
    print(f"✓ Generation time: {result['generation_time']:.2f}s")


def demo_pipeline():
    print_header("2. STORY GENERATION PIPELINE")

    pipeline = StoryPipeline()

    # Create a batch of themed stories
    story_configs = [
        {
            'prompt': '早上，小明的妈妈',
            'theme': 'family',
            'new_word_count': 3,
            'min_length': 100,
            'max_length': 150
        },
        {
            'prompt': '在教室里',
            'theme': 'school',
            'new_word_count': 4,
            'min_length': 120,
            'max_length': 180
        }
    ]

    print("Generating themed stories...")
    results = pipeline.generate_story_batch(
        story_configs=story_configs,
        vocab_level='hsk1',
        output_dir='demo_stories'
    )

    # Create study materials
    pipeline.create_study_materials(results, 'demo_study_materials.md')

    print("\n✓ Stories saved to: demo_stories/")
    print("✓ Study materials saved to: demo_study_materials.md")


def demo_accuracy_testing():
    print_header("3. ACCURACY TESTING")

    tester = AccuracyTester()

    print("Running accuracy tests on HSK1 vocabulary...")
    print("This may take a few minutes...\n")

    # Run tests
    results = tester.run_comprehensive_test(
        vocab_level="hsk1",
        num_stories=3,  # Small number for demo
        new_words_per_story=3
    )

    # Save report
    tester.save_test_report(results, "demo_accuracy_report.json")


def main():
    print("\nCHINESE STORY GENERATOR DEMO\n")
    
    # Run all demos
    try:
        demo_basic_generation()
        demo_pipeline()
        demo_accuracy_testing()
    except Exception as e:
        print(f"\nError during demo: {e}")
    
    print("\n" + "="*60)
    print("Demo completed! Check the generated files:")
    print("  - demo_stories/          : Generated stories")
    print("  - demo_study_materials.md : Study materials")
    print("  - demo_accuracy_report.json : Accuracy test results")
    print("="*60)


if __name__ == "__main__":
    main()