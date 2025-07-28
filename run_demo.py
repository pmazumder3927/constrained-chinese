#!/usr/bin/env python3
"""Demo script showcasing all features of the vocabulary-constrained story generator."""

import os
import sys
from datetime import datetime
from chinese_story_generator import ChineseStoryGenerator
from story_pipeline import StoryPipeline
from test_accuracy import AccuracyTester
from evaluation_metrics import EvaluationMetrics
from vocabulary import VocabularyManager


def print_header(title):
    """Print formatted section header."""
    print("\n" + "="*60)
    print(f"  {title}")
    print("="*60 + "\n")


def demo_basic_generation():
    """Demonstrate basic story generation with constraints."""
    print_header("1. BASIC STORY GENERATION")
    
    generator = ChineseStoryGenerator()
    vocab_manager = VocabularyManager()
    
    # Load HSK3 vocabulary
    vocab = vocab_manager.load_vocabulary(
        "data/hsk1_vocab.txt",
        "data/hsk2_vocab.txt",
        "data/hsk3_vocab.txt"
    )
    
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
    print(f"✓ Word ratios - Known: {result['ratios']['known_ratio']:.1%}, New: {result['ratios']['new_ratio']:.1%}")
    print(f"✓ Generation time: {result['generation_time']:.2f}s")


def demo_pipeline():
    """Demonstrate the story generation pipeline."""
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
        vocab_level='hsk3',
        output_dir='demo_stories'
    )
    
    # Create study materials
    pipeline.create_study_materials(results, 'demo_study_materials.md')
    
    print("\n✓ Stories saved to: demo_stories/")
    print("✓ Study materials saved to: demo_study_materials.md")


def demo_accuracy_testing():
    """Demonstrate accuracy testing framework."""
    print_header("3. ACCURACY TESTING")
    
    tester = AccuracyTester()
    
    print("Running accuracy tests on HSK3 vocabulary...")
    print("This may take a few minutes...\n")
    
    # Run tests
    results = tester.run_comprehensive_test(
        vocab_level="hsk3",
        num_stories=3,  # Small number for demo
        new_words_per_story=3
    )
    
    # Save report
    tester.save_test_report(results, "demo_accuracy_report.json")


def demo_evaluation():
    """Demonstrate evaluation metrics."""
    print_header("4. EVALUATION METRICS")
    
    # For demo, we'll use the results from the pipeline
    if os.path.exists('demo_stories/batch_summary.json'):
        import json
        with open('demo_stories/batch_summary.json', 'r', encoding='utf-8') as f:
            batch_data = json.load(f)
        
        evaluator = EvaluationMetrics()
        vocab_manager = VocabularyManager()
        
        # Load vocabulary for evaluation
        vocab = vocab_manager.load_vocabulary(
            "data/hsk1_vocab.txt",
            "data/hsk2_vocab.txt",
            "data/hsk3_vocab.txt"
        )
        
        # Get new vocabulary (HSK4 words)
        hsk4_vocab = vocab_manager.load_vocabulary("data/hsk4_vocab.txt")
        new_vocab = hsk4_vocab['all'] - vocab['all']
        
        # Create evaluation report
        report = evaluator.create_evaluation_report(
            stories=batch_data['stories'],
            vocab_sets={'known': vocab['all'], 'new': new_vocab},
            save_path="demo_evaluation_report.json"
        )
        
        # Print summary
        evaluator.print_summary(report)
        
        # Create visualizations
        evaluator.visualize_metrics(report, save_dir="demo_evaluation_plots")
    else:
        print("No stories found for evaluation. Run the pipeline demo first.")


def main():
    """Run all demonstrations."""
    print("\n" + "🚀 "*20)
    print("CHINESE STORY GENERATOR - COMPREHENSIVE DEMO")
    print("🚀 "*20)
    
    demos = [
        ("Basic Generation", demo_basic_generation),
        ("Story Pipeline", demo_pipeline),
        ("Accuracy Testing", demo_accuracy_testing),
        ("Evaluation Metrics", demo_evaluation)
    ]
    
    print("\nAvailable demos:")
    for i, (name, _) in enumerate(demos, 1):
        print(f"  {i}. {name}")
    print(f"  {len(demos)+1}. Run all demos")
    print("  0. Exit")
    
    while True:
        try:
            choice = input("\nSelect demo (0-5): ").strip()
            if choice == '0':
                print("Exiting...")
                break
            elif choice == str(len(demos)+1):
                # Run all demos
                for name, func in demos:
                    try:
                        func()
                    except Exception as e:
                        print(f"\nError in {name}: {e}")
                        print("Continuing with next demo...")
                break
            elif choice.isdigit() and 1 <= int(choice) <= len(demos):
                demos[int(choice)-1][1]()
                break
            else:
                print("Invalid choice. Please try again.")
        except KeyboardInterrupt:
            print("\n\nDemo interrupted by user.")
            break
        except Exception as e:
            print(f"\nError: {e}")
            print("Please try again.")
    
    print("\n" + "="*60)
    print("Demo completed! Check the generated files:")
    print("  - demo_stories/          : Generated stories")
    print("  - demo_study_materials.md : Study materials")
    print("  - demo_accuracy_report.json : Accuracy test results")
    print("  - demo_evaluation_report.json : Evaluation metrics")
    print("  - demo_evaluation_plots/ : Visualization plots")
    print("="*60)


if __name__ == "__main__":
    main()