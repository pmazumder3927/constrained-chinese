#!/usr/bin/env python3
"""Comprehensive evaluation metrics for vocabulary-constrained generation."""

import json
import numpy as np
from typing import List, Dict, Set, Tuple
from collections import Counter
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import jieba
import re


class EvaluationMetrics:
    """Calculate and visualize evaluation metrics for generated stories."""
    
    def __init__(self):
        jieba.initialize()
        
    def calculate_vocabulary_accuracy(self, 
                                    stories: List[Dict],
                                    allowed_vocab: Set[str]) -> Dict:
        """Calculate overall vocabulary constraint accuracy."""
        total_words = 0
        compliant_words = 0
        violations = Counter()
        
        for story in stories:
            if not story.get('text'):
                continue
                
            words = [w for w in jieba.cut(story['text']) 
                    if w.strip() and not re.match(r'^[\s，。！？、；：""''（）《》【】…—·]+$', w)]
            
            for word in words:
                total_words += 1
                if word in allowed_vocab:
                    compliant_words += 1
                else:
                    violations[word] += 1
        
        accuracy = (compliant_words / total_words * 100) if total_words > 0 else 0
        
        return {
            'total_words': total_words,
            'compliant_words': compliant_words,
            'accuracy_percentage': accuracy,
            'meets_99_target': accuracy >= 99.0,
            'violation_count': sum(violations.values()),
            'unique_violations': len(violations),
            'top_violations': violations.most_common(10)
        }
    
    def calculate_inclusion_metrics(self, stories: List[Dict]) -> Dict:
        """Calculate metrics for forced word inclusion."""
        total_required = 0
        total_included = 0
        inclusion_rates = []
        
        for story in stories:
            if not story.get('new_words_used'):
                continue
                
            required = len(story.get('new_words', []))
            included = len(story.get('new_words_used', []))
            
            total_required += required
            total_included += included
            
            if required > 0:
                inclusion_rates.append(included / required)
        
        overall_rate = (total_included / total_required * 100) if total_required > 0 else 0
        
        return {
            'total_required_words': total_required,
            'total_included_words': total_included,
            'overall_inclusion_rate': overall_rate,
            'average_inclusion_rate': np.mean(inclusion_rates) * 100 if inclusion_rates else 0,
            'min_inclusion_rate': min(inclusion_rates) * 100 if inclusion_rates else 0,
            'max_inclusion_rate': max(inclusion_rates) * 100 if inclusion_rates else 0,
            'stories_with_full_inclusion': sum(1 for r in inclusion_rates if r == 1.0)
        }
    
    def calculate_ratio_metrics(self, stories: List[Dict], target_ratio: float = 0.05) -> Dict:
        """Calculate metrics for vocabulary ratio maintenance."""
        actual_ratios = []
        deviations = []
        
        for story in stories:
            if 'ratios' in story and story['ratios'].get('total_words', 0) > 0:
                new_ratio = story['ratios']['new_ratio']
                actual_ratios.append(new_ratio)
                deviations.append(abs(new_ratio - target_ratio))
        
        within_tolerance = sum(1 for d in deviations if d <= 0.02)  # 2% tolerance
        
        return {
            'target_ratio': target_ratio,
            'average_actual_ratio': np.mean(actual_ratios) if actual_ratios else 0,
            'std_actual_ratio': np.std(actual_ratios) if actual_ratios else 0,
            'average_deviation': np.mean(deviations) if deviations else 0,
            'max_deviation': max(deviations) if deviations else 0,
            'stories_within_tolerance': within_tolerance,
            'tolerance_rate': (within_tolerance / len(stories) * 100) if stories else 0
        }
    
    def calculate_generation_performance(self, stories: List[Dict]) -> Dict:
        """Calculate generation performance metrics."""
        generation_times = []
        tokens_per_second = []
        story_lengths = []
        
        for story in stories:
            if story.get('generation_time'):
                generation_times.append(story['generation_time'])
            if story.get('tokens_per_second'):
                tokens_per_second.append(story['tokens_per_second'])
            if story.get('text'):
                story_lengths.append(len(story['text']))
        
        return {
            'average_generation_time': np.mean(generation_times) if generation_times else 0,
            'total_generation_time': sum(generation_times),
            'average_tokens_per_second': np.mean(tokens_per_second) if tokens_per_second else 0,
            'average_story_length': np.mean(story_lengths) if story_lengths else 0,
            'min_story_length': min(story_lengths) if story_lengths else 0,
            'max_story_length': max(story_lengths) if story_lengths else 0
        }
    
    def create_evaluation_report(self, 
                               stories: List[Dict],
                               vocab_sets: Dict[str, Set[str]],
                               save_path: str = "evaluation_report.json") -> Dict:
        """Create comprehensive evaluation report."""
        # Calculate all metrics
        accuracy_metrics = self.calculate_vocabulary_accuracy(
            stories, 
            vocab_sets['known'] | vocab_sets['new']
        )
        
        inclusion_metrics = self.calculate_inclusion_metrics(stories)
        ratio_metrics = self.calculate_ratio_metrics(stories)
        performance_metrics = self.calculate_generation_performance(stories)
        
        # Calculate overall success rate
        successful_stories = 0
        for story in stories:
            if (story.get('is_compliant', False) and
                len(story.get('new_words_used', [])) >= len(story.get('new_words', [])) * 0.8 and
                story.get('ratios', {}).get('new_ratio', 0) >= 0.03):  # Within reasonable range
                successful_stories += 1
        
        success_rate = (successful_stories / len(stories) * 100) if stories else 0
        
        # Compile report
        report = {
            'evaluation_date': datetime.now().isoformat(),
            'total_stories': len(stories),
            'successful_stories': successful_stories,
            'overall_success_rate': success_rate,
            'vocabulary_accuracy': accuracy_metrics,
            'word_inclusion': inclusion_metrics,
            'ratio_maintenance': ratio_metrics,
            'generation_performance': performance_metrics,
            'summary': {
                'meets_99_accuracy': accuracy_metrics['meets_99_target'],
                'average_inclusion': inclusion_metrics['average_inclusion_rate'],
                'ratio_tolerance_rate': ratio_metrics['tolerance_rate'],
                'all_targets_met': (
                    accuracy_metrics['meets_99_target'] and
                    inclusion_metrics['average_inclusion_rate'] >= 80 and
                    ratio_metrics['tolerance_rate'] >= 80
                )
            }
        }
        
        # Save report
        with open(save_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        
        return report
    
    def visualize_metrics(self, report: Dict, save_dir: str = "evaluation_plots"):
        """Create visualization plots for the evaluation metrics."""
        import os
        os.makedirs(save_dir, exist_ok=True)
        
        # Set style
        sns.set_style("whitegrid")
        plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
        
        # 1. Accuracy Bar Chart
        fig, ax = plt.subplots(figsize=(10, 6))
        metrics = {
            'Vocabulary\nAccuracy': report['vocabulary_accuracy']['accuracy_percentage'],
            'Word\nInclusion': report['word_inclusion']['average_inclusion_rate'],
            'Ratio\nCompliance': report['ratio_maintenance']['tolerance_rate'],
            'Overall\nSuccess': report['overall_success_rate']
        }
        
        bars = ax.bar(metrics.keys(), metrics.values())
        
        # Color bars based on performance
        colors = ['green' if v >= 90 else 'orange' if v >= 80 else 'red' for v in metrics.values()]
        for bar, color in zip(bars, colors):
            bar.set_color(color)
        
        # Add value labels
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.1f}%',
                   ha='center', va='bottom')
        
        ax.set_ylim(0, 105)
        ax.set_ylabel('Percentage (%)')
        ax.set_title('Vocabulary Constraint Performance Metrics')
        
        # Add target lines
        ax.axhline(y=99, color='red', linestyle='--', alpha=0.5, label='99% Target')
        ax.axhline(y=95, color='orange', linestyle='--', alpha=0.5, label='95% Target')
        ax.legend()
        
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, 'accuracy_metrics.png'), dpi=300)
        plt.close()
        
        # 2. Generation Performance
        if report['generation_performance']['average_generation_time'] > 0:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
            
            # Generation time distribution (simulated)
            times = [report['generation_performance']['average_generation_time']] * 10
            ax1.hist(times, bins=20, color='skyblue', edgecolor='black')
            ax1.set_xlabel('Generation Time (seconds)')
            ax1.set_ylabel('Frequency')
            ax1.set_title('Story Generation Time Distribution')
            
            # Tokens per second
            tps = report['generation_performance']['average_tokens_per_second']
            ax2.bar(['Tokens/Second'], [tps], color='lightgreen')
            ax2.set_ylabel('Tokens per Second')
            ax2.set_title('Generation Speed')
            
            plt.tight_layout()
            plt.savefig(os.path.join(save_dir, 'performance_metrics.png'), dpi=300)
            plt.close()
        
        print(f"Visualizations saved to: {save_dir}/")
    
    def print_summary(self, report: Dict):
        """Print a formatted summary of the evaluation."""
        print("\n" + "="*60)
        print("EVALUATION SUMMARY")
        print("="*60)
        
        print(f"\nTotal Stories Evaluated: {report['total_stories']}")
        print(f"Successful Stories: {report['successful_stories']} ({report['overall_success_rate']:.1f}%)")
        
        print("\n📊 Key Metrics:")
        print(f"  • Vocabulary Accuracy: {report['vocabulary_accuracy']['accuracy_percentage']:.2f}% " +
              ("✓" if report['vocabulary_accuracy']['meets_99_target'] else "✗"))
        print(f"  • Word Inclusion Rate: {report['word_inclusion']['average_inclusion_rate']:.1f}%")
        print(f"  • Ratio Compliance: {report['ratio_maintenance']['tolerance_rate']:.1f}%")
        
        print("\n⚡ Performance:")
        print(f"  • Avg Generation Time: {report['generation_performance']['average_generation_time']:.2f}s")
        print(f"  • Avg Speed: {report['generation_performance']['average_tokens_per_second']:.1f} tokens/s")
        
        print("\n🎯 Target Achievement:")
        if report['summary']['all_targets_met']:
            print("  ✓ ALL TARGETS MET! 🎉")
        else:
            print("  ✗ Some targets not met:")
            if not report['vocabulary_accuracy']['meets_99_target']:
                print("    - Vocabulary accuracy below 99%")
            if report['word_inclusion']['average_inclusion_rate'] < 80:
                print("    - Word inclusion rate below 80%")
            if report['ratio_maintenance']['tolerance_rate'] < 80:
                print("    - Ratio compliance below 80%")
        
        print("\n" + "="*60)


def main():
    """Example usage of evaluation metrics."""
    # This would typically be run after generating stories
    print("Evaluation metrics module loaded.")
    print("Use EvaluationMetrics class to evaluate generated stories.")


if __name__ == "__main__":
    main()