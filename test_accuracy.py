#!/usr/bin/env python3
"""Comprehensive testing framework for vocabulary constraint accuracy."""

import json
import time
from typing import Set, List, Dict, Tuple
from datetime import datetime
import jieba
import re
from chinese_story_generator import ChineseStoryGenerator
from vocabulary import VocabularyManager


class AccuracyTester:
    """Test and measure vocabulary constraint accuracy."""
    
    def __init__(self):
        self.generator = ChineseStoryGenerator()
        self.vocab_manager = VocabularyManager()
        jieba.initialize()
        
    def test_vocabulary_compliance(self, 
                                 text: str, 
                                 allowed_words: Set[str]) -> Dict:
        """Detailed compliance testing with character-level analysis."""
        # Word-level segmentation
        words = list(jieba.cut(text))
        
        # Character-level analysis
        chars = list(text)
        
        # Results
        word_violations = []
        char_violations = []
        compliant_words = []
        
        # Check each word
        for word in words:
            if word.strip() and not re.match(r'^[\s，。！？、；：""''（）《》【】…—·〈〉『』「」〔〕〖〗〘〙〚〛￥§№☆★○●◎◇◆□■△▲※→←↑↓〓＃＆＠＼＾＿￣―♂♀]+$', word):
                if word in allowed_words:
                    compliant_words.append(word)
                else:
                    word_violations.append(word)
        
        # Check character combinations that might form unauthorized words
        for i in range(len(chars)):
            for j in range(i + 1, min(i + 6, len(chars) + 1)):  # Max word length check
                substring = ''.join(chars[i:j])
                if len(substring) > 1 and substring not in allowed_words:
                    # Check if this is a real word according to jieba
                    if list(jieba.cut(substring, cut_all=False)) == [substring]:
                        if not re.match(r'^[\s，。！？、；：""''（）《》【】…—·]+$', substring):
                            char_violations.append((i, j, substring))
        
        # Calculate metrics
        total_words = len([w for w in words if w.strip() and not re.match(r'^[\s，。！？、；：""''（）《》【】…—·]+$', w)])
        
        compliance_rate = (len(compliant_words) / total_words * 100) if total_words > 0 else 100.0
        
        return {
            'total_words': total_words,
            'compliant_words': len(compliant_words),
            'word_violations': word_violations,
            'char_violations': char_violations,
            'compliance_rate': compliance_rate,
            'is_99_plus_compliant': compliance_rate >= 99.0,
            'detailed_words': {
                'compliant': compliant_words,
                'violations': word_violations
            }
        }
    
    def test_forced_word_inclusion(self,
                                 text: str,
                                 required_words: List[str]) -> Dict:
        """Test if required words are included in the text."""
        words_in_text = set(jieba.cut(text))
        
        included = [w for w in required_words if w in words_in_text]
        missing = [w for w in required_words if w not in words_in_text]
        
        # Check context quality for included words
        context_quality = {}
        for word in included:
            # Find word position and surrounding context
            positions = []
            for match in re.finditer(re.escape(word), text):
                start = max(0, match.start() - 20)
                end = min(len(text), match.end() + 20)
                context = text[start:end]
                positions.append({
                    'position': match.start(),
                    'context': context
                })
            context_quality[word] = positions
        
        inclusion_rate = (len(included) / len(required_words) * 100) if required_words else 100.0
        
        return {
            'required_count': len(required_words),
            'included_count': len(included),
            'inclusion_rate': inclusion_rate,
            'included_words': included,
            'missing_words': missing,
            'context_quality': context_quality
        }
    
    def test_vocabulary_ratio(self,
                            text: str,
                            known_words: Set[str],
                            new_words: Set[str],
                            target_ratio: float = 0.05) -> Dict:
        """Test if the 95/5 vocabulary ratio is maintained."""
        words = [w for w in jieba.cut(text) if w.strip() and not re.match(r'^[\s，。！？、；：""''（）《》【】…—·]+$', w)]
        
        if not words:
            return {
                'total_words': 0,
                'known_ratio': 0.0,
                'new_ratio': 0.0,
                'deviation': 1.0,
                'meets_target': False
            }
        
        known_count = sum(1 for w in words if w in known_words)
        new_count = sum(1 for w in words if w in new_words)
        
        known_ratio = known_count / len(words)
        new_ratio = new_count / len(words)
        
        deviation = abs(new_ratio - target_ratio)
        meets_target = deviation <= 0.02  # 2% tolerance
        
        return {
            'total_words': len(words),
            'known_count': known_count,
            'new_count': new_count,
            'known_ratio': known_ratio,
            'new_ratio': new_ratio,
            'target_ratio': target_ratio,
            'deviation': deviation,
            'meets_target': meets_target,
            'distribution': {
                'known_words': [w for w in words if w in known_words][:10],  # Sample
                'new_words': [w for w in words if w in new_words]
            }
        }
    
    def run_comprehensive_test(self,
                             vocab_level: str = "hsk4",
                             num_stories: int = 10,
                             new_words_per_story: int = 3) -> Dict:
        """Run comprehensive accuracy tests."""
        print(f"Running comprehensive accuracy test for {vocab_level}...")
        print(f"Target: {num_stories} stories, {new_words_per_story} new words each")
        print("="*60)
        
        # Load vocabulary
        vocab_files = {
            'hsk1': ['data/hsk1_vocab.txt'],
            'hsk2': ['data/hsk1_vocab.txt', 'data/hsk2_vocab.txt'],
            'hsk3': ['data/hsk1_vocab.txt', 'data/hsk2_vocab.txt', 'data/hsk3_vocab.txt'],
            'hsk4': ['data/hsk1_vocab.txt', 'data/hsk2_vocab.txt', 'data/hsk3_vocab.txt', 'data/hsk4_vocab.txt']
        }
        
        vocab = self.vocab_manager.load_vocabulary(*vocab_files.get(vocab_level, vocab_files['hsk4']))
        known_words = vocab['all']
        
        # Prepare test scenarios
        test_prompts = [
            "小明早上起床后",
            "在学校的操场上",
            "妈妈准备晚饭时",
            "周末去公园散步",
            "老师在课堂上说",
            "下雨天的时候",
            "朋友过生日那天",
            "图书馆里很安静",
            "春天的花园里",
            "晚上做作业时"
        ][:num_stories]
        
        # Select new words for each story
        # For testing, we'll use HSK5 words as "new" words
        hsk5_vocab = self.vocab_manager.load_vocabulary('data/hsk5_vocab.txt')
        available_new_words = list(hsk5_vocab['all'] - known_words)
        
        new_words_sets = []
        for i in range(num_stories):
            start_idx = (i * new_words_per_story) % len(available_new_words)
            new_words = available_new_words[start_idx:start_idx + new_words_per_story]
            if len(new_words) < new_words_per_story:
                new_words.extend(available_new_words[:new_words_per_story - len(new_words)])
            new_words_sets.append(new_words)
        
        # Run tests
        results = []
        start_time = time.time()
        
        for i, (prompt, new_words) in enumerate(zip(test_prompts, new_words_sets)):
            print(f"\nTest {i+1}/{num_stories}: {prompt}")
            print(f"New words: {', '.join(new_words)}")
            
            # Generate story
            story_result = self.generator.generate_with_forced_words(
                prompt=prompt,
                known_words=known_words,
                new_words=new_words,
                min_length=100,
                max_length=200,
                target_new_ratio=0.05
            )
            
            if story_result['text']:
                # Run tests
                compliance_test = self.test_vocabulary_compliance(
                    story_result['text'], 
                    known_words | set(new_words)
                )
                
                inclusion_test = self.test_forced_word_inclusion(
                    story_result['text'],
                    new_words
                )
                
                ratio_test = self.test_vocabulary_ratio(
                    story_result['text'],
                    known_words,
                    set(new_words),
                    target_ratio=0.05
                )
                
                result = {
                    'story_id': i + 1,
                    'prompt': prompt,
                    'new_words': new_words,
                    'generated_text': story_result['text'][:100] + '...' if len(story_result['text']) > 100 else story_result['text'],
                    'generation_time': story_result['generation_time'],
                    'compliance_test': compliance_test,
                    'inclusion_test': inclusion_test,
                    'ratio_test': ratio_test,
                    'overall_success': (
                        compliance_test['is_99_plus_compliant'] and
                        inclusion_test['inclusion_rate'] >= 80 and
                        ratio_test['meets_target']
                    )
                }
                
                results.append(result)
                
                # Print summary
                print(f"  ✓ Compliance: {compliance_test['compliance_rate']:.1f}%")
                print(f"  ✓ Inclusion: {inclusion_test['inclusion_rate']:.1f}%")
                print(f"  ✓ Ratio: {ratio_test['new_ratio']:.1%} (target: {ratio_test['target_ratio']:.1%})")
                print(f"  Overall: {'SUCCESS' if result['overall_success'] else 'FAILED'}")
            else:
                print("  ✗ Generation failed")
                results.append({
                    'story_id': i + 1,
                    'prompt': prompt,
                    'error': story_result.get('error', 'Unknown error'),
                    'overall_success': False
                })
        
        total_time = time.time() - start_time
        
        # Calculate summary statistics
        successful_stories = [r for r in results if r.get('overall_success', False)]
        compliance_rates = [r['compliance_test']['compliance_rate'] for r in results if 'compliance_test' in r]
        inclusion_rates = [r['inclusion_test']['inclusion_rate'] for r in results if 'inclusion_test' in r]
        
        summary = {
            'test_date': datetime.now().isoformat(),
            'vocab_level': vocab_level,
            'total_stories': num_stories,
            'successful_stories': len(successful_stories),
            'success_rate': len(successful_stories) / num_stories * 100,
            'average_compliance': sum(compliance_rates) / len(compliance_rates) if compliance_rates else 0,
            'average_inclusion': sum(inclusion_rates) / len(inclusion_rates) if inclusion_rates else 0,
            'total_time': total_time,
            'detailed_results': results
        }
        
        return summary
    
    def save_test_report(self, test_results: Dict, filename: str = None):
        """Save test results to a JSON file."""
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"accuracy_test_report_{timestamp}.json"
        
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(test_results, f, ensure_ascii=False, indent=2)
        
        print(f"\nTest report saved to: {filename}")
        
        # Print summary
        print("\n" + "="*60)
        print("ACCURACY TEST SUMMARY")
        print("="*60)
        print(f"Success Rate: {test_results['success_rate']:.1f}%")
        print(f"Average Compliance: {test_results['average_compliance']:.1f}%")
        print(f"Average Inclusion: {test_results['average_inclusion']:.1f}%")
        print(f"Total Time: {test_results['total_time']:.2f}s")


def main():
    """Run accuracy tests."""
    tester = AccuracyTester()
    
    # Run comprehensive test
    results = tester.run_comprehensive_test(
        vocab_level="hsk4",
        num_stories=5,  # Start with 5 for testing
        new_words_per_story=3
    )
    
    # Save report
    tester.save_test_report(results)


if __name__ == "__main__":
    main()