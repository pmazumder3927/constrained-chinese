#!/usr/bin/env python3
"""Complete pipeline for generating Chinese stories with vocabulary constraints."""

import json
import os
from typing import List, Dict, Set, Optional
from datetime import datetime
import random
from chinese_story_generator import ChineseStoryGenerator
from vocabulary import VocabularyManager


class StoryPipeline:
    """End-to-end pipeline for generating vocabulary-constrained Chinese stories."""
    
    def __init__(self, model_name: str = "Qwen/Qwen2.5-0.5B-Instruct"):
        self.generator = ChineseStoryGenerator(model_name)
        self.vocab_manager = VocabularyManager()
        
    def prepare_vocabulary(self, vocab_level: str = "hsk4") -> Dict[str, Set[str]]:
        """Prepare vocabulary sets for story generation."""
        # Define vocabulary levels
        vocab_files = {
            'hsk1': ['data/hsk1_vocab.txt'],
            'hsk2': ['data/hsk1_vocab.txt', 'data/hsk2_vocab.txt'],
            'hsk3': ['data/hsk1_vocab.txt', 'data/hsk2_vocab.txt', 'data/hsk3_vocab.txt'],
            'hsk4': ['data/hsk1_vocab.txt', 'data/hsk2_vocab.txt', 'data/hsk3_vocab.txt', 'data/hsk4_vocab.txt'],
            'hsk5': ['data/hsk1_vocab.txt', 'data/hsk2_vocab.txt', 'data/hsk3_vocab.txt', 'data/hsk4_vocab.txt', 'data/hsk5_vocab.txt'],
            'hsk6': ['data/hsk1_vocab.txt', 'data/hsk2_vocab.txt', 'data/hsk3_vocab.txt', 'data/hsk4_vocab.txt', 'data/hsk5_vocab.txt', 'data/hsk6_vocab.txt']
        }
        
        # Load known vocabulary
        known_vocab = self.vocab_manager.load_vocabulary(*vocab_files[vocab_level])
        
        # Load new vocabulary (next level)
        new_vocab_files = {
            'hsk1': ['data/hsk2_vocab.txt'],
            'hsk2': ['data/hsk3_vocab.txt'],
            'hsk3': ['data/hsk4_vocab.txt'],
            'hsk4': ['data/hsk5_vocab.txt'],
            'hsk5': ['data/hsk6_vocab.txt'],
            'hsk6': []  # No higher level
        }
        
        new_vocab = set()
        if new_vocab_files.get(vocab_level):
            next_level = self.vocab_manager.load_vocabulary(*new_vocab_files[vocab_level])
            new_vocab = next_level['all'] - known_vocab['all']
        
        return {
            'known': known_vocab['all'],
            'new': new_vocab,
            'stats': {
                'known_count': len(known_vocab['all']),
                'new_count': len(new_vocab)
            }
        }
    
    def select_new_words(self, 
                        new_vocab: Set[str], 
                        count: int = 3,
                        theme: Optional[str] = None) -> List[str]:
        """Select new words for a story, optionally based on theme."""
        new_word_list = list(new_vocab)
        
        if theme:
            # Try to select thematically related words
            theme_keywords = {
                'school': ['学', '校', '课', '师', '生'],
                'family': ['家', '妈', '爸', '弟', '妹'],
                'food': ['吃', '饭', '菜', '喝', '茶'],
                'nature': ['花', '树', '山', '水', '天'],
                'time': ['时', '天', '年', '月', '日']
            }
            
            if theme in theme_keywords:
                keywords = theme_keywords[theme]
                themed_words = [w for w in new_word_list if any(k in w for k in keywords)]
                if len(themed_words) >= count:
                    return random.sample(themed_words, count)
        
        # Random selection if no theme or insufficient themed words
        return random.sample(new_word_list, min(count, len(new_word_list)))
    
    def generate_story_batch(self,
                           story_configs: List[Dict],
                           vocab_level: str = "hsk4",
                           output_dir: str = "generated_stories") -> List[Dict]:
        """Generate a batch of stories with different configurations."""
        # Prepare vocabulary
        vocab_sets = self.prepare_vocabulary(vocab_level)
        
        print(f"Vocabulary prepared:")
        print(f"  Known words: {vocab_sets['stats']['known_count']}")
        print(f"  Available new words: {vocab_sets['stats']['new_count']}")
        print("="*60)
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        # Generate stories
        results = []
        
        for i, config in enumerate(story_configs):
            print(f"\nGenerating story {i+1}/{len(story_configs)}")
            print(f"  Theme: {config.get('theme', 'general')}")
            print(f"  Prompt: {config['prompt']}")
            
            # Select new words
            new_words = self.select_new_words(
                vocab_sets['new'],
                count=config.get('new_word_count', 3),
                theme=config.get('theme')
            )
            print(f"  New words: {', '.join(new_words)}")
            
            # Generate story
            result = self.generator.generate_with_forced_words(
                prompt=config['prompt'],
                known_words=vocab_sets['known'],
                new_words=new_words,
                min_length=config.get('min_length', 100),
                max_length=config.get('max_length', 200),
                target_new_ratio=config.get('target_ratio', 0.05)
            )
            
            # Add metadata
            result['metadata'] = {
                'story_id': i + 1,
                'theme': config.get('theme', 'general'),
                'prompt': config['prompt'],
                'vocab_level': vocab_level,
                'timestamp': datetime.now().isoformat()
            }
            
            results.append(result)
            
            # Save individual story
            if result['text']:
                story_file = os.path.join(output_dir, f"story_{i+1:03d}.json")
                with open(story_file, 'w', encoding='utf-8') as f:
                    json.dump(result, f, ensure_ascii=False, indent=2)
                print(f"  ✓ Saved to {story_file}")
            else:
                print(f"  ✗ Generation failed")
        
        # Save batch summary
        summary = {
            'generation_date': datetime.now().isoformat(),
            'vocab_level': vocab_level,
            'total_stories': len(results),
            'successful_stories': len([r for r in results if r['text']]),
            'vocabulary_stats': vocab_sets['stats'],
            'stories': results
        }
        
        summary_file = os.path.join(output_dir, "batch_summary.json")
        with open(summary_file, 'w', encoding='utf-8') as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        
        print(f"\nBatch summary saved to: {summary_file}")
        
        return results
    
    def create_study_materials(self, 
                             stories: List[Dict],
                             output_file: str = "study_materials.md") -> None:
        """Create study materials from generated stories."""
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write("# 中文故事学习材料\n")
            f.write("# Chinese Story Study Materials\n\n")
            
            for story in stories:
                if not story.get('text'):
                    continue
                    
                f.write(f"## 故事 {story['metadata']['story_id']}: {story['metadata']['theme']}\n\n")
                
                # Story text
                f.write("### 故事正文 (Story Text)\n")
                f.write(story['text'] + "\n\n")
                
                # New vocabulary
                f.write("### 生词 (New Vocabulary)\n")
                for word in story['new_words_used']:
                    f.write(f"- {word}\n")
                f.write("\n")
                
                # Vocabulary statistics
                if 'ratios' in story:
                    f.write("### 词汇统计 (Vocabulary Statistics)\n")
                    f.write(f"- 总词数: {story['ratios']['total_words']}\n")
                    f.write(f"- 已知词汇: {story['ratios']['known_ratio']:.1%}\n")
                    f.write(f"- 生词: {story['ratios']['new_ratio']:.1%}\n")
                    f.write("\n")
                
                f.write("---\n\n")
        
        print(f"Study materials saved to: {output_file}")


def main():
    """Example usage of the story pipeline."""
    pipeline = StoryPipeline()
    
    # Define story configurations
    story_configs = [
        {
            'prompt': '小明第一天上学',
            'theme': 'school',
            'new_word_count': 3,
            'min_length': 150,
            'max_length': 200
        },
        {
            'prompt': '妈妈做了很多好吃的',
            'theme': 'family',
            'new_word_count': 4,
            'min_length': 120,
            'max_length': 180
        },
        {
            'prompt': '春天的公园里',
            'theme': 'nature',
            'new_word_count': 3,
            'min_length': 100,
            'max_length': 150
        }
    ]
    
    # Generate stories
    results = pipeline.generate_story_batch(
        story_configs=story_configs,
        vocab_level='hsk4'
    )
    
    # Create study materials
    pipeline.create_study_materials(results)


if __name__ == "__main__":
    main()