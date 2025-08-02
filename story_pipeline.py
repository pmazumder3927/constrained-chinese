#!/usr/bin/env python3

import json
import os
from typing import List, Dict, Set
from datetime import datetime
import random
from chinese_story_generator import ChineseStoryGenerator
from vocabulary import VocabularyManager


class StoryPipeline:
    
    def __init__(self, model_name: str = "Qwen/Qwen2.5-0.5B-Instruct"):
        self.generator = ChineseStoryGenerator(model_name)
        self.vocab_manager = VocabularyManager()
        
    def prepare_vocabulary(self, vocab_level: str = "hsk4") -> Dict[str, Set[str]]:
        # Extract level number from string (e.g., 'hsk4' -> 4)
        level_num = int(vocab_level.replace('hsk', ''))
        
        # Load known vocabulary (inclusive up to current level)
        known_vocab = self.vocab_manager.load_cumulative_hsk(level_num)
        
        # Load new vocabulary (next level minus current level)
        new_vocab = set()
        if level_num < 6:
            next_level_vocab = self.vocab_manager.load_hsk_level(level_num + 1)
            new_vocab = next_level_vocab - known_vocab
        
        return {
            'known': known_vocab,
            'new': new_vocab,
            'stats': {
                'known_count': len(known_vocab),
                'new_count': len(new_vocab)
            }
        }
    
    def select_new_words(self, new_vocab: Set[str], count: int = 3) -> List[str]:
        new_word_list = list(new_vocab)
        return random.sample(new_word_list, min(count, len(new_word_list)))
    
    def generate_story_batch(self,
                           story_configs: List[Dict],
                           vocab_level: str = "hsk4",
                           output_dir: str = "generated_stories") -> List[Dict]:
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
                count=config.get('new_word_count', 3)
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