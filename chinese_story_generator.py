#!/usr/bin/env python3
"""Enhanced Chinese story generator with strict vocabulary constraints and forced word inclusion."""

import re
import time
import random
import jieba
from typing import Set, Dict, List, Tuple, Optional
from collections import Counter
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from outlines import Generator, from_transformers, regex as regex_constraint


class ChineseStoryGenerator:
    """Generate Chinese stories with strict vocabulary constraints and forced word inclusion."""
    
    def __init__(self, model_name: str = "Qwen/Qwen2.5-0.5B-Instruct"):
        self.model_name = model_name
        self.model = None
        self.tokenizer = None
        self.outlines_model = None
        
        # Initialize jieba for word segmentation
        jieba.initialize()
        
    def load_model(self):
        """Load the model and tokenizer."""
        if self.model is not None:
            return
            
        print(f"Loading model: {self.model_name}...")
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name, trust_remote_code=True)
        base_model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True
        )
        self.outlines_model = from_transformers(base_model, self.tokenizer)
        
    def create_enhanced_regex_pattern(self, 
                                    known_words: Set[str], 
                                    new_words: Set[str],
                                    force_new_words: bool = True) -> str:
        """Create an enhanced regex pattern that ensures strict word boundaries."""
        all_words = known_words | new_words
        
        # Sort by length (longest first) to ensure proper matching
        sorted_words = sorted(all_words, key=len, reverse=True)
        
        # Escape special regex characters
        escaped_words = [re.escape(word) for word in sorted_words]
        
        # Create word pattern
        word_pattern = '|'.join(escaped_words)
        
        # Enhanced punctuation pattern including all common Chinese punctuation
        punct_pattern = r'，。！？、；：""''（）《》【】…—·〈〉『』「」〔〕〖〗〘〙〚〛￥§№☆★○●◎◇◆□■△▲※→←↑↓〓＃＆＠＼＾＿￣―♂♀'
        
        # Add whitespace and newline
        space_pattern = r'\s\n\t\r'
        
        if force_new_words and new_words:
            # Create a pattern that forces inclusion of new words
            # This is a simplified version - in practice, we'll use guided generation
            new_words_pattern = '|'.join(re.escape(w) for w in new_words)
            
            # Pattern that ensures at least one new word appears
            pattern = f'(({word_pattern})|[{punct_pattern}{space_pattern}])*({new_words_pattern})(({word_pattern})|[{punct_pattern}{space_pattern}])+'
        else:
            # Standard pattern
            pattern = f'(({word_pattern})|[{punct_pattern}{space_pattern}])+'
            
        return pattern
    
    def verify_vocabulary_compliance(self, text: str, allowed_words: Set[str]) -> Tuple[bool, List[str]]:
        """Verify that generated text only contains allowed vocabulary."""
        # Segment the text
        words = list(jieba.cut(text))
        
        # Check each word
        violations = []
        for word in words:
            # Skip punctuation and whitespace
            if word.strip() and not re.match(r'^[\s，。！？、；：""''（）《》【】…—·〈〉『』「」〔〕〖〗〘〙〚〛￥§№☆★○●◎◇◆□■△▲※→←↑↓〓＃＆＠＼＾＿￣―♂♀]+$', word):
                if word not in allowed_words:
                    violations.append(word)
                    
        compliance_rate = 1.0 - (len(violations) / len(words)) if words else 1.0
        is_compliant = len(violations) == 0
        
        return is_compliant, violations
    
    def calculate_word_ratios(self, text: str, known_words: Set[str], new_words: Set[str]) -> Dict:
        """Calculate the ratio of known vs new words in generated text."""
        words = [w for w in jieba.cut(text) if w.strip() and not re.match(r'^[\s，。！？、；：""''（）《》【】…—·]+$', w)]
        
        if not words:
            return {
                'total_words': 0,
                'known_count': 0,
                'new_count': 0,
                'unknown_count': 0,
                'known_ratio': 0.0,
                'new_ratio': 0.0,
                'word_frequency': {}
            }
        
        known_count = sum(1 for w in words if w in known_words)
        new_count = sum(1 for w in words if w in new_words)
        unknown_count = len(words) - known_count - new_count
        
        word_freq = Counter(words)
        
        return {
            'total_words': len(words),
            'known_count': known_count,
            'new_count': new_count,
            'unknown_count': unknown_count,
            'known_ratio': known_count / len(words),
            'new_ratio': new_count / len(words),
            'word_frequency': dict(word_freq)
        }
    
    def generate_with_forced_words(self,
                                 prompt: str,
                                 known_words: Set[str],
                                 new_words: List[str],
                                 min_length: int = 100,
                                 max_length: int = 200,
                                 target_new_ratio: float = 0.05,
                                 max_attempts: int = 3) -> Dict:
        """Generate a story that includes specific new words with target ratio."""
        self.load_model()
        
        all_words = known_words | set(new_words)
        best_result = None
        best_score = -1
        
        for attempt in range(max_attempts):
            # Create regex pattern
            pattern = self.create_enhanced_regex_pattern(known_words, set(new_words))
            
            # Create constraint
            constraint = regex_constraint(pattern)
            
            # Create generator
            generator = Generator(self.outlines_model, constraint)
            
            # Enhanced prompt that encourages use of new words
            story_prompt = f"""请写一个包含以下词汇的中文故事：{', '.join(new_words)}

故事开始：{prompt}

继续写这个故事，自然地使用上面提到的词汇："""
            
            # Generate
            start_time = time.time()
            
            try:
                generated = generator(
                    story_prompt,
                    max_new_tokens=max_length,
                    temperature=0.8,
                    top_p=0.9
                )
                
                # Extract just the story part
                story_text = generated.replace(story_prompt, '').strip()
                
                generation_time = time.time() - start_time
                
                # Verify compliance
                is_compliant, violations = self.verify_vocabulary_compliance(story_text, all_words)
                
                # Calculate ratios
                ratios = self.calculate_word_ratios(story_text, known_words, set(new_words))
                
                # Calculate score based on compliance and ratio closeness
                compliance_score = 1.0 if is_compliant else 0.5
                ratio_score = 1.0 - abs(ratios['new_ratio'] - target_new_ratio)
                new_word_coverage = sum(1 for w in new_words if w in story_text) / len(new_words)
                
                total_score = compliance_score * 0.5 + ratio_score * 0.3 + new_word_coverage * 0.2
                
                result = {
                    'text': story_text,
                    'generation_time': generation_time,
                    'is_compliant': is_compliant,
                    'violations': violations,
                    'ratios': ratios,
                    'new_words_used': [w for w in new_words if w in story_text],
                    'score': total_score,
                    'attempt': attempt + 1
                }
                
                if total_score > best_score:
                    best_score = total_score
                    best_result = result
                    
                # If we achieved high compliance and good ratio, stop
                if is_compliant and abs(ratios['new_ratio'] - target_new_ratio) < 0.02:
                    break
                    
            except Exception as e:
                print(f"Generation attempt {attempt + 1} failed: {e}")
                continue
        
        return best_result if best_result else {
            'text': '',
            'generation_time': 0,
            'is_compliant': False,
            'violations': [],
            'ratios': {},
            'new_words_used': [],
            'score': 0,
            'error': 'All generation attempts failed'
        }
    
    def generate_story_batch(self,
                           prompts: List[str],
                           known_words: Set[str],
                           new_words_per_story: List[List[str]],
                           **kwargs) -> List[Dict]:
        """Generate multiple stories with different new word requirements."""
        results = []
        
        for prompt, new_words in zip(prompts, new_words_per_story):
            print(f"\nGenerating story with prompt: {prompt[:50]}...")
            print(f"Target new words: {', '.join(new_words)}")
            
            result = self.generate_with_forced_words(
                prompt=prompt,
                known_words=known_words,
                new_words=new_words,
                **kwargs
            )
            
            results.append(result)
            
            # Print summary
            if result['text']:
                print(f"✓ Generated {len(result['text'])} characters")
                print(f"  Compliance: {'Yes' if result['is_compliant'] else 'No'}")
                print(f"  New words used: {len(result['new_words_used'])}/{len(new_words)}")
                print(f"  Ratios - Known: {result['ratios']['known_ratio']:.1%}, New: {result['ratios']['new_ratio']:.1%}")
            else:
                print("✗ Generation failed")
        
        return results