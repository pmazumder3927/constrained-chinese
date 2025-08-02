#!/usr/bin/env python3

import re
import time
import jieba
from typing import Set, Dict, List, Tuple, Optional
from collections import Counter
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from outlines import Generator, from_transformers, regex as regex_constraint
from dynamic_chinese_generator import DynamicChineseGenerator


class ChineseStoryGenerator:

    def __init__(self, model_name: str = "Qwen/Qwen3-4B"):
        self.model_name = model_name
        self.model = None
        self.tokenizer = None
        self.outlines_model = None
        self.dynamic_generator = None
        self.current_vocab = set()

        # Initialize jieba for word segmentation
        jieba.initialize()

        # Load model
        self.load_model()

    def load_model(self):
        if self.model is not None:
            return

        print(f"Loading model: {self.model_name}...")
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name, trust_remote_code=True)
        base_model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            torch_dtype='auto',
            device_map="auto",
            trust_remote_code=True
        )
        self.outlines_model = from_transformers(base_model, self.tokenizer)
        self.model = base_model  # Store the base model for dynamic generator
        
    def _ensure_dynamic_generator(self, vocab: Set[str]):
        """Ensure dynamic generator exists and has the correct vocabulary."""
        if self.dynamic_generator is None:
            print("Initializing dynamic generator...")
            self.dynamic_generator = DynamicChineseGenerator(
                self.model, self.tokenizer, vocab
            )
            self.current_vocab = vocab.copy()
        elif vocab != self.current_vocab:
            print("Updating dynamic generator vocabulary...")
            self.dynamic_generator.update_vocabulary(vocab)
            self.current_vocab = vocab.copy()

    def create_vocabulary_regex_pattern(self,
                                        known_words: Set[str],
                                        new_words: Set[str]) -> str:
        # Combine all allowed words
        all_words = known_words | new_words

        # For Chinese, we need to handle character-by-character matching
        # First, get all individual characters that appear in any word
        all_chars = set()
        for word in all_words:
            all_chars.update(word)

        # Sort words by length (longest first) for greedy matching
        sorted_words = sorted(all_words, key=len, reverse=True)

        # Escape special regex characters
        escaped_words = [re.escape(word) for word in sorted_words]
        escaped_chars = [re.escape(char) for char in all_chars]

        # Create patterns
        word_pattern = '|'.join(escaped_words)
        char_pattern = '|'.join(escaped_chars)

        # Punctuation pattern
        punct_pattern = r'，。！？、；：""''（）《》【】…—·〈〉『』「」〔〕〖〗〘〙〚〛￥§№☆★○●◎◇◆□■△▲※→←↑↓〓＃＆＠＼＾＿￣―♂♀\\s\\n\\t\\r'

        # Create a pattern that prioritizes full words but allows individual characters
        # This helps with compound words that jieba might segment differently
        pattern = f'(({word_pattern})|[{punct_pattern}]|({char_pattern}))+'

        return pattern

    def verify_vocabulary_compliance(self, text: str, allowed_words: Set[str]) -> Tuple[bool, List[str]]:
        # Get all allowed characters from vocabulary
        allowed_chars = set()
        for word in allowed_words:
            allowed_chars.update(word)

        # Segment the text
        words = list(jieba.cut(text))

        # Check each word
        violations = []
        for word in words:
            # Skip punctuation and whitespace
            if word.strip() and not re.match(r'^[\\s，。！？、；：""''（）《》【】…—·〈〉『』「」〔〕〖〗〘〙〚〛￥§№☆★○●◎◇◆□■△▲※→←↑↓〓＃＆＠＼＾＿￣―♂♀]+$', word):
                if word in allowed_words:
                    continue
                # Check if the word is composed entirely of allowed characters
                elif all(char in allowed_chars for char in word):
                    # It's a compound word made of allowed characters - this is OK
                    continue
                else:
                    violations.append(word)

        is_compliant = len(violations) == 0

        return is_compliant, violations

    def calculate_word_ratios(self, text: str, known_words: Set[str], new_words: Set[str]) -> Dict:
        # Get allowed characters
        known_chars = set()
        for word in known_words:
            known_chars.update(word)

        words = [w for w in jieba.cut(text) if w.strip() and not re.match(
            r'^[\\s，。！？、；：""''（）《》【】…—·]+$', w)]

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

        known_count = 0
        new_count = 0
        unknown_count = 0

        for w in words:
            if w in new_words:
                new_count += 1
            elif w in known_words:
                known_count += 1
            elif all(char in known_chars for char in w):
                # Compound word made from known characters
                known_count += 1
            else:
                unknown_count += 1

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

        all_words = known_words | set(new_words)
        best_result = None
        best_score = -1

        print("Timing generator construction...")
        start_time = time.time()
        # Create simple regex pattern that allows all vocabulary
        pattern = self.create_vocabulary_regex_pattern(
            known_words, set(new_words))
        constraint = regex_constraint(pattern)
        generator = Generator(self.outlines_model, constraint)
        generation_time = time.time() - start_time
        print(f"Generator construction took {generation_time:.2f} seconds")

        for attempt in range(max_attempts):
            # Create a prompt that strongly encourages using the new words
            # Include the new words multiple times and in different contexts
            new_words_str = '、'.join(new_words)
            story_prompt = f"""请写一个中文小故事，必须自然地包含以下词语：{new_words_str}。
            故事开始：
            {prompt}
            """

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
                is_compliant, violations = self.verify_vocabulary_compliance(
                    story_text, all_words)

                # Calculate ratios
                ratios = self.calculate_word_ratios(
                    story_text, known_words, set(new_words))

                # Calculate score with heavy emphasis on new word inclusion
                compliance_score = 1.0 if is_compliant else 0.0

                # Check which new words were actually used
                new_words_found = [w for w in new_words if w in story_text]
                new_word_coverage = len(
                    new_words_found) / len(new_words) if new_words else 1.0

                # Ratio score - prefer stories close to target ratio
                ratio_score = max(
                    0, 1.0 - abs(ratios['new_ratio'] - target_new_ratio) * 10)

                # Heavy weight on new word coverage
                total_score = (compliance_score * 0.2 +
                               new_word_coverage * 0.6 +
                               ratio_score * 0.2)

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

                # If we achieved perfect new word coverage and compliance, stop
                if is_compliant and new_word_coverage == 1.0:
                    print(
                        f"  ✓ Perfect result achieved on attempt {attempt + 1}")
                    break
                else:
                    missing_words = [
                        w for w in new_words if w not in story_text]
                    if missing_words:
                        print(
                            f"  Attempt {attempt + 1}: Missing words: {', '.join(missing_words)}")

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
                print(
                    f"  Compliance: {'Yes' if result['is_compliant'] else 'No'}")
                print(
                    f"  New words used: {len(result['new_words_used'])}/{len(new_words)}")
                print(
                    f"  Ratios - Known: {result['ratios']['known_ratio']:.1%}, New: {result['ratios']['new_ratio']:.1%}")
            else:
                print("✗ Generation failed")

        return results
    
    def generate_with_dynamic_vocabulary(self,
                                       prompt: str,
                                       known_words: Set[str],
                                       new_words: List[str],
                                       min_length: int = 100,
                                       max_length: int = 200,
                                       target_new_ratio: float = 0.05,
                                       max_attempts: int = 3) -> Dict:
        """Generate story using dynamic vocabulary generator (much faster)."""
        
        all_words = known_words | set(new_words)
        
        # Ensure dynamic generator is initialized/updated
        self._ensure_dynamic_generator(all_words)
        
        best_result = None
        best_score = -1
        
        for attempt in range(max_attempts):
            # Create a prompt that encourages using the new words
            new_words_str = '、'.join(new_words)
            story_prompt = f"""请写一个中文小故事，必须自然地包含以下词语：{new_words_str}。
            故事开始：
            {prompt}
            """
            
            # Generate using dynamic generator
            start_time = time.time()
            
            try:
                story_text = self.dynamic_generator.generate(
                    story_prompt,
                    max_new_tokens=max_length,
                    temperature=0.8,
                    top_p=0.9
                )
                
                generation_time = time.time() - start_time
                
                # Verify compliance
                is_compliant, violations = self.verify_vocabulary_compliance(
                    story_text, all_words)
                
                # Calculate ratios
                ratios = self.calculate_word_ratios(
                    story_text, known_words, set(new_words))
                
                # Calculate score
                compliance_score = 1.0 if is_compliant else 0.0
                
                # Check which new words were actually used
                new_words_found = [w for w in new_words if w in story_text]
                new_word_coverage = len(
                    new_words_found) / len(new_words) if new_words else 1.0
                
                # Ratio score
                ratio_score = max(
                    0, 1.0 - abs(ratios['new_ratio'] - target_new_ratio) * 10)
                
                total_score = (compliance_score * 0.2 +
                             new_word_coverage * 0.6 +
                             ratio_score * 0.2)
                
                result = {
                    'text': story_text,
                    'generation_time': generation_time,
                    'is_compliant': is_compliant,
                    'violations': violations,
                    'ratios': ratios,
                    'new_words_used': new_words_found,
                    'score': total_score,
                    'attempt': attempt + 1,
                    'method': 'dynamic'
                }
                
                if total_score > best_score:
                    best_score = total_score
                    best_result = result
                
                # If we achieved perfect results, stop
                if is_compliant and new_word_coverage == 1.0:
                    print(f"  ✓ Perfect result achieved on attempt {attempt + 1}")
                    break
                else:
                    missing_words = [w for w in new_words if w not in story_text]
                    if missing_words:
                        print(f"  Attempt {attempt + 1}: Missing words: {', '.join(missing_words)}")
                        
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
            'error': 'All generation attempts failed',
            'method': 'dynamic'
        }
