
import jieba
from typing import Set, Dict, List
from pathlib import Path
import re
import json


class VocabularyManager:
    
    def __init__(self):
        self.vocabularies: Dict[int, Set[str]] = {}
        
    def load_hsk_level(self, level: int) -> Set[str]:
        if level in self.vocabularies:
            return self.vocabularies[level]
            
        vocab_file = Path(f"data/hsk-{level}.json")
        
        if not vocab_file.exists():
            raise FileNotFoundError(f"HSK level {level} vocabulary file not found: {vocab_file}")
            
        vocab = set()
        
        with open(vocab_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
            for entry in data:
                # Add the simplified form
                word = entry.get('simplified', '')
                if word:
                    vocab.add(word)
                    # Add to jieba for better segmentation
                    jieba.add_word(word)
                    
        self.vocabularies[level] = vocab
        return vocab
    
    def load_cumulative_hsk(self, max_level: int) -> Set[str]:
        # Since the new files are inclusive, just load the requested level
        return self.load_hsk_level(max_level)
    
    def load_vocabulary(self, hsk1_path: str = None, hsk2_path: str = None) -> Dict[str, Set[str]]:
        if hsk1_path and hsk2_path:
            # Legacy behavior
            known_words = set()
            unknown_words = set()
            
            with open(hsk1_path, 'r', encoding='utf-8') as f:
                for line in f:
                    word = line.strip().replace('﻿', '')
                    if word and not word.startswith('#'):
                        known_words.add(word)
                        jieba.add_word(word)
                        
            with open(hsk2_path, 'r', encoding='utf-8') as f:
                for line in f:
                    word = line.strip().replace('﻿', '')
                    if word and not word.startswith('#'):
                        unknown_words.add(word)
                        jieba.add_word(word)
                        
            all_words = known_words | unknown_words
            
            return {
                'known': known_words,
                'unknown': unknown_words,
                'all': all_words
            }
        else:
            # Default to HSK 1 and 2
            hsk1 = self.load_hsk_level(1)
            hsk2 = self.load_hsk_level(2)
            
            return {
                'known': hsk1,
                'unknown': hsk2,
                'all': hsk1 | hsk2
            }
    
    def segment_text(self, text: str) -> List[str]:
        return list(jieba.cut(text))
    
    def validate_text(self, text: str, allowed_words: Set[str]) -> Tuple[bool, List[str]]:
        segments = self.segment_text(text)
        violations = []
        
        for segment in segments:
            # Skip punctuation and whitespace
            if re.match(r'^\s*$', segment) or segment in '，。！？、；：""''（）《》【】 \n\t':
                continue
                
            if segment not in allowed_words:
                violations.append(segment)
                
        return len(violations) == 0, violations
    
    def create_regex_pattern(self, vocabulary: Set[str]) -> str:
        # Sort by length (longest first) to ensure proper matching
        sorted_words = sorted(vocabulary, key=len, reverse=True)
        # Escape special regex characters
        escaped_words = [re.escape(word) for word in sorted_words]
        # Add punctuation patterns
        punct_chars = '，。！？、；：""''（）《》【】\\s\\n\\t'
        # Combine into pattern
        word_pattern = '|'.join(escaped_words)
        return f'(({word_pattern})|[{punct_chars}])+'
    
    def get_hsk_statistics(self) -> Dict[str, int]:
        stats = {}
        previous_vocab = set()
        
        for level in range(1, 7):
            try:
                level_vocab = self.load_hsk_level(level)
                
                # Calculate new words added at this level
                new_words = level_vocab - previous_vocab
                
                stats[f'hsk{level}_words'] = len(new_words)
                stats[f'hsk{level}_cumulative'] = len(level_vocab)
                
                previous_vocab = level_vocab
                
            except FileNotFoundError:
                stats[f'hsk{level}_words'] = 0
                stats[f'hsk{level}_cumulative'] = len(previous_vocab)
                
        return stats