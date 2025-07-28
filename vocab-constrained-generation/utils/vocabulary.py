"""Vocabulary management utilities for HSK levels."""

import jieba
from typing import Set, Dict, List, Tuple
from pathlib import Path
import re


class VocabularyManager:
    """Manages HSK vocabulary loading and organization."""
    
    def __init__(self):
        self.vocabularies: Dict[int, Set[str]] = {}
        
    def load_hsk_level(self, level: int) -> Set[str]:
        """Load vocabulary for a specific HSK level.
        
        Args:
            level: HSK level (1-6)
            
        Returns:
            Set of Chinese words for that level
        """
        if level in self.vocabularies:
            return self.vocabularies[level]
            
        vocab_file = Path(f"data/hsk{level}_vocab.txt")
        
        if not vocab_file.exists():
            raise FileNotFoundError(f"HSK level {level} vocabulary file not found: {vocab_file}")
            
        vocab = set()
        
        with open(vocab_file, 'r', encoding='utf-8') as f:
            for line in f:
                word = line.strip()
                if word and not word.startswith('﻿'):  # Skip BOM
                    # Clean BOM if present anywhere
                    word = word.replace('﻿', '')
                    vocab.add(word)
                    # Add to jieba for better segmentation
                    jieba.add_word(word)
                    
        self.vocabularies[level] = vocab
        return vocab
    
    def load_cumulative_hsk(self, max_level: int) -> Set[str]:
        """Load cumulative vocabulary up to a specific HSK level.
        
        HSK vocabulary is cumulative - higher levels include all lower level words.
        
        Args:
            max_level: Maximum HSK level to include (1-6)
            
        Returns:
            Set of all Chinese words from HSK 1 to max_level
        """
        cumulative_vocab = set()
        
        for level in range(1, max_level + 1):
            level_vocab = self.load_hsk_level(level)
            cumulative_vocab.update(level_vocab)
            
        return cumulative_vocab
    
    def load_vocabulary(self, hsk1_path: str = None, hsk2_path: str = None) -> Dict[str, Set[str]]:
        """Legacy method - load vocabulary from HSK files.
        
        For backward compatibility with existing code.
        """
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
        """Segment Chinese text into words."""
        return list(jieba.cut(text))
    
    def validate_text(self, text: str, allowed_words: Set[str]) -> Tuple[bool, List[str]]:
        """Check if text only contains allowed vocabulary.
        
        Args:
            text: Text to validate
            allowed_words: Set of allowed words
            
        Returns:
            Tuple of (is_valid, list_of_violations)
        """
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
        """Create regex pattern for allowed words.
        
        Args:
            vocabulary: Set of allowed words
            
        Returns:
            Regex pattern string
        """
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
        """Get statistics about HSK vocabulary sizes.
        
        Returns:
            Dictionary with statistics for each HSK level
        """
        stats = {}
        cumulative_total = 0
        
        for level in range(1, 7):
            try:
                level_vocab = self.load_hsk_level(level)
                cumulative_total += len(level_vocab)
                
                stats[f'hsk{level}_words'] = len(level_vocab)
                stats[f'hsk{level}_cumulative'] = cumulative_total
                
            except FileNotFoundError:
                stats[f'hsk{level}_words'] = 0
                stats[f'hsk{level}_cumulative'] = cumulative_total
                
        return stats