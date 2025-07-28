# Outlines Vocabulary-Constrained Chinese Generation

A focused implementation of vocabulary-constrained text generation using the Outlines library, specifically designed for Chinese language generation with HSK vocabulary constraints.

## Overview

This project demonstrates how to use Outlines to generate Chinese text that strictly adheres to a predefined vocabulary (HSK levels). It uses regex patterns to ensure that only words from the allowed vocabulary are generated.

## Features

- Strict vocabulary enforcement using Outlines regex constraints
- Support for HSK (Hanyu Shuiping Kaoshi) vocabulary levels 1-6
- Efficient token-level constraint application
- Clean, minimal implementation focused on the Outlines approach

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```python
from outlines_constrained import OutlinesApproach
from vocabulary import VocabularyManager

# Load vocabulary
vocab_manager = VocabularyManager()
vocab = vocab_manager.load_vocabulary("data/hsk1_vocab.txt", "data/hsk2_vocab.txt")

# Initialize approach
approach = OutlinesApproach()

# Generate constrained text
result = approach.generate(
    prompt="今天天气",
    known_words=vocab['all'],
    unknown_words=set(),
    max_length=50
)

print(result['text'])
```

## Example

Run the example script:

```bash
python example.py
```

## How It Works

The implementation uses Outlines' regex constraint feature to create a pattern that matches only words from the allowed vocabulary. The pattern is constructed as:

```
((word1|word2|...|wordN)|[punctuation])+
```

This ensures that the model can only generate tokens that form valid words from the vocabulary or allowed punctuation marks.

## HSK Vocabulary

The project includes HSK vocabulary files for levels 1-6:
- HSK 1: ~150 words (most basic)
- HSK 2: ~300 words
- HSK 3: ~600 words
- HSK 4: ~1,200 words
- HSK 5: ~2,500 words
- HSK 6: ~5,000 words (most advanced)

## License

MIT