# Vocabulary-Constrained Chinese Text Generation

A comprehensive benchmark for strict word-level vocabulary constraints in Chinese text generation.

## ⚠️ Important Finding

**The Core Challenge**: Chinese text lacks explicit word boundaries, making vocabulary-constrained generation ambiguous. When vocabulary contains both individual characters and compounds (e.g., "小", "狗", "小狗"), it's unclear whether "小狗" should be one word or two.

## What This Does

Ensures generated text contains **ONLY exact words from the vocabulary** - no character combinations allowed.

For example, if vocabulary has "看" and "书" but not "看书":
- ❌ "看书" is NOT allowed (even though both characters are in vocabulary)
- ✅ "看 书" or "看，书" is allowed (with punctuation/space between)

## Approaches

1. **Guidance Regex** - Word-level regex constraints (83.3% success)
2. **Logits Processor** - Multi-interpretation tracking (83.3% success) 
3. **Boundary-Aware** - Explicit word boundaries (50.0% success)
4. **Outlines** - Regex patterns (25.0% success)

## Setup

```bash
pip install -r requirements.txt
```

## Run Benchmark

### Quick Test
```bash
python run_benchmark.py
```

### Comprehensive Benchmark
The benchmark tests all approaches across HSK levels 1-6 with:
- Vocabulary compliance validation
- Semantic quality evaluation using a larger critic model
- Performance metrics and visualizations
- Sample generation logging

## Key Implementation Details

### Regex Pattern (Outlines & Guidance)
```python
# Sort words by length (longest first)
sorted_words = sorted(vocabulary, key=len, reverse=True)
# Only match exact vocabulary words
pattern = f'^(({word1}|{word2}|...)|[punctuation])+$'
```

### Logits Processor
- Uses trie structure to track multi-token words
- Only allows token continuations that form valid vocabulary words
- Prevents invalid character combinations during generation

## Results

From comprehensive testing with strict word-level validation:

| Approach | Compliance | Semantic Score | Avg Time | Key Feature |
|----------|------------|----------------|----------|-------------|
| **Guidance Regex** | 83.3% | 4.2/5 | 1.00s | Best overall, FSM-optimized regex |
| **Logits Processor** | 83.3% | 4.0/5 | 2.82s | Dynamic programming validation |
| **Outlines** | 25.0% | 3.5/5 | 0.98s | Simple regex, allows compounds |

### Key Findings

1. **Root Cause**: Chinese lacks word boundaries, making it ambiguous whether "小猫" should be:
   - One word (blocked if not in vocabulary)
   - Two words "小" + "猫" (allowed if both in vocabulary)

2. **Best Solution**: The improved logits processor now tracks all valid interpretations and achieves 83.3% success (tied with Guidance)

3. **Semantic Quality**: All approaches produce readable text, with Guidance scoring highest on coherence

4. **Performance**: Guidance is fastest despite using regex, due to FSM optimization

5. **HSK Levels**: Higher HSK levels (4-6) show better semantic quality due to richer vocabulary

See [RESULTS.md](RESULTS.md) for detailed analysis.

## Files

- `comprehensive_benchmark.py` - Main benchmark with semantic evaluation
- `run_benchmark.py` - Simple script to run the benchmark
- `approaches/` - Implementation of each approach (standardized)
- `utils/vocabulary.py` - HSK vocabulary management (levels 1-6)
- `data/` - HSK vocabulary files for all 6 levels
- `results/` - Benchmark results, visualizations, and sample generations