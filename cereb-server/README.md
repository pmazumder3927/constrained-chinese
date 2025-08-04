# Chinese Story Generator Server

A GPU-powered server for generating Chinese stories with vocabulary constraints, deployed on Cerebrium.

## Features

- Generate Chinese stories with controlled vocabulary
- Support for HSK levels 1-6
- Target word inclusion with retry logic
- Fast dynamic vocabulary updates
- GPU-accelerated inference

## API Endpoint

### Generate Story

**Endpoint**: `POST https://api.cortex.cerebrium.ai/v4/{project-id}/chinese-story-generator/run`

Note: Replace `{project-id}` with your actual project ID (e.g., `p-739718dc`)

**Request Body**:
```json
{
  "prompt": "今天天气很好",
  "vocabulary": ["天气", "朋友", "高兴"],  // Optional: custom vocabulary
  "target_words": ["朋友", "高兴"],        // Optional: words to include
  "hsk_level": 1,                          // Optional: HSK level (1-6)
  "max_tokens": 200,                       // Optional: max generation length
  "temperature": 0.8,                      // Optional: sampling temperature
  "top_p": 0.9,                           // Optional: nucleus sampling
  "max_attempts": 3                        // Optional: retries for target words
}
```

**Response**:
```json
{
  "generated_text": "今天天气很好，我和朋友一起去公园玩。我们都很高兴...",
  "generation_time": 2.34,
  "vocabulary_size": 178,
  "attempts_used": 1
}
```

## Parameters

- **prompt** (required): The starting text for story generation
- **vocabulary** (optional): List of allowed vocabulary words. If not provided, uses HSK level or defaults to HSK1
- **target_words** (optional): Words that should appear in the generated story
- **hsk_level** (optional): HSK vocabulary level to use (1-6)
- **max_tokens** (optional): Maximum tokens to generate (default: 200)
- **temperature** (optional): Sampling temperature 0.0-1.0 (default: 0.8)
- **top_p** (optional): Nucleus sampling parameter (default: 0.9)
- **max_attempts** (optional): Maximum attempts to include target words (default: 3)

## Local Testing

```bash
# Test basic generation
cerebrium run main.py::run --prompt "今天是个好天气"

# Test with HSK level
cerebrium run main.py::run --prompt "春天来了" --hsk_level 2

# Test with target words
cerebrium run main.py::run --prompt "今天我和" --target_words '["朋友", "高兴", "一起"]'
```

## Deployment

```bash
# Deploy to Cerebrium
cerebrium deploy

# Check deployment status
cerebrium get deployment
```

## Model

Uses Qwen3-4B model with optimized Chinese generation and vocabulary constraints.
- To change model, edit `MODEL_NAME` in `fast_loader.py` line 15
- Model files are automatically cached in persistent storage
- Old models are automatically cleaned up to save space

## Performance

### Cold Boot Optimization Strategy
1. **Persistent Storage**: Models cached in `/persistent-storage` across cold starts
2. **Tensorizer**: 30-50% faster model loading from optimized format
3. **NVIDIA CUDA Runtime**: Optimized base image for GPU workloads
4. **Preload on Startup**: Model loads during container init, not on first request
5. **Detailed Timing Logs**: Track exactly where time is spent during cold boot

### Performance
- **Generation**: 2-5s per request
- **Model uses Tensorizer for faster loading from storage
- **Warmup inference run during startup for JIT compilation
- **Supports multiple concurrent requests with auto-scaling