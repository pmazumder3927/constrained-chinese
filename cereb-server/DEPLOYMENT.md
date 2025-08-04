# Deployment Guide

## Prerequisites

1. Install Cerebrium CLI:
```bash
pip install cerebrium
```

2. Login to Cerebrium:
```bash
cerebrium login
```

## Deploy the Server

1. Navigate to the server directory:
```bash
cd cereb-server/
```

2. Deploy to Cerebrium:
```bash
cerebrium deploy
```

3. Check deployment status:
```bash
cerebrium get deployment
```

## Testing the Deployed API

Once deployed, you'll receive an endpoint URL. Test it using:

```bash
# Replace {project-id} with your actual project ID from Cerebrium dashboard
python test_api.py --remote "https://api.cortex.cerebrium.ai/v4/{project-id}/chinese-story-generator/run"

# For example, with your project ID:
python test_api.py --remote "https://api.cortex.cerebrium.ai/v4/p-739718dc/chinese-story-generator/run"
```

## Example API Calls

### Using curl:
```bash
curl -X POST "https://api.cortex.cerebrium.ai/v4/{project-id}/chinese-story-generator/run" \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "今天天气很好",
    "hsk_level": 1,
    "target_words": ["朋友", "高兴"],
    "max_tokens": 150
  }'
```

### Using Python:
```python
import requests

response = requests.post(
    "https://api.cortex.cerebrium.ai/v4/{project-id}/chinese-story-generator/run",
    json={
        "prompt": "春天来了",
        "vocabulary": ["春天", "花", "鸟", "唱", "歌", "美丽", "树", "绿色"],
        "target_words": ["花", "鸟"],
        "temperature": 0.9
    }
)

print(response.json())
```

## Monitoring and Logs

View logs:
```bash
cerebrium logs
```

Check metrics:
```bash
cerebrium get metrics
```

## Cost Optimization

- The server uses NVIDIA L4 GPU (24GB VRAM) which is cost-effective for the 4B model
- Min replicas set to 0 for auto-scaling down when not in use
- Billed per second of actual usage

## Troubleshooting

1. **Out of Memory**: If you encounter OOM errors, consider:
   - Reducing `max_tokens`
   - Using a smaller batch size
   - Upgrading to a larger GPU

2. **Slow Cold Starts**: FIXED - Model now preloads during container startup
   - Previously took 30-60s on first request
   - Now model loads during container initialization (~15-20s total startup)
   - First request is served immediately after container is ready
   - For always-on availability, consider setting `min_replicas: 1`

3. **Generation Quality**: Adjust these parameters:
   - `temperature`: Lower (0.5-0.7) for more focused output
   - `top_p`: Adjust nucleus sampling (0.8-0.95)
   - `max_attempts`: Increase for better target word inclusion