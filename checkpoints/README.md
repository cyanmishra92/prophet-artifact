# Pre-trained Prophet Checkpoints

Pre-trained Prophet predictors are available on HuggingFace Hub.

## Download

Use the provided script to download all checkpoints:

```bash
python download_checkpoints.py
```

Or download specific models:

```bash
python download_checkpoints.py --models mixtral qwen
```

## Available Checkpoints

| Model | Checkpoint | Accuracy | Size |
|-------|------------|----------|------|
| Mixtral-8x7B | `prophet-mixtral-8x7b` | 82.4% | ~34MB |
| Qwen1.5-MoE | `prophet-qwen15-moe` | 80.4% | ~34MB |
| Qwen3-30B | `prophet-qwen3-30b` | 80.4% | ~34MB |
| DeepSeek-MoE-16B | `prophet-deepseek-16b` | 88.6% | ~34MB |
| GPT-OSS-20B | `prophet-gpt-oss-20b` | 86.6% | ~34MB |

## Manual Download

Checkpoints can also be downloaded manually from:
```
https://huggingface.co/prophet-moe/
```

## Checkpoint Format

Each checkpoint is a PyTorch state dict containing:
- Expert embeddings
- Layer embeddings
- Transformer encoder weights
- Cross-layer attention weights
- Pattern memory
- Prediction head weights

Load with:
```python
import torch
from prophet.model import ProphetPredictor

predictor = ProphetPredictor(
    num_experts=8,  # Adjust for your model
    top_k=2
)
predictor.load_state_dict(torch.load('checkpoint.pt'))
```
