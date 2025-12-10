# Prophet Predictor Training

This directory contains the training script for Prophet predictors.

## Quick Start

```bash
python train_predictor.py \
    --source ../traces/mixtral/traces_wikitext.pkl \
    --save_path ../checkpoints/mixtral_wikitext.pt \
    --num_experts 8 \
    --top_k 2 \
    --epochs 10 \
    --batch_size 4096
```

## Arguments

| Argument | Required | Default | Description |
|----------|----------|---------|-------------|
| `--source` | Yes | - | Path to trace pickle file |
| `--save_path` | Yes | - | Path to save checkpoint |
| `--num_experts` | Yes | - | Number of experts in target model |
| `--top_k` | Yes | - | Top-K experts per token |
| `--epochs` | No | 10 | Training epochs |
| `--batch_size` | No | 4096 | Batch size |
| `--lr` | No | 1e-3 | Learning rate |
| `--model_dim` | No | 320 | Hidden dimension |
| `--num_layers` | No | 4 | Transformer layers |

## Model Architecture

The Prophet predictor uses:
- 4-layer Transformer encoder
- 8.4M parameters (default configuration)
- Cross-layer attention mechanism
- Pattern memory bank (64 patterns)
- Multi-label BCE loss for Top-K prediction

## Training Tips

1. **Batch Size**: Larger batch sizes (4096+) train faster and converge better
2. **Learning Rate**: 1e-3 works well for most configurations
3. **Epochs**: 10 epochs is usually sufficient for convergence
4. **Memory**: Training fits on a single GPU (24GB+ recommended)

## Output

The script saves:
- `{save_path}` - PyTorch state dict checkpoint
- `{save_path}_info.json` - Training metadata (epochs, accuracy, etc.)

## Cross-Domain Training

To train a predictor that generalizes across datasets:

```bash
# First, combine traces from multiple datasets
python -c "
import pickle
from pathlib import Path

traces = []
for f in Path('./traces/mixtral/').glob('traces_*.pkl'):
    with open(f, 'rb') as fp:
        traces.extend(pickle.load(fp))

with open('./traces/mixtral/traces_combined.pkl', 'wb') as fp:
    pickle.dump(traces, fp)
"

# Then train on combined traces
python train_predictor.py \
    --source ./traces/mixtral/traces_combined.pkl \
    --save_path ./checkpoints/mixtral_combined.pt \
    --num_experts 8 --top_k 2
```
