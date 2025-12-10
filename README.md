# Prophet: Neural Expert Prediction for MoE Inference

This artifact provides the code for training and evaluating Prophet predictors, as described in our OSDI paper.

Prophet is a neural expert prediction system that learns cross-layer routing dependencies in Mixture-of-Experts (MoE) models to enable predictive expert prefetching, achieving 1.5-10x latency improvements.

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Collect Routing Traces

```bash
python collect/collect_traces.py \
    --model mistralai/Mixtral-8x7B-v0.1 \
    --output_dir ./traces/mixtral \
    --samples 200
```

### 3. Train Predictor

```bash
python train/train_predictor.py \
    --source ./traces/mixtral/traces_wikitext.pkl \
    --save_path ./checkpoints/mixtral_wikitext.pt \
    --num_experts 8 --top_k 2 \
    --epochs 10 --batch_size 4096
```

### 4. Evaluate

```bash
python evaluate/evaluate_predictor.py \
    --predictor_path ./checkpoints/mixtral_wikitext.pt \
    --target_traces ./traces/mixtral/traces_gsm8k.pkl \
    --output_file ./results/accuracy.json \
    --num_experts 8 --top_k 2
```

## Directory Structure

```
prophet-artifact/
├── README.md                 # This file
├── LICENSE                   # MIT License
├── requirements.txt          # Python dependencies
│
├── prophet/                  # Core package
│   ├── model.py             # ProphetPredictor architecture
│   ├── configs.py           # Model configurations
│   └── utils.py             # Utility functions
│
├── collect/                  # Trace collection
│   ├── collect_traces.py    # Full-sequence collection
│   └── collect_traces_decode.py  # Decode-mode collection
│
├── train/                    # Predictor training
│   └── train_predictor.py   # Training script
│
├── evaluate/                 # Evaluation
│   ├── evaluate_predictor.py    # Accuracy evaluation
│   └── analyze_experts.py       # Routing pattern analysis
│
├── checkpoints/              # Pre-trained models
│   └── download_checkpoints.py  # HuggingFace download
│
└── scripts/                  # Example workflows
    ├── run_collection.sh
    ├── run_training.sh
    └── run_evaluation.sh
```

## Supported Models

| Model | HuggingFace ID | Experts | Top-K | Accuracy |
|-------|---------------|---------|-------|----------|
| Qwen1.5-MoE (M1) | Qwen/Qwen1.5-MoE-A2.7B | 60 | 4 | 80.4% |
| DeepSeek-16B (M2) | deepseek-ai/deepseek-moe-16b-base | 64 | 6 | 88.6% |
| GPT-OSS-20B (M3) | openai/gpt-oss-20b | 32 | 4 | 86.6% |
| Qwen3-30B (M4) | Qwen/Qwen3-30B-A3B | 128 | 8 | 80.4% |
| Mixtral-8x7B (M5) | mistralai/Mixtral-8x7B-v0.1 | 8 | 2 | 82.4% |

## Pre-trained Checkpoints

Download pre-trained predictors from HuggingFace Hub:

```bash
cd checkpoints
python download_checkpoints.py
```

## Hardware Requirements

- **Trace Collection**: NVIDIA GPU with 24GB+ VRAM (A100 recommended for larger models)
- **Training**: Single GPU, 24GB+ VRAM, ~3.5 hours on A100
- **Evaluation**: Single GPU, 16GB+ sufficient

## Model Architecture

Prophet uses a dense transformer architecture:

- **Parameters**: 8.4M (default configuration)
- **Encoder**: 4-layer Transformer with model_dim=320, heads=10
- **Features**: Expert embeddings, layer positional encoding, cross-layer attention, pattern memory bank
- **Loss**: Multi-label BCE for Top-K expert prediction

## License

MIT License - see [LICENSE](LICENSE) for details.
