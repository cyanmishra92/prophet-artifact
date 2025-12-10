# Trace Collection

This directory contains scripts for collecting routing traces from MoE models.

## Scripts

### `collect_traces.py`
Collects routing traces during full-sequence inference (prefill mode).

```bash
python collect_traces.py \
    --model mistralai/Mixtral-8x7B-v0.1 \
    --output_dir ./traces/mixtral \
    --samples 200 \
    --datasets wikitext,gsm8k,humaneval
```

### `collect_traces_decode.py`
Collects routing traces during decode mode (single-token generation).

```bash
python collect_traces_decode.py \
    --model deepseek-ai/deepseek-moe-16b-base \
    --output_dir ./traces/deepseek_decode \
    --samples 200 \
    --prefill_len 64 \
    --decode_len 64
```

## Supported Models

| Model | HuggingFace ID | Experts | Top-K |
|-------|---------------|---------|-------|
| Mixtral-8x7B | mistralai/Mixtral-8x7B-v0.1 | 8 | 2 |
| Qwen1.5-MoE | Qwen/Qwen1.5-MoE-A2.7B | 60 | 4 |
| Qwen3-30B | Qwen/Qwen3-30B-A3B | 128 | 8 |
| DeepSeek-MoE-16B | deepseek-ai/deepseek-moe-16b-base | 64 | 6 |
| GPT-OSS-20B | openai/gpt-oss-20b | 32 | 4 |

## Supported Datasets

- `wikitext` - Language modeling (WikiText-2)
- `natural_questions` - Open-domain QA
- `squad` - Reading comprehension
- `gsm8k` - Mathematical reasoning
- `humaneval` - Code generation
- `alpaca` - Instruction following

## Output Format

Traces are saved as pickle files with the following structure:

```python
[
    {
        "dataset": "wikitext",
        "text_sample": "First 200 chars of input...",
        "routing_decisions": [
            # List of numpy arrays, one per MoE layer
            # Shape: [sequence_length, top_k]
        ],
        "num_tokens": 512,
        "timestamp": 0
    },
    ...
]
```

## Hardware Requirements

- GPU: NVIDIA GPU with 24GB+ VRAM (A100 recommended)
- For larger models (Qwen3-30B, Mixtral-8x7B), multi-GPU setup recommended
- The scripts automatically distribute models across available GPUs
