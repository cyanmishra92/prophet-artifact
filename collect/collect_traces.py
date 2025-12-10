#!/usr/bin/env python3
"""
Collect routing traces from MoE models during full-sequence inference.

This script runs MoE models on various datasets and captures which experts
are selected for each token at each layer. These traces are used to train
the Prophet predictor.

Usage:
    python collect_traces.py --model mistralai/Mixtral-8x7B-v0.1 \
        --output_dir ./traces/mixtral --samples 200

Supported Models:
    - Mixtral-8x7B (mistralai/Mixtral-8x7B-v0.1)
    - Qwen1.5-MoE (Qwen/Qwen1.5-MoE-A2.7B)
    - Qwen3-30B (Qwen/Qwen3-30B-A3B)
    - DeepSeek-MoE-16B (deepseek-ai/deepseek-moe-16b-base)
    - GPT-OSS-20B (openai/gpt-oss-20b)
"""
import os
import sys

# Limit GPUs before importing torch
if "CUDA_VISIBLE_DEVICES" not in os.environ:
    os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2,3,4,5"

import argparse
import pickle
import torch
import numpy as np
from pathlib import Path
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig
from datasets import load_dataset
import logging

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))
from prophet.configs import get_model_config, DATASETS

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_data(dataset_name, split="train"):
    """Load dataset from HuggingFace."""
    try:
        if dataset_name == "wikitext":
            return load_dataset("wikitext", "wikitext-2-raw-v1", split=split), "text"
        elif dataset_name == "natural_questions":
            return load_dataset("natural_questions", split=split), None
        elif dataset_name == "squad":
            return load_dataset("squad", split=split), None
        elif dataset_name == "gsm8k":
            return load_dataset("gsm8k", "main", split=split), "question"
        elif dataset_name == "humaneval":
            return load_dataset("openai_humaneval", split="test"), "prompt"
        elif dataset_name == "alpaca":
            return load_dataset("tatsu-lab/alpaca", split="train"), "instruction"
    except Exception as e:
        logger.error(f"Failed to load {dataset_name}: {e}")
        return None, None
    return None, None


def main():
    parser = argparse.ArgumentParser(description="Collect routing traces from MoE models")
    parser.add_argument("--model", type=str, required=True,
                       help="HuggingFace model ID (e.g., mistralai/Mixtral-8x7B-v0.1)")
    parser.add_argument("--output_dir", type=str, required=True,
                       help="Directory to save trace files")
    parser.add_argument("--samples", type=int, default=200,
                       help="Number of samples to collect per dataset")
    parser.add_argument("--top_k", type=int, default=None,
                       help="Top-K experts to select (auto-detected if not specified)")
    parser.add_argument("--datasets", type=str, default=",".join(DATASETS),
                       help="Comma-separated list of datasets")
    parser.add_argument("--max_length", type=int, default=512,
                       help="Maximum sequence length")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Get model config
    try:
        config = get_model_config(args.model)
        num_experts = config["experts"]
        top_k = args.top_k or config["top_k"]
    except ValueError:
        logger.warning(f"Unknown model, using defaults: experts=64, top_k=4")
        num_experts = 64
        top_k = args.top_k or 4

    # Load Model
    logger.info(f"Loading model {args.model}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True
    )
    model.eval()

    logger.info(f"Model loaded. Config: Experts={num_experts}, TopK={top_k}")

    datasets = [d.strip() for d in args.datasets.split(",")]
    logger.info(f"Will collect from datasets: {datasets}")

    for dataset_name in datasets:
        output_file = output_dir / f"traces_{dataset_name}.pkl"
        if output_file.exists():
            logger.info(f"Skipping {dataset_name}, already exists.")
            continue

        logger.info(f"Processing {dataset_name}...")
        dataset, text_key = load_data(dataset_name)
        if not dataset:
            continue

        traces = []
        indices = list(range(len(dataset)))
        np.random.shuffle(indices)

        pbar = tqdm(total=args.samples, desc=dataset_name)

        for idx in indices:
            if len(traces) >= args.samples:
                break

            try:
                example = dataset[int(idx)]

                # Extract text
                if text_key:
                    text = example[text_key]
                elif dataset_name == "natural_questions":
                    q = example.get("question", {}).get("text", "")
                    c = " ".join(example.get("document", {}).get("tokens", []))[:500]
                    text = f"Question: {q} Context: {c}"
                elif dataset_name == "squad":
                    text = f"Question: {example['question']} Context: {example['context']}"
                else:
                    continue

                if not text or len(str(text).strip()) < 10:
                    continue

                inputs = tokenizer(
                    text,
                    max_length=args.max_length,
                    truncation=True,
                    padding="max_length",
                    return_tensors="pt"
                ).to(model.device)

                with torch.no_grad():
                    # For DeepSeek, use hooks to capture router logits
                    router_logits_captured = []
                    hooks = []

                    if "deepseek" in args.model.lower():
                        def get_router_logits_hook(module, input, output):
                            if isinstance(output, tuple):
                                item = output[0]
                            elif isinstance(output, torch.Tensor):
                                item = output
                            else:
                                return
                            if isinstance(item, torch.Tensor):
                                router_logits_captured.append(item.detach().cpu())

                        for name, module in model.named_modules():
                            if name.endswith(".gate"):
                                hooks.append(module.register_forward_hook(get_router_logits_hook))

                    # Forward pass
                    if "deepseek" in args.model.lower():
                        outputs = model(
                            input_ids=inputs["input_ids"],
                            attention_mask=inputs["attention_mask"],
                            use_cache=False
                        )
                    else:
                        outputs = model(
                            input_ids=inputs["input_ids"],
                            attention_mask=inputs["attention_mask"],
                            output_router_logits=True
                        )

                    # Cleanup hooks
                    for h in hooks:
                        h.remove()

                    # Process Router Logits
                    routing_decisions = []

                    if "deepseek" in args.model.lower():
                        for logits in router_logits_captured:
                            if len(logits.shape) == 2:
                                b, s = inputs["input_ids"].shape
                                if logits.shape[0] == b * s:
                                    logits = logits.view(b, s, -1)

                            if logits.dtype in [torch.int32, torch.int64]:
                                if logits.dim() == 3:
                                    routing_decisions.append(logits.squeeze(0).numpy()[:, :top_k])
                                else:
                                    routing_decisions.append(logits.numpy())
                            else:
                                gate_scores = torch.softmax(logits, dim=-1)
                                _, selected_experts = torch.topk(gate_scores, top_k, dim=-1)
                                routing_decisions.append(selected_experts.squeeze(0).cpu().numpy())
                    else:
                        # Standard HuggingFace MoE (Mixtral, Qwen)
                        if hasattr(outputs, 'router_logits') and outputs.router_logits:
                            for logits in outputs.router_logits:
                                if len(logits.shape) == 2:
                                    b, s = inputs["input_ids"].shape
                                    logits = logits.view(b, s, -1)

                                gate_scores = torch.softmax(logits, dim=-1)
                                _, selected_experts = torch.topk(gate_scores, top_k, dim=-1)
                                routing_decisions.append(selected_experts.squeeze(0).cpu().numpy())

                    if not routing_decisions:
                        continue

                    trace = {
                        "dataset": dataset_name,
                        "text_sample": text[:200],
                        "routing_decisions": routing_decisions,
                        "num_tokens": inputs["input_ids"].shape[1],
                        "timestamp": 0
                    }
                    traces.append(trace)
                    pbar.update(1)

            except Exception as e:
                logger.error(f"Error processing sample {idx}: {e}")
                continue

        pbar.close()

        with open(output_file, "wb") as f:
            pickle.dump(traces, f)
        logger.info(f"Saved {len(traces)} traces to {output_file}")


if __name__ == "__main__":
    main()
