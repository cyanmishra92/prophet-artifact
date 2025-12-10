#!/usr/bin/env python3
"""
Collect routing traces from MoE models during DECODE mode.

Key difference from collect_traces.py:
- Processes tokens one at a time (simulating decode behavior)
- Captures routing patterns that match decode-time behavior
- Uses expanding window approach to avoid KV cache compatibility issues

This captures the actual routing patterns that occur during autoregressive
generation, which is the primary inference mode for LLMs.

Usage:
    python collect_traces_decode.py --model deepseek-ai/deepseek-moe-16b-base \
        --output_dir ./traces/deepseek_decode --samples 200 \
        --prefill_len 64 --decode_len 64
"""
import os
import sys

if "CUDA_VISIBLE_DEVICES" not in os.environ:
    os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2,3,4,5"

import argparse
import pickle
import re
import torch
import numpy as np
from pathlib import Path
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_dataset
import logging

sys.path.insert(0, str(Path(__file__).parent.parent))
from prophet.configs import get_model_config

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


class DecodeRoutingCollector:
    """Collects routing decisions during decode-mode inference."""

    def __init__(self, model, top_k, model_name):
        self.model = model
        self.top_k = top_k
        self.model_name = model_name.lower()
        self.hooks = []
        self.current_step_routing = {}

    def _register_hooks(self):
        """Register hooks on gate modules."""
        if "deepseek" in self.model_name:
            for name, module in self.model.named_modules():
                if name.endswith(".gate"):
                    match = re.search(r"layers\.(\d+)\.", name)
                    if match:
                        layer_idx = int(match.group(1))
                        hook = module.register_forward_hook(
                            lambda mod, inp, out, idx=layer_idx: self._gate_hook(idx, mod, inp, out)
                        )
                        self.hooks.append(hook)

    def _gate_hook(self, layer_idx, module, input, output):
        """Capture gate output and convert to top-k indices."""
        if isinstance(output, tuple):
            gate_out = output[0].detach()
        elif isinstance(output, torch.Tensor):
            gate_out = output.detach()
        else:
            return

        if gate_out.is_floating_point():
            gate_scores = torch.softmax(gate_out, dim=-1)
            _, indices = torch.topk(gate_scores, k=self.top_k, dim=-1)
            self.current_step_routing[layer_idx] = indices.cpu().numpy()
        else:
            self.current_step_routing[layer_idx] = gate_out.cpu().numpy()

    def _remove_hooks(self):
        """Remove all registered hooks."""
        for h in self.hooks:
            h.remove()
        self.hooks = []

    def collect_decode_routing(self, input_ids, prefill_len=64, decode_len=64):
        """
        Collect routing decisions during decode mode.

        Uses expanding window approach to simulate decode:
        - Process [0:prefill_len+1], capture routing for last token
        - Process [0:prefill_len+2], capture routing for last token
        - etc.

        Args:
            input_ids: Full sequence tokens [1, seq_len]
            prefill_len: Number of tokens to use for prefill context
            decode_len: Number of tokens to decode (collect routing for)

        Returns:
            routing_decisions: List of [decode_len, top_k] arrays, one per MoE layer
        """
        self._register_hooks()

        device = next(self.model.parameters()).device
        input_ids = input_ids.to(device)

        total_len = input_ids.shape[1]
        if total_len < prefill_len + decode_len:
            decode_len = total_len - prefill_len
            if decode_len <= 0:
                self._remove_hooks()
                return None

        all_routing = {}

        for step in range(decode_len):
            self.current_step_routing = {}

            current_end = prefill_len + step + 1
            current_input = input_ids[:, :current_end]

            with torch.no_grad():
                outputs = self.model(current_input, use_cache=False)

            for layer_idx, routing in self.current_step_routing.items():
                if layer_idx not in all_routing:
                    all_routing[layer_idx] = []

                if len(routing.shape) > 1 and routing.shape[0] > 1:
                    last_token_routing = routing[-1]
                elif len(routing.shape) > 1:
                    last_token_routing = routing.squeeze(0)
                else:
                    last_token_routing = routing

                all_routing[layer_idx].append(last_token_routing)

        self._remove_hooks()

        if not all_routing:
            return None

        sorted_layers = sorted(all_routing.keys())
        routing_decisions = []

        for layer_idx in sorted_layers:
            layer_routing = np.array(all_routing[layer_idx])
            routing_decisions.append(layer_routing)

        return routing_decisions


def main():
    parser = argparse.ArgumentParser(description="Collect decode-mode routing traces")
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--samples", type=int, default=200)
    parser.add_argument("--top_k", type=int, default=None)
    parser.add_argument("--prefill_len", type=int, default=64)
    parser.add_argument("--decode_len", type=int, default=64)
    parser.add_argument("--datasets", type=str, default="wikitext")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Get model config
    try:
        config = get_model_config(args.model)
        num_experts = config["experts"]
        top_k = args.top_k or config["top_k"]
    except ValueError:
        num_experts = 64
        top_k = args.top_k or 6

    # Load Model
    logger.info(f"Loading model {args.model}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    n_gpus = min(6, torch.cuda.device_count())
    max_memory = {i: "40GiB" for i in range(n_gpus)}
    max_memory["cpu"] = "64GiB"

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.float16,
        device_map="auto",
        max_memory=max_memory,
        trust_remote_code=True
    )
    model.eval()

    logger.info(f"Model loaded. Config: Experts={num_experts}, TopK={top_k}")
    logger.info(f"Decode mode: prefill_len={args.prefill_len}, decode_len={args.decode_len}")

    collector = DecodeRoutingCollector(model, top_k, args.model)
    datasets = args.datasets.split(",")

    for dataset_name in datasets:
        dataset_name = dataset_name.strip()
        output_file = output_dir / f"traces_decode_{dataset_name}.pkl"

        if output_file.exists():
            logger.info(f"Skipping {dataset_name}, already exists.")
            continue

        logger.info(f"Processing {dataset_name} in DECODE mode...")
        dataset, text_key = load_data(dataset_name)
        if not dataset:
            continue

        traces = []
        indices = list(range(len(dataset)))
        np.random.shuffle(indices)

        pbar = tqdm(total=args.samples, desc=f"{dataset_name} (decode)")

        for idx in indices:
            if len(traces) >= args.samples:
                break

            try:
                example = dataset[int(idx)]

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
                    max_length=args.prefill_len + args.decode_len + 50,
                    truncation=True,
                    return_tensors="pt"
                )

                if inputs["input_ids"].shape[1] < args.prefill_len + 10:
                    continue

                routing_decisions = collector.collect_decode_routing(
                    inputs["input_ids"],
                    prefill_len=args.prefill_len,
                    decode_len=args.decode_len
                )

                if routing_decisions is None or len(routing_decisions) == 0:
                    continue

                trace = {
                    "dataset": dataset_name,
                    "text_sample": text[:200],
                    "routing_decisions": routing_decisions,
                    "num_tokens": len(routing_decisions[0]) if routing_decisions else 0,
                    "prefill_len": args.prefill_len,
                    "decode_len": args.decode_len,
                    "mode": "decode",
                    "timestamp": 0
                }
                traces.append(trace)
                pbar.update(1)

            except Exception as e:
                logger.error(f"Error processing sample {idx}: {e}")
                continue

        pbar.close()

        if traces:
            with open(output_file, "wb") as f:
                pickle.dump(traces, f)
            logger.info(f"Saved {len(traces)} decode-mode traces to {output_file}")
        else:
            logger.warning(f"No traces collected for {dataset_name}")


if __name__ == "__main__":
    main()
