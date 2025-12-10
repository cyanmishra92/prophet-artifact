#!/usr/bin/env python3
"""
Evaluate Prophet predictor accuracy on test traces.

This script measures prediction accuracy (intersection over K) on held-out
routing traces. It supports cross-domain evaluation for testing generalization.

Usage:
    python evaluate_predictor.py \
        --predictor_path ./checkpoints/mixtral_wikitext.pt \
        --target_traces ./traces/mixtral/traces_gsm8k.pkl \
        --output_file ./results/mixtral_wiki_to_gsm8k.json \
        --num_experts 8 --top_k 2
"""
import os
import sys
import argparse
import pickle
import torch
import numpy as np
import json
from pathlib import Path
import logging
import time

sys.path.insert(0, str(Path(__file__).parent.parent))
from prophet.model import ProphetPredictor
from prophet.utils import prepare_eval_data

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Evaluate Prophet predictor")
    parser.add_argument("--predictor_path", type=str, required=True,
                       help="Path to trained predictor checkpoint")
    parser.add_argument("--target_traces", type=str, required=True,
                       help="Path to test traces pickle file")
    parser.add_argument("--output_file", type=str, required=True,
                       help="Path to save evaluation results (JSON)")
    parser.add_argument("--num_experts", type=int, required=True,
                       help="Number of experts in the model")
    parser.add_argument("--top_k", type=int, required=True,
                       help="Top-K experts per token")
    parser.add_argument("--batch_size", type=int, default=4096,
                       help="Batch size for inference")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Using device: {device}")

    # Load checkpoint
    logger.info(f"Loading checkpoint from {args.predictor_path}")
    checkpoint = torch.load(args.predictor_path, map_location=device)

    # Infer max_moe_layers from checkpoint
    if "layer_embedding.weight" in checkpoint:
        max_moe_layers = checkpoint["layer_embedding.weight"].shape[0]
    else:
        max_moe_layers = 32

    # Initialize model
    predictor = ProphetPredictor(
        num_experts=args.num_experts,
        top_k=args.top_k,
        model_dim=320,
        num_layers=4,
        max_moe_layers=max_moe_layers
    ).to(device)

    predictor.load_state_dict(checkpoint)
    predictor.eval()

    # Load traces
    logger.info(f"Loading traces from {args.target_traces}")
    with open(args.target_traces, 'rb') as f:
        traces = pickle.load(f)

    # Prepare data
    logger.info("Processing traces...")
    np_experts, np_layers, target_indices_list = prepare_eval_data(
        traces, args.num_experts, context_window=3
    )

    if len(np_experts) == 0:
        logger.warning("No evaluation samples found")
        accuracy = 0.0
    else:
        num_samples = len(np_experts)
        logger.info(f"Generated {num_samples} evaluation samples")

        # Move to GPU
        t_experts = torch.from_numpy(np_experts).to(device)
        t_layers = torch.from_numpy(np_layers).to(device)

        # Create multi-hot targets on GPU
        t_targets_multihot = torch.zeros((num_samples, args.num_experts), device=device)

        rows = []
        cols = []
        for i, targets in enumerate(target_indices_list):
            for t in targets:
                if 0 <= t < args.num_experts:
                    rows.append(i)
                    cols.append(t)

        if rows:
            t_rows = torch.LongTensor(rows).to(device)
            t_cols = torch.LongTensor(cols).to(device)
            t_targets_multihot.index_put_((t_rows, t_cols), torch.tensor(1.0, device=device))

        logger.info("Running inference...")

        total_intersection = 0
        total_k = 0

        start_time = time.time()

        with torch.no_grad():
            for i in range(0, num_samples, args.batch_size):
                b_experts = t_experts[i:i + args.batch_size]
                b_layers = t_layers[i:i + args.batch_size]
                b_targets = t_targets_multihot[i:i + args.batch_size]

                outputs = predictor(b_experts, b_layers)

                # Get Top-K predictions
                _, top_indices = torch.topk(outputs['expert_logits'], args.top_k, dim=-1)

                # Create multi-hot for predictions
                b_preds_multihot = torch.zeros_like(b_targets)
                b_preds_multihot.scatter_(1, top_indices, 1.0)

                # Intersection
                intersection = (b_preds_multihot * b_targets).sum().item()
                total_intersection += intersection
                total_k += (b_targets.size(0) * args.top_k)

        inference_time = time.time() - start_time
        logger.info(f"Inference complete in {inference_time:.2f}s")

        accuracy = total_intersection / max(total_k, 1)

    logger.info(f"Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")

    # Save results
    result = {
        "predictor": args.predictor_path,
        "target": args.target_traces,
        "accuracy": accuracy,
        "num_samples": len(np_experts) if len(np_experts) > 0 else 0,
        "num_experts": args.num_experts,
        "top_k": args.top_k
    }

    Path(args.output_file).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_file, 'w') as f:
        json.dump(result, f, indent=2)

    logger.info(f"Results saved to {args.output_file}")


if __name__ == "__main__":
    main()
