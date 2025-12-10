#!/usr/bin/env python3
"""
Train Prophet predictor on collected routing traces.

This script trains the Prophet neural expert predictor using routing traces
collected from MoE models. The predictor learns to predict which experts
will be selected at the next layer given the routing history.

Features:
- Vectorized data loading for efficiency
- Full dataset GPU pre-loading
- Large batch training support
- Automatic checkpoint saving

Usage:
    python train_predictor.py \
        --source ./traces/mixtral/traces_wikitext.pkl \
        --save_path ./checkpoints/mixtral_wikitext.pt \
        --num_experts 8 --top_k 2 \
        --epochs 10 --batch_size 4096
"""
import os
import sys
import argparse
import pickle
import torch
import numpy as np
from pathlib import Path
from tqdm import tqdm
import logging
import time

sys.path.insert(0, str(Path(__file__).parent.parent))
from prophet.model import ProphetPredictor, ProphetTrainer
from prophet.utils import prepare_training_data

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Train Prophet predictor")
    parser.add_argument("--source", type=str, required=True,
                       help="Path to source traces pickle file")
    parser.add_argument("--save_path", type=str, required=True,
                       help="Path to save trained model checkpoint")
    parser.add_argument("--num_experts", type=int, required=True,
                       help="Number of experts in the target MoE model")
    parser.add_argument("--top_k", type=int, required=True,
                       help="Top-K experts selected per token")
    parser.add_argument("--epochs", type=int, default=10,
                       help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=4096,
                       help="Batch size for training")
    parser.add_argument("--lr", type=float, default=1e-3,
                       help="Learning rate")
    parser.add_argument("--model_dim", type=int, default=320,
                       help="Model hidden dimension")
    parser.add_argument("--num_layers", type=int, default=4,
                       help="Number of transformer layers")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Using device: {device}")

    # Load traces
    logger.info(f"Loading traces from {args.source}")
    with open(args.source, 'rb') as f:
        traces = pickle.load(f)

    logger.info(f"Loaded {len(traces)} traces")

    # Prepare data
    logger.info("Processing traces into training data...")
    np_experts, np_layers, np_targets = prepare_training_data(
        traces, args.num_experts, context_window=3
    )

    num_samples = len(np_targets)
    logger.info(f"Generated {num_samples} training samples")

    # Move to GPU
    t_experts = torch.from_numpy(np_experts).to(device)
    t_layers = torch.from_numpy(np_layers).to(device)
    t_targets = torch.from_numpy(np_targets).to(device)

    logger.info(f"Data loaded to {device}. "
                f"Memory usage: {torch.cuda.memory_allocated() / 1024**2:.2f} MB")

    # Determine max layer index for embedding size
    max_layer_idx = int(torch.max(t_layers).item())
    max_moe_layers = max(32, max_layer_idx + 1)

    # Initialize Model
    logger.info(f"Initializing predictor with max_moe_layers={max_moe_layers}")
    predictor = ProphetPredictor(
        num_experts=args.num_experts,
        top_k=args.top_k,
        model_dim=args.model_dim,
        num_layers=args.num_layers,
        max_moe_layers=max_moe_layers
    ).to(device)

    total_params = sum(p.numel() for p in predictor.parameters())
    logger.info(f"Model parameters: {total_params / 1e6:.2f}M")

    trainer = ProphetTrainer(predictor, learning_rate=args.lr)

    # Train
    logger.info(f"Training for {args.epochs} epochs with batch size {args.batch_size}")

    start_time = time.time()

    for epoch in range(args.epochs):
        # Shuffle indices
        indices = torch.randperm(num_samples, device=device)

        epoch_loss = 0
        epoch_acc = 0
        steps = 0

        pbar = tqdm(range(0, num_samples, args.batch_size),
                   desc=f"Epoch {epoch+1}/{args.epochs}")

        for i in pbar:
            batch_idx = indices[i:i + args.batch_size]

            # Slice directly from GPU tensors
            b_experts = t_experts[batch_idx]
            b_layers = t_layers[batch_idx]
            b_targets = t_targets[batch_idx]

            loss_dict = trainer.train_step({
                'expert_ids': b_experts,
                'layer_ids': b_layers,
                'target_experts_multihot': b_targets
            })

            epoch_loss += loss_dict['total_loss']
            epoch_acc += loss_dict['accuracy']
            steps += 1

            pbar.set_postfix({
                'loss': f"{epoch_loss/steps:.4f}",
                'acc': f"{epoch_acc/steps:.4f}"
            })

        logger.info(f"Epoch {epoch+1}/{args.epochs} - "
                   f"Loss: {epoch_loss/steps:.4f}, "
                   f"Accuracy: {epoch_acc/steps:.4f}")

    total_time = time.time() - start_time
    logger.info(f"Training complete in {total_time:.2f}s "
                f"({total_time/args.epochs:.2f}s/epoch)")

    # Save checkpoint
    Path(args.save_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(predictor.state_dict(), args.save_path)
    logger.info(f"Model saved to {args.save_path}")

    # Save training info
    info_path = args.save_path.replace('.pt', '_info.json')
    import json
    with open(info_path, 'w') as f:
        json.dump({
            'num_experts': args.num_experts,
            'top_k': args.top_k,
            'model_dim': args.model_dim,
            'num_layers': args.num_layers,
            'max_moe_layers': max_moe_layers,
            'num_samples': num_samples,
            'epochs': args.epochs,
            'final_loss': epoch_loss / steps,
            'final_accuracy': epoch_acc / steps,
            'training_time_seconds': total_time
        }, f, indent=2)
    logger.info(f"Training info saved to {info_path}")


if __name__ == "__main__":
    main()
