#!/usr/bin/env python3
"""
Utility functions for Prophet artifact.
"""

import pickle
import numpy as np
import torch
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import logging

logger = logging.getLogger(__name__)


def load_traces(trace_file: str) -> List[Dict]:
    """
    Load routing traces from a pickle file.

    Args:
        trace_file: Path to the pickle file

    Returns:
        List of trace dictionaries
    """
    with open(trace_file, 'rb') as f:
        traces = pickle.load(f)
    return traces


def save_traces(traces: List[Dict], output_file: str):
    """
    Save routing traces to a pickle file.

    Args:
        traces: List of trace dictionaries
        output_file: Output path
    """
    Path(output_file).parent.mkdir(parents=True, exist_ok=True)
    with open(output_file, 'wb') as f:
        pickle.dump(traces, f)


def prepare_training_data(traces: List[Dict],
                         num_experts: int,
                         context_window: int = 3) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Prepare training data from routing traces.

    Extracts (context, layer_ids, target) tuples for training the predictor.
    Uses a sliding window of `context_window` layers to predict the next layer.

    Args:
        traces: List of trace dictionaries
        num_experts: Number of experts in the model
        context_window: Number of previous layers to use as context (default: 3)

    Returns:
        Tuple of (expert_sequences, layer_sequences, targets_multihot) as numpy arrays
    """
    expert_sequences = []
    layer_sequences = []
    targets_multihot = []

    for trace in traces:
        routing_layers = trace["routing_decisions"]
        if not routing_layers:
            continue

        num_layers = len(routing_layers)
        num_tokens = len(routing_layers[0])
        routing_matrix = np.array(routing_layers)

        # Handle Top-1 case where shape is [Layers, Seq]
        if routing_matrix.ndim == 2:
            routing_matrix = np.expand_dims(routing_matrix, axis=-1)

        for t in range(num_tokens):
            token_path = routing_matrix[:, t, :]
            if num_layers < context_window + 1:
                continue

            for j in range(context_window, num_layers):
                context_experts = token_path[j - context_window:j, :]
                expert_seq = context_experts.tolist()
                layer_seq = list(range(j - context_window, j))

                target_indices = token_path[j, :]
                target_vec = np.zeros(num_experts, dtype=np.float32)
                for idx in target_indices:
                    if 0 <= idx < num_experts:
                        target_vec[idx] = 1.0

                expert_sequences.append(expert_seq)
                layer_sequences.append(layer_seq)
                targets_multihot.append(target_vec)

    if not targets_multihot:
        raise ValueError("No training samples generated from traces")

    return (
        np.array(expert_sequences, dtype=np.int64),
        np.array(layer_sequences, dtype=np.int64),
        np.array(targets_multihot, dtype=np.float32)
    )


def prepare_eval_data(traces: List[Dict],
                     num_experts: int,
                     context_window: int = 3) -> Tuple[np.ndarray, np.ndarray, List[List[int]]]:
    """
    Prepare evaluation data from routing traces.

    Similar to prepare_training_data but returns target indices instead of multi-hot.

    Args:
        traces: List of trace dictionaries
        num_experts: Number of experts in the model
        context_window: Number of previous layers to use as context

    Returns:
        Tuple of (expert_sequences, layer_sequences, target_indices_list)
    """
    expert_sequences = []
    layer_sequences = []
    target_indices_list = []

    for trace in traces:
        routing_layers = trace["routing_decisions"]
        if not routing_layers:
            continue

        num_layers = len(routing_layers)
        num_tokens = len(routing_layers[0])
        routing_matrix = np.array(routing_layers)

        if routing_matrix.ndim == 2:
            routing_matrix = np.expand_dims(routing_matrix, axis=-1)

        for t in range(num_tokens):
            token_path = routing_matrix[:, t, :]
            if num_layers < context_window + 2:
                continue

            for j in range(context_window, num_layers):
                context_experts = token_path[j - context_window:j, :]
                expert_seq = context_experts.tolist()
                layer_seq = list(range(j - context_window, j))

                targets = token_path[j, :].tolist()

                expert_sequences.append(expert_seq)
                layer_sequences.append(layer_seq)
                target_indices_list.append(targets)

    return (
        np.array(expert_sequences, dtype=np.int64),
        np.array(layer_sequences, dtype=np.int64),
        target_indices_list
    )


def calculate_accuracy(predictions: torch.Tensor,
                      targets_multihot: torch.Tensor,
                      top_k: int) -> float:
    """
    Calculate prediction accuracy (intersection over K).

    Args:
        predictions: Model output logits [Batch, NumExperts]
        targets_multihot: Multi-hot target vectors [Batch, NumExperts]
        top_k: Number of experts to select

    Returns:
        Accuracy as float
    """
    _, top_indices = torch.topk(predictions, top_k, dim=-1)

    pred_multihot = torch.zeros_like(targets_multihot)
    pred_multihot.scatter_(1, top_indices, 1.0)

    intersection = (pred_multihot * targets_multihot).sum(dim=1)
    accuracy = (intersection / top_k).mean().item()

    return accuracy


def get_trace_stats(traces: List[Dict]) -> Dict:
    """
    Get statistics about a trace collection.

    Args:
        traces: List of trace dictionaries

    Returns:
        Dictionary with statistics
    """
    if not traces:
        return {"count": 0}

    num_layers = len(traces[0]["routing_decisions"])
    num_tokens = [len(t["routing_decisions"][0]) for t in traces]

    return {
        "count": len(traces),
        "num_layers": num_layers,
        "tokens_per_trace": {
            "min": min(num_tokens),
            "max": max(num_tokens),
            "mean": sum(num_tokens) / len(num_tokens)
        },
        "datasets": list(set(t.get("dataset", "unknown") for t in traces))
    }


def inspect_trace(trace_file: str):
    """
    Print information about a trace file.

    Args:
        trace_file: Path to trace pickle file
    """
    traces = load_traces(trace_file)
    stats = get_trace_stats(traces)

    print(f"Trace file: {trace_file}")
    print(f"  Number of traces: {stats['count']}")
    print(f"  Number of MoE layers: {stats['num_layers']}")
    print(f"  Tokens per trace: min={stats['tokens_per_trace']['min']}, "
          f"max={stats['tokens_per_trace']['max']}, "
          f"mean={stats['tokens_per_trace']['mean']:.1f}")
    print(f"  Datasets: {stats['datasets']}")

    if traces:
        sample = traces[0]
        rd = sample["routing_decisions"]
        shape = np.array(rd[0]).shape if rd else "N/A"
        print(f"  Sample routing shape per layer: {shape}")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        inspect_trace(sys.argv[1])
    else:
        print("Usage: python utils.py <trace_file.pkl>")
