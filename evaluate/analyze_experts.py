#!/usr/bin/env python3
"""
Analyze expert routing patterns in MoE traces.

Computes statistical metrics that characterize expert routing behavior:
- Entropy: Uncertainty in expert selection (bits)
- Gini coefficient: Load imbalance across experts
- Power-law alpha: Zipfian distribution exponent
- Mutual information: Dependencies between layers

Usage:
    python analyze_experts.py \
        --trace_file ./traces/mixtral/traces_wikitext.pkl \
        --output_dir ./analysis/mixtral_wikitext \
        --num_experts 8
"""
import os
import sys
import argparse
import pickle
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

# Plot settings
sns.set_theme(style="white")
plt.rcParams.update({
    'font.size': 12,
    'font.weight': 'bold',
    'axes.labelcolor': 'black',
    'xtick.color': 'black',
    'ytick.color': 'black'
})


def load_traces(trace_file):
    """Load traces from pickle file."""
    with open(trace_file, 'rb') as f:
        return pickle.load(f)


def calculate_expert_load(traces, num_experts):
    """
    Calculate token count for each expert in each layer.
    Returns: [Layers, Experts] matrix of counts.
    """
    first_trace = traces[0]["routing_decisions"]
    num_layers = len(first_trace)

    expert_counts = np.zeros((num_layers, num_experts), dtype=int)

    for trace in traces:
        routing_decisions = trace["routing_decisions"]

        for l, layer_decisions in enumerate(routing_decisions):
            if isinstance(layer_decisions, np.ndarray):
                flat_decisions = layer_decisions.flatten()
                counts = np.bincount(flat_decisions, minlength=num_experts)
                if len(counts) > num_experts:
                    counts = counts[:num_experts]
                expert_counts[l] += counts

    return expert_counts


def fit_power_law(frequencies):
    """
    Fit power law: f = C * rank^(-alpha)
    Returns: alpha, r_squared
    """
    sorted_freqs = np.sort(frequencies)[::-1]
    valid_freqs = sorted_freqs[sorted_freqs > 0]
    if len(valid_freqs) < 2:
        return 0.0, 0.0

    ranks = np.arange(1, len(valid_freqs) + 1)
    log_ranks = np.log(ranks)
    log_freqs = np.log(valid_freqs)

    slope, intercept, r_value, p_value, std_err = stats.linregress(log_ranks, log_freqs)

    return -slope, r_value ** 2


def calculate_gini(frequencies):
    """Calculate Gini coefficient of load imbalance."""
    sorted_freqs = np.sort(frequencies)
    n = len(frequencies)
    if n == 0 or np.sum(sorted_freqs) == 0:
        return 0.0

    index = np.arange(1, n + 1)
    return (2 * np.sum(index * sorted_freqs)) / (n * np.sum(sorted_freqs)) - (n + 1) / n


def calculate_entropy(frequencies):
    """Calculate Shannon entropy in bits."""
    total = np.sum(frequencies)
    if total == 0:
        return 0.0

    probs = frequencies / total
    probs = probs[probs > 0]

    return -np.sum(probs * np.log2(probs))


def calculate_mutual_information(traces, num_experts, lag=1):
    """
    Calculate MI between layer L and L+lag.
    Returns: [Layers-lag] array of MI scores in bits.
    """
    first_trace = traces[0]["routing_decisions"]
    num_layers = len(first_trace)

    joint_counts = [np.zeros((num_experts, num_experts), dtype=int)
                   for _ in range(num_layers - lag)]

    for trace in traces:
        routing_decisions = trace["routing_decisions"]
        for l in range(num_layers - lag):
            experts_A = routing_decisions[l]
            experts_B = routing_decisions[l + lag]

            if experts_A.ndim == 1:
                experts_A = experts_A[:, None]
            if experts_B.ndim == 1:
                experts_B = experts_B[:, None]

            min_len = min(len(experts_A), len(experts_B))
            experts_A = experts_A[:min_len]
            experts_B = experts_B[:min_len]

            K_A = experts_A.shape[1]
            K_B = experts_B.shape[1]

            A_flat = np.repeat(experts_A, K_B, axis=1).flatten()
            B_flat = np.tile(experts_B, (1, K_A)).flatten()

            flat_indices = A_flat * num_experts + B_flat
            counts = np.bincount(flat_indices, minlength=num_experts ** 2)
            joint_counts[l] += counts.reshape(num_experts, num_experts)

    mi_scores = []
    for l in range(num_layers - lag):
        joint = joint_counts[l]
        total = np.sum(joint)
        if total == 0:
            mi_scores.append(0.0)
            continue

        P_xy = joint / total
        P_x = np.sum(P_xy, axis=1)
        P_y = np.sum(P_xy, axis=0)

        mask = P_xy > 0
        P_x_P_y = np.outer(P_x, P_y)

        term = P_xy[mask] * np.log2(P_xy[mask] / P_x_P_y[mask])
        mi_scores.append(np.sum(term))

    return mi_scores


def plot_rank_frequency(expert_counts, output_dir, prefix):
    """Plot rank-frequency distribution (log-log)."""
    plt.figure(figsize=(10, 8))

    num_layers = expert_counts.shape[0]
    colors = sns.color_palette("Blues", n_colors=num_layers)

    for l in range(num_layers):
        freqs = expert_counts[l]
        sorted_freqs = np.sort(freqs)[::-1]
        sorted_freqs = sorted_freqs / np.sum(sorted_freqs)
        ranks = np.arange(1, len(sorted_freqs) + 1)

        plt.loglog(ranks, sorted_freqs, color=colors[l], alpha=0.7, linewidth=1.5)

    plt.xlabel("Expert Rank (Log)", fontweight='bold')
    plt.ylabel("Frequency (Log)", fontweight='bold')
    plt.grid(True, which="both", ls="-", alpha=0.2)
    plt.tight_layout()

    plt.savefig(os.path.join(output_dir, f"{prefix}_rank_freq.png"), dpi=300)
    plt.savefig(os.path.join(output_dir, f"{prefix}_rank_freq.pdf"))
    plt.close()


def plot_expert_heatmap(expert_counts, output_dir, prefix):
    """Plot heatmap of expert load."""
    plt.figure(figsize=(12, 8))

    log_counts = np.log1p(expert_counts)
    sns.heatmap(log_counts, cmap="Blues", cbar_kws={'label': 'Log Frequency'})

    plt.xlabel("Expert ID", fontweight='bold')
    plt.ylabel("Layer Depth", fontweight='bold')
    plt.tight_layout()

    plt.savefig(os.path.join(output_dir, f"{prefix}_expert_heatmap.png"), dpi=300)
    plt.savefig(os.path.join(output_dir, f"{prefix}_expert_heatmap.pdf"))
    plt.close()


def plot_mi_profile(mi_lag1, mi_lag2, mi_lag3, output_dir, prefix):
    """Plot mutual information across layers."""
    plt.figure(figsize=(10, 6))

    layers_1 = np.arange(len(mi_lag1))
    plt.plot(layers_1, mi_lag1, marker='o', color='steelblue',
            linewidth=2, label='Lag 1 (L -> L+1)')

    if mi_lag2:
        layers_2 = np.arange(len(mi_lag2))
        plt.plot(layers_2, mi_lag2, marker='s', color='darkorange',
                linewidth=2, linestyle='--', label='Lag 2 (L -> L+2)')

    if mi_lag3:
        layers_3 = np.arange(len(mi_lag3))
        plt.plot(layers_3, mi_lag3, marker='^', color='forestgreen',
                linewidth=2, linestyle=':', label='Lag 3 (L -> L+3)')

    plt.xlabel("Layer Index L", fontweight='bold')
    plt.ylabel("Mutual Information (bits)", fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig(os.path.join(output_dir, f"{prefix}_mi_profile.png"), dpi=300)
    plt.savefig(os.path.join(output_dir, f"{prefix}_mi_profile.pdf"))
    plt.close()


def analyze_trace_file(trace_file, output_dir, num_experts):
    """Run full analysis on a trace file."""
    os.makedirs(output_dir, exist_ok=True)
    prefix = Path(trace_file).stem.replace("traces_", "")

    print(f"Analyzing {prefix}...")

    try:
        traces = load_traces(trace_file)
    except Exception as e:
        print(f"Failed to load {trace_file}: {e}")
        return None

    if not traces:
        print(f"No traces found in {trace_file}")
        return None

    # Expert popularity
    expert_counts = calculate_expert_load(traces, num_experts)

    # Calculate stats per layer
    stats_data = []
    for l in range(expert_counts.shape[0]):
        freqs = expert_counts[l]
        alpha, r2 = fit_power_law(freqs)
        gini = calculate_gini(freqs)
        entropy = calculate_entropy(freqs)
        stats_data.append({
            "Layer": l,
            "Alpha": alpha,
            "R2": r2,
            "Gini": gini,
            "Entropy": entropy
        })

    stats_df = pd.DataFrame(stats_data)
    stats_df.to_csv(os.path.join(output_dir, f"{prefix}_stats.csv"), index=False)

    avg_entropy = stats_df["Entropy"].mean()
    max_entropy = np.log2(num_experts)
    avg_alpha = stats_df["Alpha"].mean()
    avg_gini = stats_df["Gini"].mean()

    print(f"  Average Entropy: {avg_entropy:.4f} bits (max: {max_entropy:.4f})")
    print(f"  Average Alpha: {avg_alpha:.4f}")
    print(f"  Average Gini: {avg_gini:.4f}")

    # Plots
    plot_rank_frequency(expert_counts, output_dir, prefix)
    plot_expert_heatmap(expert_counts, output_dir, prefix)

    # Mutual information
    print("  Calculating MI...")
    mi_lag1 = calculate_mutual_information(traces, num_experts, lag=1)
    mi_lag2 = calculate_mutual_information(traces, num_experts, lag=2)
    mi_lag3 = calculate_mutual_information(traces, num_experts, lag=3)

    plot_mi_profile(mi_lag1, mi_lag2, mi_lag3, output_dir, prefix)

    # Summary
    summary = {
        "file": str(trace_file),
        "num_traces": len(traces),
        "num_layers": expert_counts.shape[0],
        "avg_entropy": avg_entropy,
        "max_entropy": max_entropy,
        "avg_alpha": avg_alpha,
        "avg_gini": avg_gini,
        "avg_mi_lag1": np.mean(mi_lag1),
        "avg_mi_lag2": np.mean(mi_lag2),
        "avg_mi_lag3": np.mean(mi_lag3)
    }

    import json
    with open(os.path.join(output_dir, f"{prefix}_summary.json"), 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"  Analysis complete. Results saved to {output_dir}")

    return summary


def main():
    parser = argparse.ArgumentParser(description="Analyze expert routing patterns")
    parser.add_argument("--trace_file", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--num_experts", type=int, default=128)
    args = parser.parse_args()

    analyze_trace_file(args.trace_file, args.output_dir, args.num_experts)


if __name__ == "__main__":
    main()
