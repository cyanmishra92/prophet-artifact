# Evaluation

This directory contains scripts for evaluating Prophet predictors and analyzing routing patterns.

## Scripts

### `evaluate_predictor.py`

Evaluate predictor accuracy on test traces.

```bash
python evaluate_predictor.py \
    --predictor_path ../checkpoints/mixtral_wikitext.pt \
    --target_traces ../traces/mixtral/traces_gsm8k.pkl \
    --output_file ../results/mixtral_wiki_to_gsm8k.json \
    --num_experts 8 --top_k 2
```

### `analyze_experts.py`

Analyze expert routing patterns in traces.

```bash
python analyze_experts.py \
    --trace_file ../traces/mixtral/traces_wikitext.pkl \
    --output_dir ../analysis/mixtral_wikitext \
    --num_experts 8
```

## Metrics

### Prediction Accuracy (evaluate_predictor.py)

- **Accuracy**: Intersection over K - measures how many of the top-K predicted experts match the actual selections

### Routing Analysis (analyze_experts.py)

- **Entropy**: Shannon entropy in bits - higher values indicate more uniform expert usage
- **Gini**: Load imbalance - 0 = perfectly balanced, 1 = all load on one expert
- **Alpha**: Power-law exponent - higher values indicate stronger "hot expert" effects
- **Mutual Information**: Cross-layer dependencies - bits of information shared between layers

## Cross-Domain Evaluation

To test generalization across datasets:

```bash
# Train on WikiText
python ../train/train_predictor.py \
    --source ../traces/mixtral/traces_wikitext.pkl \
    --save_path ../checkpoints/mixtral_wikitext.pt \
    --num_experts 8 --top_k 2

# Evaluate on GSM8K (zero-shot transfer)
python evaluate_predictor.py \
    --predictor_path ../checkpoints/mixtral_wikitext.pt \
    --target_traces ../traces/mixtral/traces_gsm8k.pkl \
    --output_file ../results/wiki_to_gsm8k.json \
    --num_experts 8 --top_k 2
```

## Output Files

### evaluate_predictor.py
```json
{
  "predictor": "path/to/checkpoint.pt",
  "target": "path/to/traces.pkl",
  "accuracy": 0.85,
  "num_samples": 50000,
  "num_experts": 8,
  "top_k": 2
}
```

### analyze_experts.py
- `{prefix}_stats.csv` - Per-layer statistics
- `{prefix}_summary.json` - Overall summary
- `{prefix}_rank_freq.pdf` - Rank-frequency plot
- `{prefix}_expert_heatmap.pdf` - Expert load heatmap
- `{prefix}_mi_profile.pdf` - Mutual information profile
