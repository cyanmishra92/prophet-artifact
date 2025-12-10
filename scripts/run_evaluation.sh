#!/bin/bash
# Example: Evaluate Prophet predictor (cross-domain)
#
# This script evaluates a predictor trained on WikiText
# against other datasets to test generalization.
#
# Usage:
#   ./run_evaluation.sh

set -e

# Model configuration
NUM_EXPERTS=8
TOP_K=2

# Paths
CHECKPOINT="./checkpoints/mixtral_wikitext.pt"
TRACES_DIR="./traces/mixtral"
RESULTS_DIR="./results/mixtral"

mkdir -p "$RESULTS_DIR"

echo "================================================"
echo "Prophet Cross-Domain Evaluation"
echo "Checkpoint: $CHECKPOINT"
echo "Config: ${NUM_EXPERTS} experts, top-${TOP_K}"
echo "================================================"

# Evaluate on each dataset
for dataset in wikitext gsm8k humaneval squad alpaca natural_questions; do
    trace_file="${TRACES_DIR}/traces_${dataset}.pkl"

    if [ -f "$trace_file" ]; then
        echo ""
        echo "Evaluating on: $dataset"

        python ../evaluate/evaluate_predictor.py \
            --predictor_path "$CHECKPOINT" \
            --target_traces "$trace_file" \
            --output_file "${RESULTS_DIR}/wiki_to_${dataset}.json" \
            --num_experts $NUM_EXPERTS \
            --top_k $TOP_K
    else
        echo "Skipping $dataset (trace file not found)"
    fi
done

echo ""
echo "================================================"
echo "Evaluation complete!"
echo "Results saved to: $RESULTS_DIR"
echo "================================================"

# Print summary
echo ""
echo "Summary:"
for f in ${RESULTS_DIR}/*.json; do
    if [ -f "$f" ]; then
        acc=$(python -c "import json; print(f'{json.load(open(\"$f\"))[\"accuracy\"]*100:.2f}%')" 2>/dev/null || echo "N/A")
        echo "  $(basename $f .json): $acc"
    fi
done
