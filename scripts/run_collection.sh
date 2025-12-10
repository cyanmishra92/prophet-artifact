#!/bin/bash
# Example: Collect routing traces from Mixtral-8x7B
#
# This script collects routing traces from all supported datasets.
# Adjust the model and output directory as needed.
#
# Usage:
#   ./run_collection.sh

set -e

MODEL="mistralai/Mixtral-8x7B-v0.1"
OUTPUT_DIR="./traces/mixtral"
SAMPLES=200

echo "================================================"
echo "Prophet Trace Collection"
echo "Model: $MODEL"
echo "Output: $OUTPUT_DIR"
echo "Samples per dataset: $SAMPLES"
echo "================================================"

# Collect traces from all datasets
python ../collect/collect_traces.py \
    --model "$MODEL" \
    --output_dir "$OUTPUT_DIR" \
    --samples $SAMPLES \
    --datasets "wikitext,natural_questions,squad,gsm8k,humaneval,alpaca"

echo "================================================"
echo "Collection complete!"
echo "Traces saved to: $OUTPUT_DIR"
echo "================================================"
