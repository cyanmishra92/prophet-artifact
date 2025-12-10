#!/bin/bash
# Example: Train Prophet predictor on collected traces
#
# This script trains a Prophet predictor on WikiText traces.
# Adjust parameters as needed for your model.
#
# Usage:
#   ./run_training.sh

set -e

# Model configuration (adjust for your target model)
NUM_EXPERTS=8
TOP_K=2

# Paths
SOURCE_TRACES="./traces/mixtral/traces_wikitext.pkl"
CHECKPOINT_PATH="./checkpoints/mixtral_wikitext.pt"

# Training parameters
EPOCHS=10
BATCH_SIZE=4096
LEARNING_RATE=0.001

echo "================================================"
echo "Prophet Predictor Training"
echo "Source: $SOURCE_TRACES"
echo "Output: $CHECKPOINT_PATH"
echo "Config: ${NUM_EXPERTS} experts, top-${TOP_K}"
echo "================================================"

python ../train/train_predictor.py \
    --source "$SOURCE_TRACES" \
    --save_path "$CHECKPOINT_PATH" \
    --num_experts $NUM_EXPERTS \
    --top_k $TOP_K \
    --epochs $EPOCHS \
    --batch_size $BATCH_SIZE \
    --lr $LEARNING_RATE

echo "================================================"
echo "Training complete!"
echo "Checkpoint saved to: $CHECKPOINT_PATH"
echo "================================================"
