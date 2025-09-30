#!/bin/bash
# Script to fine-tune Pi-0.5 on the square_peg dataset

set -e  # Exit on error

echo "=================================="
echo "Pi-0.5 Fine-tuning on Square Peg Dataset"
echo "=================================="

# Activate virtual environment
source .venv/bin/activate

# Step 1: Compute normalization statistics for the dataset
echo ""
echo "Step 1: Computing normalization statistics..."
echo "--------------------------------"
python scripts/compute_norm_stats.py --config-name pi05_square_peg

# Step 2: Launch training
echo ""
echo "Step 2: Starting fine-tuning..."
echo "--------------------------------"
echo "Configuration: pi05_square_peg"
echo "Dataset: Jamesbass/square_peg"
echo "Base model: Pi-0.5"
echo "Training steps: 20,000"
echo "Batch size: 32"
echo ""

# Set memory fraction for better GPU utilization
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.9

# Launch training with a meaningful experiment name
python scripts/train.py pi05_square_peg \
    --exp-name=square_peg_finetune_$(date +%Y%m%d_%H%M%S) \
    --overwrite

echo ""
echo "=================================="
echo "Training launched successfully!"
echo "Check the progress in the terminal and Weights & Biases dashboard."
echo "Checkpoints will be saved to: checkpoints/pi05_square_peg/"
echo "=================================="