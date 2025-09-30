#!/bin/bash

# Training script for Pi-0.5 LoRA fine-tuning on square_peg dataset
# Uses LoRA adapters to reduce memory usage from ~50GB to ~22.5GB

# Set memory fraction for safety (0.85 leaves headroom)
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.85

# Activate virtual environment
source .venv/bin/activate

# Run LoRA fine-tuning
echo "Starting Pi-0.5 LoRA fine-tuning on square_peg dataset..."
echo "This uses LoRA adapters to fit within RTX A6000 memory constraints"

python scripts/train.py pi05_square_peg_lora \
    --exp-name=square_peg_lora_finetune \
    --overwrite