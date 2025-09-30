#!/usr/bin/env python3
"""
Launch Pi-0.5 fine-tuning on square_peg dataset
"""

import subprocess
import sys
import os
from datetime import datetime

def main():
    print("="*60)
    print("Starting Pi-0.5 Fine-tuning on Square Peg Dataset")
    print("="*60)

    # Set environment variables for better GPU utilization
    os.environ['XLA_PYTHON_CLIENT_MEM_FRACTION'] = '0.9'

    # Create experiment name with timestamp
    exp_name = f"square_peg_finetune_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    print(f"\nConfiguration Details:")
    print(f"  Config: pi05_square_peg")
    print(f"  Dataset: Jamesbass/square_peg")
    print(f"  Base Model: Pi-0.5")
    print(f"  Experiment Name: {exp_name}")
    print(f"  Training Steps: 20,000")
    print(f"  Batch Size: 32")
    print(f"  Learning Rate: 5e-5")
    print(f"  Action Dimensions: 6")
    print()

    # Launch training
    cmd = [
        sys.executable,
        "scripts/train.py",
        "pi05_square_peg",
        f"--exp-name={exp_name}",
        "--overwrite"
    ]

    print("Launching training with command:")
    print(" ".join(cmd))
    print("\n" + "="*60)

    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as e:
        print(f"Training failed with error: {e}")
        sys.exit(1)
    except KeyboardInterrupt:
        print("\nTraining interrupted by user")
        sys.exit(0)

    print("\n" + "="*60)
    print("Training completed!")
    print(f"Checkpoints saved to: checkpoints/pi05_square_peg/{exp_name}/")
    print("="*60)

if __name__ == "__main__":
    main()