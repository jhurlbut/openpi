#!/usr/bin/env python3
"""
Script to check the format of your HuggingFace dataset
"""

from datasets import load_dataset
import numpy as np

def check_dataset_format():
    # Load the dataset
    dataset_name = "Jamesbass/smolvla_square_peg_full"
    print(f"Loading dataset: {dataset_name}")

    try:
        dataset = load_dataset(dataset_name, split="train", streaming=True)

        # Get a sample to check the structure
        sample = next(iter(dataset))

        print("\n=== Dataset Structure ===")
        print(f"Keys in dataset: {list(sample.keys())}")

        for key, value in sample.items():
            if isinstance(value, dict):
                print(f"\n{key} (dict):")
                for sub_key, sub_value in value.items():
                    if hasattr(sub_value, 'shape'):
                        print(f"  {sub_key}: shape={sub_value.shape}, dtype={sub_value.dtype}")
                    elif isinstance(sub_value, (list, np.ndarray)):
                        print(f"  {sub_key}: len={len(sub_value)}, type={type(sub_value)}")
                    else:
                        print(f"  {sub_key}: type={type(sub_value)}, value={sub_value[:100] if isinstance(sub_value, str) else sub_value}")
            elif hasattr(value, 'shape'):
                print(f"\n{key}: shape={value.shape}, dtype={value.dtype}")
            elif isinstance(value, (list, np.ndarray)):
                print(f"\n{key}: len={len(value)}, type={type(value)}")
                if len(value) > 0:
                    first_item = value[0]
                    if hasattr(first_item, 'shape'):
                        print(f"  First item: shape={first_item.shape}, dtype={first_item.dtype}")
            else:
                print(f"\n{key}: type={type(value)}, value={value[:100] if isinstance(value, str) else value}")

        # Check if it's an episode-based or step-based dataset
        if 'steps' in sample:
            print("\n=== Episode-based dataset detected ===")
            steps = sample['steps']
            if len(steps) > 0:
                first_step = steps[0]
                print(f"Number of steps in first episode: {len(steps)}")
                print(f"Keys in first step: {list(first_step.keys())}")
                for key, value in first_step.items():
                    if hasattr(value, 'shape'):
                        print(f"  {key}: shape={value.shape}, dtype={value.dtype}")
                    else:
                        print(f"  {key}: type={type(value)}")

    except Exception as e:
        print(f"Error loading dataset: {e}")
        print("\nTrying with different parameters...")

        # Try without streaming
        try:
            dataset = load_dataset(dataset_name, split="train")
            print(f"Dataset loaded successfully without streaming")
            print(f"Dataset size: {len(dataset)} samples")

            sample = dataset[0]
            print("\nFirst sample keys:", list(sample.keys()))

        except Exception as e2:
            print(f"Error: {e2}")

if __name__ == "__main__":
    check_dataset_format()