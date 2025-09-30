#!/usr/bin/env python3
"""
Check the structure of the square_peg dataset to understand its format
"""

from datasets import load_dataset
import numpy as np

def check_dataset():
    dataset_name = "Jamesbass/square_peg"
    print(f"Checking dataset structure: {dataset_name}")
    print("="*60)

    try:
        # Load dataset info without downloading all data
        dataset = load_dataset(dataset_name, split="train", streaming=True, use_auth_token=True)

        # Get first sample
        sample = next(iter(dataset))

        print("\nDataset Keys:")
        for key in sample.keys():
            print(f"  - {key}")

        print("\n" + "="*60)
        print("Detailed Structure:")
        print("="*60)

        # Check each key's structure
        for key, value in sample.items():
            print(f"\n{key}:")

            if isinstance(value, dict):
                print(f"  Type: dict")
                for sub_key, sub_value in value.items():
                    if hasattr(sub_value, 'shape'):
                        print(f"    {sub_key}: shape={sub_value.shape}, dtype={sub_value.dtype}")
                    elif isinstance(sub_value, list):
                        print(f"    {sub_key}: list with {len(sub_value)} items")
                        if len(sub_value) > 0:
                            first = sub_value[0]
                            if hasattr(first, 'shape'):
                                print(f"      First item: shape={first.shape}")
                    else:
                        val_str = str(sub_value)[:50] if isinstance(sub_value, str) else str(sub_value)
                        print(f"    {sub_key}: {type(sub_value).__name__} = {val_str}")

            elif hasattr(value, 'shape'):
                print(f"  Type: array, shape={value.shape}, dtype={value.dtype}")

            elif isinstance(value, list):
                print(f"  Type: list with {len(value)} items")
                if len(value) > 0:
                    first = value[0]
                    if hasattr(first, 'shape'):
                        print(f"    First item: shape={first.shape}")
                    else:
                        print(f"    First item type: {type(first).__name__}")

            else:
                val_str = str(value)[:100] if isinstance(value, str) else str(value)
                print(f"  Type: {type(value).__name__}")
                print(f"  Value: {val_str}")

        # Check if it's LeRobot format
        print("\n" + "="*60)
        print("Format Analysis:")
        print("="*60)

        lerobot_keys = {
            'observation.images.top', 'observation.state', 'action',
            'episode_index', 'frame_index', 'timestamp', 'next.done'
        }

        dataset_keys = set(sample.keys())

        if lerobot_keys.issubset(dataset_keys):
            print("✓ Dataset is in standard LeRobot format")
        else:
            common_keys = lerobot_keys & dataset_keys
            missing_keys = lerobot_keys - dataset_keys
            extra_keys = dataset_keys - lerobot_keys

            if common_keys:
                print(f"✓ Has LeRobot keys: {common_keys}")
            if missing_keys:
                print(f"⚠ Missing LeRobot keys: {missing_keys}")
            if extra_keys:
                print(f"ℹ Additional keys: {extra_keys}")

        return True

    except Exception as e:
        print(f"Error: {e}")
        return False

if __name__ == "__main__":
    success = check_dataset()

    if success:
        print("\n" + "="*60)
        print("Dataset is accessible and can be used for fine-tuning")
        print("="*60)