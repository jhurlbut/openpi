#!/usr/bin/env python3
"""
Script to check the square_peg dataset format
"""

from datasets import load_dataset
import numpy as np

def check_dataset_format():
    # Use the dataset that actually exists
    dataset_name = "Jamesbass/square_peg"
    print(f"Loading dataset: {dataset_name}")

    try:
        # Load with authentication for private dataset
        dataset = load_dataset(dataset_name, split="train", streaming=True, use_auth_token=True)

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
                    elif isinstance(first_item, dict):
                        print(f"  First item is dict with keys: {list(first_item.keys())}")
            else:
                print(f"\n{key}: type={type(value)}, value={value[:100] if isinstance(value, str) else value}")

        # Check if this is a LeRobot-formatted dataset
        print("\n=== Checking LeRobot Format ===")
        expected_keys = ['observation.images.top', 'observation.state', 'action', 'episode_index', 'frame_index', 'timestamp', 'next.done', 'index']
        lerobot_keys = ['image', 'wrist_image', 'state', 'actions', 'prompt', 'task']

        dataset_keys = set(sample.keys())

        if any(k in dataset_keys for k in expected_keys):
            print("✓ Appears to be in LeRobot format")
        elif any(k in dataset_keys for k in lerobot_keys):
            print("✓ Appears to be in a compatible format")
        else:
            print("⚠ May need conversion to LeRobot format")

        return dataset_name, sample

    except Exception as e:
        print(f"Error loading dataset: {e}")
        return None, None

if __name__ == "__main__":
    name, sample = check_dataset_format()

    if name:
        print(f"\n{'='*50}")
        print(f"Successfully loaded dataset: {name}")
        print("\nNext steps:")
        print("1. Check if data format matches OpenPI expectations")
        print("2. May need to create a conversion script if format differs")
        print("3. Configure training parameters for this dataset")