#!/usr/bin/env python3
"""
Script to check various possible dataset names and formats
"""

from datasets import load_dataset
from huggingface_hub import list_datasets
import numpy as np

def check_dataset_variations():
    # List of possible dataset names to try
    possible_names = [
        "Jamesbass/smolvla_square_peg_full",
        "Jamesbass/smolvla-square-peg-full",
        "Jamesbass/square_peg_full",
        "Jamesbass/square-peg-full",
        "smolvla_square_peg_full",
        "smolvla-square-peg-full",
    ]

    print("Searching for user's datasets...")
    try:
        # List all datasets by the user
        user_datasets = list(list_datasets(author="Jamesbass", use_auth_token=True))
        print(f"\nFound {len(user_datasets)} datasets by Jamesbass:")
        for ds in user_datasets:
            print(f"  - {ds.id}")
    except Exception as e:
        print(f"Error listing datasets: {e}")

    print("\n" + "="*50)
    print("Trying various dataset name variations:")
    print("="*50)

    for name in possible_names:
        print(f"\nTrying: {name}")
        try:
            # Try loading with authentication
            dataset = load_dataset(name, split="train", streaming=True, use_auth_token=True)
            sample = next(iter(dataset))

            print(f"✓ SUCCESS! Dataset found: {name}")
            print(f"  Keys: {list(sample.keys())}")

            # Print structure details
            for key, value in sample.items():
                if hasattr(value, 'shape'):
                    print(f"  {key}: shape={value.shape}")
                elif isinstance(value, dict):
                    print(f"  {key}: dict with keys {list(value.keys())}")
                elif isinstance(value, list):
                    print(f"  {key}: list with {len(value)} items")
                else:
                    print(f"  {key}: {type(value).__name__}")

            return name, sample

        except Exception as e:
            error_msg = str(e)
            if "doesn't exist" in error_msg:
                print(f"  ✗ Dataset not found")
            elif "private" in error_msg.lower() or "401" in error_msg:
                print(f"  ✗ Access denied (private dataset?)")
            else:
                print(f"  ✗ Error: {error_msg[:100]}")

    return None, None

if __name__ == "__main__":
    found_name, sample = check_dataset_variations()

    if found_name:
        print(f"\n{'='*50}")
        print(f"Successfully found dataset: {found_name}")
        print("You can use this name in your fine-tuning configuration.")
    else:
        print("\n" + "="*50)
        print("Dataset not found with any of the tried variations.")
        print("\nPossible issues:")
        print("1. The dataset might be private - check sharing settings on HuggingFace")
        print("2. The dataset name might be different")
        print("3. You might need to create/upload the dataset first")
        print("\nYou can check your datasets at: https://huggingface.co/Jamesbass?datasets")