#!/usr/bin/env python3
"""
Script to analyze all datasets from the logged-in HuggingFace user
"""

from huggingface_hub import list_datasets, HfApi
from datasets import load_dataset
from datetime import datetime
import json

def analyze_user_datasets():
    api = HfApi()

    print("Fetching datasets for logged-in user...")
    print("="*60)

    try:
        # Get current user
        user_info = api.whoami()
        username = user_info["name"]
        print(f"User: {username}\n")

        # List all datasets by the user
        user_datasets = list(list_datasets(author=username, use_auth_token=True))

        print(f"Found {len(user_datasets)} datasets:\n")

        # Sort by last modified date (most recent first)
        user_datasets.sort(key=lambda x: x.lastModified if hasattr(x, 'lastModified') else '', reverse=True)

        dataset_info = []

        for i, ds in enumerate(user_datasets, 1):
            print(f"{i}. {ds.id}")

            info = {
                "name": ds.id,
                "private": ds.private if hasattr(ds, 'private') else "Unknown",
                "last_modified": str(ds.lastModified) if hasattr(ds, 'lastModified') else "Unknown",
                "downloads": ds.downloads if hasattr(ds, 'downloads') else 0,
                "likes": ds.likes if hasattr(ds, 'likes') else 0,
                "tags": ds.tags if hasattr(ds, 'tags') else [],
            }

            # Try to get more details about the dataset
            try:
                # Try to load dataset info
                dataset = load_dataset(ds.id, split="train", streaming=True, use_auth_token=True)
                sample = next(iter(dataset))

                info["accessible"] = True
                info["keys"] = list(sample.keys())
                info["sample_structure"] = {}

                for key, value in sample.items():
                    if hasattr(value, 'shape'):
                        info["sample_structure"][key] = f"array{value.shape}"
                    elif isinstance(value, dict):
                        info["sample_structure"][key] = f"dict[{list(value.keys())}]"
                    elif isinstance(value, list):
                        info["sample_structure"][key] = f"list[{len(value)}]"
                    else:
                        info["sample_structure"][key] = type(value).__name__

            except Exception as e:
                info["accessible"] = False
                info["error"] = str(e)[:100]

            dataset_info.append(info)

            # Print details
            print(f"   Private: {info['private']}")
            print(f"   Last Modified: {info['last_modified']}")
            if info.get('tags'):
                print(f"   Tags: {', '.join(info['tags'])}")
            if info.get('accessible'):
                print(f"   Keys: {info['keys']}")
            print()

        # Analyze most recent datasets
        print("\n" + "="*60)
        print("MOST RECENT DATASETS (Top 5):")
        print("="*60)

        for i, info in enumerate(dataset_info[:5], 1):
            print(f"\n{i}. {info['name']}")
            print(f"   Last Modified: {info['last_modified']}")
            print(f"   Private: {info['private']}")

            if info.get('accessible'):
                print(f"   Dataset Structure:")
                for key, structure in info.get('sample_structure', {}).items():
                    print(f"      - {key}: {structure}")
            else:
                print(f"   Could not access: {info.get('error', 'Unknown error')}")

        # Look for robotics/RL related datasets
        print("\n" + "="*60)
        print("ROBOTICS/RL RELATED DATASETS:")
        print("="*60)

        robotics_keywords = ['koch', 'peg', 'act', 'eval', 'robot', 'control', 'manipulation']
        robotics_datasets = []

        for info in dataset_info:
            name_lower = info['name'].lower()
            if any(keyword in name_lower for keyword in robotics_keywords):
                robotics_datasets.append(info)

        if robotics_datasets:
            for info in robotics_datasets:
                print(f"\n• {info['name']}")
                if info.get('accessible') and info.get('sample_structure'):
                    print(f"  Structure: {json.dumps(info['sample_structure'], indent=4)}")
        else:
            print("\nNo robotics-related datasets found based on naming patterns")

        return dataset_info

    except Exception as e:
        print(f"Error: {e}")
        return []

if __name__ == "__main__":
    datasets = analyze_user_datasets()

    print("\n" + "="*60)
    print("SUMMARY:")
    print("="*60)
    print(f"Total datasets: {len(datasets)}")
    print(f"Private datasets: {sum(1 for d in datasets if d.get('private'))}")
    print(f"Public datasets: {sum(1 for d in datasets if not d.get('private'))}")
    print(f"Accessible datasets: {sum(1 for d in datasets if d.get('accessible'))}")