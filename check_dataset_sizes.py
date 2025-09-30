#!/usr/bin/env python3
"""
Script to check the size of each dataset
"""

from huggingface_hub import list_datasets, HfApi, dataset_info
from datasets import load_dataset_builder
import json

def check_dataset_sizes():
    api = HfApi()

    print("Checking dataset sizes...")
    print("="*60)

    datasets_to_check = [
        "Jamesbass/eval_square_peg_inference",
        "Jamesbass/square_peg",
        "Jamesbass/koch_test_new",
        "Jamesbass/koch_peg6",
        "Jamesbass/koch_peg2",
        "Jamesbass/koch_peg",
        "Jamesbass/eval_act_koch_test_16k",
        "Jamesbass/eval_act_koch_test",
        "Jamesbass/koch_cap_screw",
        "Jamesbass/koch_test_socket",
        "Jamesbass/koch_test",
    ]

    dataset_sizes = []

    for dataset_name in datasets_to_check:
        print(f"\nChecking {dataset_name}...")

        try:
            # Get dataset info from HuggingFace Hub
            info = api.dataset_info(dataset_name, use_auth_token=True)

            size_info = {
                "name": dataset_name,
                "download_size": info.download_size if hasattr(info, 'download_size') else None,
                "dataset_size": info.dataset_size if hasattr(info, 'dataset_size') else None,
                "size_category": None,
                "num_samples": None,
            }

            # Extract size category from tags
            if hasattr(info, 'tags') and info.tags:
                for tag in info.tags:
                    if tag.startswith('size_categories:'):
                        size_info["size_category"] = tag.replace('size_categories:', '')
                        break

            # Try to get more detailed info
            if hasattr(info, 'card_data') and info.card_data:
                card_data = info.card_data
                if isinstance(card_data, dict):
                    # Look for dataset size in card data
                    if 'dataset_info' in card_data:
                        ds_info = card_data['dataset_info']
                        if isinstance(ds_info, dict):
                            if 'dataset_size' in ds_info:
                                size_info["dataset_size"] = ds_info['dataset_size']
                            if 'download_size' in ds_info:
                                size_info["download_size"] = ds_info['download_size']
                            if 'splits' in ds_info:
                                splits = ds_info['splits']
                                if isinstance(splits, dict):
                                    total_samples = sum(s.get('num_examples', 0) for s in splits.values() if isinstance(s, dict))
                                    if total_samples > 0:
                                        size_info["num_samples"] = total_samples

            # Try alternative method to get number of samples
            try:
                # Use dataset builder to get info without downloading
                builder = load_dataset_builder(dataset_name, use_auth_token=True)
                if hasattr(builder.info, 'splits'):
                    splits_info = builder.info.splits
                    if splits_info:
                        total_samples = sum(split.num_examples for split in splits_info.values())
                        size_info["num_samples"] = total_samples
            except:
                pass

            dataset_sizes.append(size_info)

            # Print summary for this dataset
            print(f"  Size category: {size_info['size_category']}")
            if size_info['num_samples']:
                print(f"  Number of samples: {size_info['num_samples']:,}")
            if size_info['download_size']:
                size_mb = size_info['download_size'] / (1024 * 1024)
                size_gb = size_info['download_size'] / (1024 * 1024 * 1024)
                if size_gb >= 1:
                    print(f"  Download size: {size_gb:.2f} GB")
                else:
                    print(f"  Download size: {size_mb:.2f} MB")

        except Exception as e:
            print(f"  Error: {str(e)[:100]}")
            dataset_sizes.append({"name": dataset_name, "error": str(e)[:100]})

    # Sort by size category or number of samples
    print("\n" + "="*60)
    print("DATASETS RANKED BY SIZE:")
    print("="*60)

    # Define size category order
    size_order = {
        "n<1K": 1,
        "1K<n<10K": 2,
        "10K<n<100K": 3,
        "100K<n<1M": 4,
        "1M<n<10M": 5,
    }

    # Sort datasets
    sorted_datasets = sorted(
        [d for d in dataset_sizes if not d.get('error')],
        key=lambda x: (
            -size_order.get(x.get('size_category', ''), 0),
            -(x.get('num_samples', 0) or 0),
            -(x.get('download_size', 0) or 0)
        )
    )

    for i, ds in enumerate(sorted_datasets, 1):
        print(f"\n{i}. {ds['name']}")
        print(f"   Size category: {ds['size_category']}")
        if ds['num_samples']:
            print(f"   Samples: {ds['num_samples']:,}")
        if ds['download_size']:
            size_gb = ds['download_size'] / (1024 * 1024 * 1024)
            if size_gb >= 1:
                print(f"   Download size: {size_gb:.2f} GB")
            else:
                size_mb = ds['download_size'] / (1024 * 1024)
                print(f"   Download size: {size_mb:.2f} MB")

    # Highlight the largest datasets
    print("\n" + "="*60)
    print("LARGEST DATASETS:")
    print("="*60)

    largest_category = [d for d in sorted_datasets if d.get('size_category') == '10K<n<100K']

    if largest_category:
        print("\nDatasets with 10K-100K samples:")
        for ds in largest_category:
            print(f"  • {ds['name'].split('/')[-1]}")
            if ds.get('num_samples'):
                print(f"    ({ds['num_samples']:,} samples)")

    medium_category = [d for d in sorted_datasets if d.get('size_category') == '1K<n<10K']
    if medium_category:
        print("\nDatasets with 1K-10K samples:")
        for ds in medium_category:
            print(f"  • {ds['name'].split('/')[-1]}")
            if ds.get('num_samples'):
                print(f"    ({ds['num_samples']:,} samples)")

    return sorted_datasets

if __name__ == "__main__":
    sizes = check_dataset_sizes()