#!/usr/bin/env python3
"""Download an X-Cluster benchmark from the HuggingFace Hub into the data root.

The two benchmarks introduced in the paper are released on the Hub:
  - https://huggingface.co/datasets/Oatmealliu/coco4c   (Oatmealliu/coco4c)
  - https://huggingface.co/datasets/Oatmealliu/food4c    (Oatmealliu/food4c)

Usage:
  python scripts/download_data.py coco4c            # -> data/coco4c
  python scripts/download_data.py food4c --data-root /path/to/data
  python scripts/download_data.py all

Equivalent CLI (no extra code):
  huggingface-cli download Oatmealliu/coco4c --repo-type dataset --local-dir data/coco4c
"""
import argparse
import os

HF_DATASETS = {
    "coco4c": "Oatmealliu/coco4c",
    "food4c": "Oatmealliu/food4c",
}


def download(name: str, data_root: str):
    from huggingface_hub import snapshot_download
    repo_id = HF_DATASETS[name]
    local_dir = os.path.join(data_root, name)
    print(f"Downloading {repo_id} -> {local_dir}")
    snapshot_download(repo_id=repo_id, repo_type="dataset", local_dir=local_dir)
    print(f"Done: {local_dir}")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dataset", choices=list(HF_DATASETS) + ["all"],
                   help="dataset to download")
    p.add_argument("--data-root", default=os.environ.get("XCLUSTER_DATA_ROOT", "data"),
                   help="destination root (default: $XCLUSTER_DATA_ROOT or ./data)")
    args = p.parse_args()
    names = list(HF_DATASETS) if args.dataset == "all" else [args.dataset]
    for n in names:
        download(n, args.data_root)


if __name__ == "__main__":
    main()
