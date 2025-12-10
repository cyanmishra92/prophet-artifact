#!/usr/bin/env python3
"""
Download pre-trained Prophet checkpoints from HuggingFace Hub.

Usage:
    python download_checkpoints.py                    # Download all
    python download_checkpoints.py --models mixtral   # Download specific
"""

import argparse
import os
from pathlib import Path

# HuggingFace Hub repository (update when published)
HF_REPO = "prophet-moe/prophet-predictors"

# Available checkpoints
CHECKPOINTS = {
    "mixtral": {
        "file": "prophet_mixtral_8x7b.pt",
        "num_experts": 8,
        "top_k": 2,
        "description": "Mixtral-8x7B predictor"
    },
    "qwen": {
        "file": "prophet_qwen15_moe.pt",
        "num_experts": 60,
        "top_k": 4,
        "description": "Qwen1.5-MoE-A2.7B predictor"
    },
    "qwen3": {
        "file": "prophet_qwen3_30b.pt",
        "num_experts": 128,
        "top_k": 8,
        "description": "Qwen3-30B predictor"
    },
    "deepseek": {
        "file": "prophet_deepseek_16b.pt",
        "num_experts": 64,
        "top_k": 6,
        "description": "DeepSeek-MoE-16B predictor"
    },
    "gpt-oss-20b": {
        "file": "prophet_gpt_oss_20b.pt",
        "num_experts": 32,
        "top_k": 4,
        "description": "GPT-OSS-20B predictor"
    }
}


def download_from_hf(model_name: str, output_dir: Path):
    """Download a checkpoint from HuggingFace Hub."""
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        print("Please install huggingface_hub: pip install huggingface_hub")
        return False

    config = CHECKPOINTS[model_name]
    filename = config["file"]

    print(f"Downloading {config['description']}...")

    try:
        local_path = hf_hub_download(
            repo_id=HF_REPO,
            filename=filename,
            local_dir=output_dir,
            local_dir_use_symlinks=False
        )
        print(f"  Saved to: {local_path}")
        return True
    except Exception as e:
        print(f"  Failed: {e}")
        print(f"  Note: Checkpoints will be available after paper publication.")
        return False


def list_available():
    """List all available checkpoints."""
    print("\nAvailable Prophet Checkpoints:")
    print("-" * 60)
    for name, config in CHECKPOINTS.items():
        print(f"  {name:15} | {config['num_experts']:3} experts | "
              f"top-{config['top_k']} | {config['description']}")
    print("-" * 60)


def main():
    parser = argparse.ArgumentParser(
        description="Download Prophet checkpoints from HuggingFace Hub"
    )
    parser.add_argument(
        "--models",
        nargs="*",
        default=list(CHECKPOINTS.keys()),
        help="Models to download (default: all)"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=".",
        help="Output directory"
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List available checkpoints"
    )
    args = parser.parse_args()

    if args.list:
        list_available()
        return

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nDownloading checkpoints to: {output_dir.absolute()}")

    success = 0
    failed = 0

    for model in args.models:
        if model not in CHECKPOINTS:
            print(f"Unknown model: {model}")
            failed += 1
            continue

        if download_from_hf(model, output_dir):
            success += 1
        else:
            failed += 1

    print(f"\nComplete: {success} downloaded, {failed} failed")


if __name__ == "__main__":
    main()
