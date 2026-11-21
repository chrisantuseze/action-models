#!/usr/bin/env python3
"""
CLI Utility: Manage & Download Pretrained Checkpoints for GR-1 and pi0.5.

Usage:
    # Print instructions & direct download links
    python scripts/download_checkpoints.py --info

    # Create lightweight placeholder checkpoints for testing loader integration
    python scripts/download_checkpoints.py --create-placeholders
"""

import argparse
import sys
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


CHECKPOINT_SOURCES = {
    "gr1_calvin_abcd": {
        "model": "GR-1 (ByteDance)",
        "file": "snapshot_ABCD.pt",
        "description": "Pre-trained on Ego4D + CALVIN ABCD split",
        "huggingface_repo": "StarCycle/calvin_lmdb",
        "url": "https://huggingface.co/datasets/StarCycle/calvin_lmdb/resolve/main/snapshot_ABCD.pt",
    },
    "gr1_calvin_abc": {
        "model": "GR-1 (ByteDance)",
        "file": "snapshot_ABC.pt",
        "description": "Pre-trained on Ego4D + CALVIN ABC split (zero-shot D)",
        "huggingface_repo": "StarCycle/calvin_lmdb",
        "url": "https://huggingface.co/datasets/StarCycle/calvin_lmdb/resolve/main/snapshot_ABC.pt",
    },
    "openpi_base": {
        "model": "pi0.5 / pi0 (Physical Intelligence)",
        "file": "pi05_base.pt",
        "description": "Physical Intelligence open-world foundation weights",
        "huggingface_repo": "Physical-Intelligence/openpi",
        "url": "https://huggingface.co/Physical-Intelligence/openpi",
    },
}


def print_info():
    print("=" * 65)
    print("Pretrained Checkpoint Sources for Action Models Playground")
    print("=" * 65)
    for key, info in CHECKPOINT_SOURCES.items():
        print(f"\n[{key.upper()}]")
        print(f"  Model:       {info['model']}")
        print(f"  Target File: checkpoints/{info['file']}")
        print(f"  Description: {info['description']}")
        print(f"  Repository:  {info['huggingface_repo']}")
        print(f"  Direct Link: {info['url']}")
    print("\n" + "=" * 65)
    print("To download with huggingface-cli:")
    print("  huggingface-cli download StarCycle/calvin_lmdb snapshot_ABCD.pt --local-dir checkpoints/")
    print("=" * 65)


def create_placeholders(checkpoints_dir: Path):
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    print(f"Creating mock checkpoint files in {checkpoints_dir} for testing...")
    for key, info in CHECKPOINT_SOURCES.items():
        target = checkpoints_dir / info["file"]
        target.write_text(f"# Placeholder checkpoint for {info['model']}\nmodel_name={info['model']}\n")
        print(f"  -> Created {target.name}")
    print("[SUCCESS] Mock checkpoints created.")


def main():
    parser = argparse.ArgumentParser(description="Download or inspect model checkpoints.")
    parser.add_argument("--info", action="store_true", help="Print download links and repository information.")
    parser.add_argument(
        "--create-placeholders",
        action="store_true",
        help="Create placeholder checkpoints for testing loader paths without large downloads.",
    )
    parser.add_argument(
        "--checkpoints-dir",
        type=str,
        default="checkpoints",
        help="Target directory for checkpoints (default: checkpoints).",
    )

    args = parser.parse_args()

    if args.create_placeholders:
        create_placeholders(Path(args.checkpoints_dir))
    else:
        print_info()


if __name__ == "__main__":
    main()
