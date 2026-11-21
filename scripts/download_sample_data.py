#!/usr/bin/env python3
"""
CLI Utility: Download / Generate Sample Data for CALVIN and LeRobot.

Usage:
    python scripts/download_sample_data.py --benchmark calvin --output_dir data/calvin_sample
    python scripts/download_sample_data.py --benchmark lerobot --output_dir data/lerobot_sample
"""

import argparse
import sys
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.calvin_adapter import create_calvin_mock_dir, load_calvin_split
from src.data.lerobot_adapter import create_lerobot_mock_dir, load_lerobot_from_local_dir


def main():
    parser = argparse.ArgumentParser(description="Fetch or generate sample datasets for VLA / WAM training.")
    parser.add_argument(
        "--benchmark",
        choices=["calvin", "lerobot", "all"],
        default="calvin",
        help="Target benchmark dataset format to prepare (default: calvin).",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="data/sample",
        help="Directory where sample dataset should be saved (default: data/sample).",
    )
    parser.add_argument(
        "--num_episodes",
        type=int,
        default=5,
        help="Number of episodes to prepare in sample set (default: 5).",
    )
    parser.add_argument(
        "--steps_per_episode",
        type=int,
        default=20,
        help="Number of steps per episode (default: 20).",
    )

    args = parser.parse_args()
    base_out = Path(args.output_dir)

    print("=" * 60)
    print("Action Models Playground: Dataset Downloader & Sample Builder")
    print("=" * 60)

    if args.benchmark in ["calvin", "all"]:
        calvin_dir = base_out / "calvin" if args.benchmark == "all" else base_out
        print(f"\n[CALVIN] Preparing sample CALVIN dataset at: {calvin_dir}")
        create_calvin_mock_dir(
            target_dir=calvin_dir,
            num_episodes=args.num_episodes,
            steps_per_episode=args.steps_per_episode,
            img_shape=(64, 64),
        )
        print("  -> Created episode NPZ step files and auto_lang_ann.npy.")
        
        # Test loading
        dataset = load_calvin_split(calvin_dir)
        print(f"  -> Successfully loaded {len(dataset.episodes)} CALVIN episodes ({len(dataset)} total timesteps).")
        sample = dataset[0]
        print(f"  -> Task prompt: '{sample['vla']['instruction']}'")
        print(f"  -> VLA action chunk shape: {sample['vla']['action_chunk'].shape}")
        print(f"  -> WAM target next obs shape: {sample['wam']['target_next_obs'].shape}")

    if args.benchmark in ["lerobot", "all"]:
        lerobot_dir = base_out / "lerobot" if args.benchmark == "all" else base_out
        print(f"\n[LeRobot] Preparing sample LeRobot dataset at: {lerobot_dir}")
        create_lerobot_mock_dir(
            target_dir=lerobot_dir,
            num_episodes=args.num_episodes,
            steps_per_episode=args.steps_per_episode,
            img_shape=(64, 64),
            action_dim=7,
        )
        print("  -> Created LeRobot episode archive files.")

        # Test loading
        dataset = load_lerobot_from_local_dir(lerobot_dir)
        print(f"  -> Successfully loaded {len(dataset.episodes)} LeRobot episodes ({len(dataset)} total timesteps).")
        sample = dataset[0]
        print(f"  -> Task prompt: '{sample['vla']['instruction']}'")
        print(f"  -> VLA action chunk shape: {sample['vla']['action_chunk'].shape}")

    print("\n" + "=" * 60)
    print("[SUCCESS] Sample data preparation complete and validated!")
    print("=" * 60)


if __name__ == "__main__":
    main()
