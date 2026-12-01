#!/usr/bin/env python3
"""Convert a raw CALVIN split into a LeRobot dataset for openpi fine-tuning.

Each language-annotated segment becomes one LeRobot episode whose task string is the instruction.

Run inside openpi's environment (it needs openpi's pinned `lerobot`):

    uv run --project external/openpi python scripts/pi05/convert_calvin_to_lerobot.py \
        --split-dir data/calvin/task_ABC_D/training --repo-id calvin/task_ABC_D

Output goes to $HF_LEROBOT_HOME/<repo-id> (default ~/.cache/huggingface/lerobot/<repo-id>).
"""

import dataclasses
import shutil
import sys
from pathlib import Path

import tyro
from lerobot.common.datasets.lerobot_dataset import HF_LEROBOT_HOME, LeRobotDataset
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.calvin.dataset import CalvinSplit  # noqa: E402

CALVIN_FPS = 30


@dataclasses.dataclass
class Args:
    split_dir: Path
    repo_id: str = "calvin/task_ABC_D"
    max_segments: int | None = None
    overwrite: bool = False


def main(args: Args) -> None:
    split = CalvinSplit(args.split_dir)
    segments = split.segments[: args.max_segments] if args.max_segments else split.segments
    out = HF_LEROBOT_HOME / args.repo_id
    if out.exists():
        if not args.overwrite:
            raise FileExistsError(f"{out} exists; pass --overwrite to replace it")
        shutil.rmtree(out)

    first = split.load_step(segments[0].start)
    dataset = LeRobotDataset.create(
        repo_id=args.repo_id,
        robot_type="franka",
        fps=CALVIN_FPS,
        features={
            "image": {"dtype": "image", "shape": first["rgb_static"].shape, "names": ["height", "width", "channel"]},
            "wrist_image": {
                "dtype": "image",
                "shape": first["rgb_gripper"].shape,
                "names": ["height", "width", "channel"],
            },
            "state": {"dtype": "float32", "shape": first["robot_obs"].shape, "names": ["state"]},
            "actions": {"dtype": "float32", "shape": first["rel_actions"].shape, "names": ["actions"]},
        },
        image_writer_threads=10,
        image_writer_processes=5,
    )
    for seg in tqdm(segments, desc="segments"):
        for step in split.iter_segment(seg):
            dataset.add_frame(
                {
                    "image": step["rgb_static"],
                    "wrist_image": step["rgb_gripper"],
                    "state": step["robot_obs"].astype("float32"),
                    "actions": step["rel_actions"].astype("float32"),
                    "task": seg.instruction,
                }
            )
        dataset.save_episode()
    print(f"Wrote {len(segments)} episodes to {out}")


if __name__ == "__main__":
    main(tyro.cli(Args))
