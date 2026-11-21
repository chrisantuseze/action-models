"""
CALVIN Dataset Adapter:
Loads episodes from the CALVIN benchmark (PyBullet multi-task manipulation).
Supports both raw directory of NPZ steps with language annotations (auto_lang_ann.npy)
and standalone episode archives.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union, Any
import numpy as np

from .unified_dataset import Episode, UnifiedTrajectoryDataset


def parse_calvin_step(npz_path: Union[str, Path], camera: str = "static") -> Tuple[np.ndarray, np.ndarray]:
    """
    Parses a single CALVIN step npz file.

    Args:
        npz_path: Path to episode_XXXXXXX.npz
        camera: 'static' (rgb_static), 'gripper' (rgb_gripper), or 'both' (concatenated)

    Returns:
        obs: (H, W, C) uint8 RGB image
        rel_action: (7,) float32 continuous action [dx, dy, dz, dr, dp, dyaw, gripper]
    """
    with np.load(npz_path) as data:
        if camera == "static":
            obs = data["rgb_static"]
        elif camera == "gripper":
            obs = data["rgb_gripper"]
        elif camera == "both":
            obs = np.concatenate([data["rgb_static"], data["rgb_gripper"]], axis=-1)
        else:
            raise ValueError(f"Unknown camera option: {camera}. Expected 'static', 'gripper', or 'both'.")

        if "rel_actions" in data:
            action = data["rel_actions"].astype(np.float32)
        elif "actions" in data:
            action = data["actions"].astype(np.float32)
        else:
            raise KeyError(f"Neither 'rel_actions' nor 'actions' found in {npz_path}")

    return obs, action


def load_calvin_episode_from_range(
    data_dir: Union[str, Path],
    start_step: int,
    end_step: int,
    instruction: str,
    episode_id: str,
    camera: str = "static",
) -> Episode:
    """
    Loads an episode given a range of step indices [start_step, end_step] in a CALVIN split folder.
    """
    data_dir = Path(data_dir)
    observations = []
    actions = []

    for step in range(start_step, end_step + 1):
        step_file = data_dir / f"episode_{step:07d}.npz"
        if not step_file.exists():
            break
        obs, action = parse_calvin_step(step_file, camera=camera)
        observations.append(obs)
        actions.append(action)

    if not observations:
        raise FileNotFoundError(f"No step files found in range [{start_step}, {end_step}] in {data_dir}")

    obs_arr = np.stack(observations, axis=0)  # (T, H, W, C)
    act_arr = np.stack(actions, axis=0)       # (T, 7)

    return Episode(
        episode_id=episode_id,
        language_instruction=instruction,
        observations=obs_arr,
        actions=act_arr,
        metadata={"start_step": start_step, "end_step": end_step, "camera": camera},
    )


def load_calvin_split(
    split_dir: Union[str, Path],
    max_episodes: Optional[int] = None,
    camera: str = "static",
    action_chunk_size: int = 16,
    history_length: int = 2,
) -> UnifiedTrajectoryDataset:
    """
    Loads a full CALVIN dataset split (e.g. training or validation split containing auto_lang_ann.npy).

    Args:
        split_dir: Path to directory containing episode_XXXXXXX.npz and lang_annotations/
        max_episodes: Optional limit on number of episodes to load
        camera: 'static', 'gripper', or 'both'
        action_chunk_size: Chunk size for VLA samples
        history_length: History observation frames

    Returns:
        UnifiedTrajectoryDataset instance
    """
    split_dir = Path(split_dir)
    lang_ann_file = split_dir / "lang_annotations" / "auto_lang_ann.npy"

    episodes: List[Episode] = []

    if lang_ann_file.exists():
        # CALVIN standard format with language annotations
        lang_data = np.load(lang_ann_file, allow_pickle=True).item()
        info = lang_data["info"]
        step_ranges = info["indx"]  # List of [start_step, end_step]
        instructions = lang_data["language"]["ann"]  # List of task strings

        num_to_load = len(step_ranges) if max_episodes is None else min(max_episodes, len(step_ranges))

        for i in range(num_to_load):
            start_s, end_s = step_ranges[i]
            instruction = str(instructions[i])
            ep = load_calvin_episode_from_range(
                data_dir=split_dir,
                start_step=start_s,
                end_step=end_s,
                instruction=instruction,
                episode_id=f"calvin_ep_{i:04d}",
                camera=camera,
            )
            episodes.append(ep)
    else:
        # Fallback: scan sequential step files
        step_files = sorted(split_dir.glob("episode_*.npz"))
        if not step_files:
            raise FileNotFoundError(f"No episode_*.npz files found in {split_dir}")

        # Group steps into a default episode
        observations = []
        actions = []
        for sf in step_files[: (max_episodes or 50) * 20]:
            obs, act = parse_calvin_step(sf, camera=camera)
            observations.append(obs)
            actions.append(act)

        episodes.append(
            Episode(
                episode_id="calvin_unannotated_0",
                language_instruction="manipulate the scene objects",
                observations=np.stack(observations, axis=0),
                actions=np.stack(actions, axis=0),
            )
        )

    return UnifiedTrajectoryDataset(
        episodes=episodes,
        action_chunk_size=action_chunk_size,
        history_length=history_length,
        action_dim=7,
    )


def create_calvin_mock_dir(
    target_dir: Union[str, Path],
    num_episodes: int = 2,
    steps_per_episode: int = 15,
    img_shape: Tuple[int, int] = (64, 64),
) -> Path:
    """
    Creates a mock CALVIN dataset directory for local testing without external downloads.
    """
    target_dir = Path(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    lang_dir = target_dir / "lang_annotations"
    lang_dir.mkdir(parents=True, exist_ok=True)

    step_ranges = []
    instructions = [
        "push the red block into the drawer",
        "turn on the green light switch",
        "open the sliding cabinet door",
        "lift the blue block",
    ]
    ann_list = []

    global_step = 0
    for ep_idx in range(num_episodes):
        start_step = global_step
        inst = instructions[ep_idx % len(instructions)]
        for s in range(steps_per_episode):
            step_file = target_dir / f"episode_{global_step:07d}.npz"
            rgb_static = np.full((*img_shape, 3), fill_value=(ep_idx * 40 + s * 5) % 255, dtype=np.uint8)
            rgb_gripper = np.full((*img_shape, 3), fill_value=(ep_idx * 20 + s * 2) % 255, dtype=np.uint8)
            rel_actions = np.array([0.01 * s, 0.02, -0.01, 0.0, 0.0, 0.0, 1.0 if s > 5 else -1.0], dtype=np.float32)

            np.savez_compressed(
                step_file,
                rgb_static=rgb_static,
                rgb_gripper=rgb_gripper,
                rel_actions=rel_actions,
            )
            global_step += 1
        end_step = global_step - 1
        step_ranges.append([start_step, end_step])
        ann_list.append(inst)

    # Save mock auto_lang_ann.npy
    lang_data = {
        "info": {"indx": step_ranges},
        "language": {"ann": ann_list},
    }
    np.save(lang_dir / "auto_lang_ann.npy", lang_data)

    return target_dir
