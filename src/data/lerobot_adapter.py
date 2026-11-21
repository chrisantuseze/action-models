"""
LeRobot Dataset Adapter:
Loads episodes from Hugging Face LeRobot datasets (e.g. aloha_sim_transfer_cube_human).
Supports loading from local parquet/zarr caches or direct file structures,
mapping observation cameras and actions directly to the UnifiedTrajectoryDataset.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union, Any
import numpy as np

from .unified_dataset import Episode, UnifiedTrajectoryDataset


def load_lerobot_from_dict_episodes(
    raw_episodes: List[Dict[str, Any]],
    action_chunk_size: int = 16,
    history_length: int = 2,
    action_dim: int = 7,
) -> UnifiedTrajectoryDataset:
    """
    Converts a list of dictionary episode records (matching LeRobot format) into UnifiedTrajectoryDataset.

    Expected episode dict keys:
    - 'observations' or 'images': (T, H, W, C) uint8
    - 'actions': (T, action_dim) float32
    - 'task' or 'instruction': str
    - 'episode_id': str (optional)
    """
    episodes: List[Episode] = []
    for idx, ep_dict in enumerate(raw_episodes):
        obs = ep_dict.get("observations", ep_dict.get("images"))
        act = ep_dict["actions"]
        inst = ep_dict.get("task", ep_dict.get("instruction", "execute manipulation task"))
        ep_id = ep_dict.get("episode_id", f"lerobot_ep_{idx:04d}")

        if not isinstance(obs, np.ndarray):
            obs = np.array(obs, dtype=np.uint8)
        if not isinstance(act, np.ndarray):
            act = np.array(act, dtype=np.float32)

        # Slice or pad action dimension if necessary to match action_dim
        if act.shape[-1] != action_dim:
            if act.shape[-1] > action_dim:
                act = act[:, :action_dim]
            else:
                pad = np.zeros((act.shape[0], action_dim - act.shape[-1]), dtype=np.float32)
                act = np.concatenate([act, pad], axis=-1)

        episodes.append(
            Episode(
                episode_id=ep_id,
                language_instruction=inst,
                observations=obs,
                actions=act,
            )
        )

    return UnifiedTrajectoryDataset(
        episodes=episodes,
        action_chunk_size=action_chunk_size,
        history_length=history_length,
        action_dim=action_dim,
    )


def load_lerobot_from_local_dir(
    data_dir: Union[str, Path],
    max_episodes: Optional[int] = None,
    action_chunk_size: int = 16,
    history_length: int = 2,
    action_dim: int = 7,
) -> UnifiedTrajectoryDataset:
    """
    Loads LeRobot episodes saved as numpy/npz bundles in a local folder.
    Each file (e.g. episode_000.npz) contains 'observations', 'actions', and 'task'.
    """
    data_dir = Path(data_dir)
    ep_files = sorted(data_dir.glob("*.npz"))
    if not ep_files:
        raise FileNotFoundError(f"No .npz episode files found in {data_dir}")

    num_to_load = len(ep_files) if max_episodes is None else min(max_episodes, len(ep_files))
    raw_episodes = []

    for i in range(num_to_load):
        with np.load(ep_files[i], allow_pickle=True) as data:
            raw_episodes.append({
                "observations": data["observations"],
                "actions": data["actions"],
                "task": str(data.get("task", "perform robotic task")),
                "episode_id": ep_files[i].stem,
            })

    return load_lerobot_from_dict_episodes(
        raw_episodes,
        action_chunk_size=action_chunk_size,
        history_length=history_length,
        action_dim=action_dim,
    )


def create_lerobot_mock_dir(
    target_dir: Union[str, Path],
    num_episodes: int = 2,
    steps_per_episode: int = 15,
    img_shape: Tuple[int, int] = (64, 64),
    action_dim: int = 7,
) -> Path:
    """
    Creates a mock LeRobot dataset directory for local testing without network requests.
    """
    target_dir = Path(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    tasks = [
        "transfer red cube from left arm to right arm",
        "insert black peg into target socket",
    ]

    for ep_idx in range(num_episodes):
        obs = np.random.randint(0, 255, size=(steps_per_episode, *img_shape, 3), dtype=np.uint8)
        actions = np.random.uniform(-0.05, 0.05, size=(steps_per_episode, action_dim)).astype(np.float32)
        task = tasks[ep_idx % len(tasks)]

        file_path = target_dir / f"episode_{ep_idx:04d}.npz"
        np.savez_compressed(
            file_path,
            observations=obs,
            actions=actions,
            task=task,
        )

    return target_dir
