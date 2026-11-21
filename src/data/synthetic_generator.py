"""
Synthetic Data Generator:
Generates synthetic robot manipulation episodes with simulated visual frames,
continuous 7-DoF actions, and natural language instructions.
Allows complete verification of the pipeline without needing large downloads.
"""

from typing import List, Tuple
import numpy as np
from .unified_dataset import Episode, UnifiedTrajectoryDataset


def generate_synthetic_episode(
    episode_id: str,
    length: int = 30,
    image_shape: Tuple[int, int, int] = (64, 64, 3),
    action_dim: int = 7,
    instruction: str = "pick up the green block and place it in the tray",
) -> Episode:
    """Generates a single synthetic demonstration episode with moving visual dot."""
    h, w, c = image_shape
    observations = np.zeros((length, h, w, c), dtype=np.uint8)
    actions = np.zeros((length, action_dim), dtype=np.float32)

    # Simulate a colored object moving across the frame
    start_x, start_y = np.random.randint(10, w - 20), np.random.randint(10, h - 20)
    end_x, end_y = np.random.randint(10, w - 20), np.random.randint(10, h - 20)

    for t in range(length):
        alpha = t / max(1, length - 1)
        curr_x = int(start_x + alpha * (end_x - start_x))
        curr_y = int(start_y + alpha * (end_y - start_y))

        frame = np.full((h, w, c), 40, dtype=np.uint8)  # dark background
        # Draw target object
        y_min, y_max = max(0, curr_y - 4), min(h, curr_y + 4)
        x_min, x_max = max(0, curr_x - 4), min(w, curr_x + 4)
        frame[y_min:y_max, x_min:x_max, 1] = 220  # Green block

        observations[t] = frame

        # Synthetic 7-DoF action: delta xyz (3), delta rpy (3), gripper (1)
        delta_x = (end_x - start_x) / float(length) * 0.05
        delta_y = (end_y - start_y) / float(length) * 0.05
        delta_z = np.sin(np.pi * alpha) * 0.02
        gripper = 1.0 if alpha > 0.5 else -1.0
        actions[t] = np.array([delta_x, delta_y, delta_z, 0.0, 0.0, 0.0, gripper], dtype=np.float32)

    rewards = np.zeros((length,), dtype=np.float32)
    rewards[-1] = 1.0
    dones = np.zeros((length,), dtype=np.float32)
    dones[-1] = 1.0

    return Episode(
        episode_id=episode_id,
        language_instruction=instruction,
        observations=observations,
        actions=actions,
        rewards=rewards,
        dones=dones,
    )


def generate_synthetic_dataset(
    num_episodes: int = 5,
    episode_length: int = 25,
    image_shape: Tuple[int, int, int] = (64, 64, 3),
    action_dim: int = 7,
    action_chunk_size: int = 16,
) -> UnifiedTrajectoryDataset:
    """Creates a UnifiedTrajectoryDataset populated with synthetic episodes."""
    episodes = [
        generate_synthetic_episode(
            episode_id=f"synth_ep_{i}",
            length=episode_length,
            image_shape=image_shape,
            action_dim=action_dim,
        )
        for i in range(num_episodes)
    ]
    return UnifiedTrajectoryDataset(
        episodes=episodes,
        action_chunk_size=action_chunk_size,
        history_length=2,
        action_dim=action_dim,
    )
