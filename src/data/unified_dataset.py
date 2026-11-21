"""
Unified Trajectory Dataset:
Provides a unified abstraction for trajectory data that can serve batches
for both Vision-Language-Action (VLA) models (action chunking) and
World Action Models (WAM) (joint next-state & action prediction).
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Any
import numpy as np


@dataclass
class Episode:
    """Represents a single demonstration or rollout episode."""
    episode_id: str
    language_instruction: str
    observations: np.ndarray  # Shape: (T, H, W, C), uint8
    actions: np.ndarray       # Shape: (T, action_dim), float32
    rewards: Optional[np.ndarray] = None  # Shape: (T,)
    dones: Optional[np.ndarray] = None    # Shape: (T,)
    metadata: Optional[Dict[str, Any]] = None

    def __len__(self) -> int:
        return len(self.actions)


class UnifiedTrajectoryDataset:
    """
    Standardized dataset container that formats robot trajectories for:
    1. VLA Models: (Current/History Frames, Instruction) -> Action Chunk [t : t + chunk_size]
    2. WAM Models: (Observation History, Action History, Instruction) -> (Next Observation, Next Action)
    """

    def __init__(
        self,
        episodes: List[Episode],
        action_chunk_size: int = 16,
        history_length: int = 2,
        action_dim: int = 7,
    ):
        self.episodes = episodes
        self.action_chunk_size = action_chunk_size
        self.history_length = history_length
        self.action_dim = action_dim

        # Index valid (episode_idx, timestep) pairs
        self.indices: List[Tuple[int, int]] = []
        for ep_idx, ep in enumerate(self.episodes):
            ep_len = len(ep)
            if ep_len > 0:
                for t in range(ep_len):
                    self.indices.append((ep_idx, t))

    def __len__(self) -> int:
        return len(self.indices)

    def get_vla_sample(self, idx: int) -> Dict[str, Any]:
        """
        Formats sample for VLA (e.g., pi0.5):
        - Observation: past `history_length` frames
        - Action Chunk: future `action_chunk_size` actions
        - Instruction: language goal
        """
        ep_idx, t = self.indices[idx]
        ep = self.episodes[ep_idx]
        ep_len = len(ep)

        # Observation history (pad with first frame if t < history_length)
        obs_seq = []
        for offset in reversed(range(self.history_length)):
            hist_t = max(0, t - offset)
            obs_seq.append(ep.observations[hist_t])
        obs_seq = np.stack(obs_seq, axis=0)  # (history_length, H, W, C)

        # Future action chunk (pad with last action if t + chunk_size > ep_len)
        chunk = []
        for step in range(self.action_chunk_size):
            future_t = min(ep_len - 1, t + step)
            chunk.append(ep.actions[future_t])
        action_chunk = np.stack(chunk, axis=0)  # (chunk_size, action_dim)

        return {
            "observations": obs_seq,
            "action_chunk": action_chunk,
            "instruction": ep.language_instruction,
            "timestep": t,
            "episode_id": ep.episode_id,
        }

    def get_wam_sample(self, idx: int) -> Dict[str, Any]:
        """
        Formats sample for World Action Model (e.g., GR-1):
        - Observation history: past frames
        - Current action executed: action at time t
        - Target next observation: observation at t + 1
        - Target action: action at time t
        """
        ep_idx, t = self.indices[idx]
        ep = self.episodes[ep_idx]
        ep_len = len(ep)

        # Current observation
        current_obs = ep.observations[t]

        # Target next observation (for world model prediction loss)
        next_t = min(ep_len - 1, t + 1)
        next_obs = ep.observations[next_t]

        current_action = ep.actions[t]

        return {
            "current_obs": current_obs,
            "current_action": current_action,
            "target_next_obs": next_obs,
            "instruction": ep.language_instruction,
            "timestep": t,
            "episode_id": ep.episode_id,
        }

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """Returns a combined dictionary containing both representations."""
        return {
            "vla": self.get_vla_sample(idx),
            "wam": self.get_wam_sample(idx),
        }
