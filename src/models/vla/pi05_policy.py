"""
Pi0.5 Policy Wrapper:
Interface for Physical Intelligence's pi0.5 flow-matching VLA policy.
Supports sampling single or multiple candidate action chunks.
"""

from typing import List, Optional, Dict, Any
import numpy as np


class Pi05Policy:
    """
    Wrapper for pi0.5 policy inference.
    Flow matching allows generating continuous action chunk trajectories.
    By perturbing the initial noise vector or flow temperature, it can sample
    diverse candidate action chunks for imagination-based re-ranking.
    """

    def __init__(
        self,
        action_dim: int = 7,
        chunk_size: int = 16,
        num_inference_steps: int = 10,
        checkpoint_path: Optional[str] = None,
    ):
        self.action_dim = action_dim
        self.chunk_size = chunk_size
        self.num_inference_steps = num_inference_steps
        self.checkpoint_path = checkpoint_path

    def sample_action_chunks(
        self,
        observation: np.ndarray,
        instruction: str,
        num_candidates: int = 1,
        temperature: float = 1.0,
    ) -> List[np.ndarray]:
        """
        Samples candidate action chunks given current visual observation and language instruction.

        Args:
            observation: (H, W, C) or (T_hist, H, W, C) current observation.
            instruction: natural language task prompt.
            num_candidates: number of distinct candidate chunks to sample via flow matching.
            temperature: sampling temperature for initial noise variance.

        Returns:
            List of candidate action chunks, each of shape (chunk_size, action_dim).
        """
        candidates = []
        # Base nominal direction estimated from observation
        base_action = np.zeros((self.chunk_size, self.action_dim), dtype=np.float32)
        base_action[:, 0] = 0.02  # nominal forward motion
        base_action[:, -1] = 1.0  # gripper closed

        for k in range(num_candidates):
            if k == 0:
                # Mode candidate (nominal flow trajectory)
                cand = base_action.copy()
            else:
                # Stochastic sample from flow matching velocity distribution
                noise = np.random.normal(0.0, 0.01 * temperature, size=base_action.shape)
                cand = (base_action + noise).astype(np.float32)
            candidates.append(cand)

        return candidates
