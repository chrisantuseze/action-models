"""Model-side encoding of CALVIN's proprioceptive state (numpy only, shared by ACWM and openpi).

The TCP roll sits at the +-pi wrap for most of the data and yaw can reach it, so raw Euler angles jump by 2*pi
between nearly identical poses. Both are replaced by (sin, cos); pitch stays well inside +-1 and is kept.
"""

import numpy as np

from .constants import ROBOT_OBS_DIM

WRAPPING_ANGLES = (3, 5)  # roll, yaw in robot_obs
KEPT_DIMS = tuple(i for i in range(ROBOT_OBS_DIM) if i not in WRAPPING_ANGLES)

# Encoded layout: the 13 kept dims in their original order, then (sin, cos) of roll and of yaw.
STATE_DIM = len(KEPT_DIMS) + 2 * len(WRAPPING_ANGLES)
SIN_COS_PAIRS = tuple((len(KEPT_DIMS) + 2 * i, len(KEPT_DIMS) + 2 * i + 1) for i in range(len(WRAPPING_ANGLES)))


def encode_state(robot_obs) -> np.ndarray:
    """robot_obs (..., 15) -> encoded state (..., STATE_DIM) float32."""
    x = np.asarray(robot_obs)
    if x.shape[-1] != ROBOT_OBS_DIM:
        raise ValueError(f"Expected robot_obs with last dim {ROBOT_OBS_DIM}, got shape {x.shape}")
    angles = x[..., list(WRAPPING_ANGLES)]
    sin_cos = np.stack([np.sin(angles), np.cos(angles)], axis=-1).reshape(*x.shape[:-1], -1)
    return np.concatenate([x[..., list(KEPT_DIMS)], sin_cos], axis=-1).astype(np.float32)
