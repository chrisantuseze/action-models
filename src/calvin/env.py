"""Thin wrapper around the real CALVIN PyBullet simulator (``calvin_env``).

Requires the ``calvin`` dependency group (``uv sync --extra calvin``). Rendering is headless through EGL.
"""

import logging
import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np

from .constants import ACTION_DIM, OBS_SPACE

logger = logging.getLogger(__name__)

Obs = Dict[str, Any]


def _select_egl_device(cuda_device: int) -> None:
    """Points PyBullet's EGL renderer at the GPU matching ``cuda_device`` (as calvin_models does)."""
    if "EGL_VISIBLE_DEVICES" in os.environ:
        return
    try:
        from calvin_env.utils.utils import EglDeviceNotFoundError, get_egl_device_id

        egl_id = get_egl_device_id(cuda_device)
    except Exception as e:  # EglDeviceNotFoundError, or the egl_check helper was not compiled
        logger.warning("Could not map CUDA device %d to an EGL device (%s); using EGL device 0.", cuda_device, e)
        egl_id = 0
    os.environ["EGL_VISIBLE_DEVICES"] = str(egl_id)


def postprocess_action(action: np.ndarray) -> np.ndarray:
    """Validates a policy action and snaps the gripper to {-1, 1} as the simulator requires."""
    action = np.asarray(action, dtype=np.float64).reshape(-1)
    if action.shape[0] != ACTION_DIM:
        raise ValueError(f"CALVIN expects {ACTION_DIM}-d relative actions, got shape {action.shape}")
    if not np.all(np.isfinite(action)):
        raise ValueError(f"Non-finite action: {action}")
    out = action.copy()  # calvin_env scales the relative part in place, so never hand it the caller's array
    out[:6] = np.clip(out[:6], -1.0, 1.0)
    out[6] = 1.0 if out[6] > 0 else -1.0
    return out


class CalvinSimEnv:
    """CALVIN environment returning raw observations::

        {"rgb_obs": {"rgb_static": (200,200,3) uint8, "rgb_gripper": (84,84,3) uint8},
         "robot_obs": (15,) float, "scene_obs": (24,) float, "depth_obs": {}}
    """

    def __init__(
        self,
        split_dir: Union[str, Path],
        cuda_device: int = 0,
        show_gui: bool = False,
    ):
        split_dir = Path(split_dir)
        if not (split_dir / ".hydra" / "merged_config.yaml").exists():
            raise FileNotFoundError(
                f"{split_dir} has no .hydra/merged_config.yaml; pass a CALVIN split directory such as "
                "task_ABC_D/validation."
            )
        if not show_gui:
            _select_egl_device(cuda_device)
        try:
            from calvin_env.envs.play_table_env import get_env
        except ImportError as e:
            raise ImportError(
                "calvin_env is not installed. Install the simulator with `uv sync --extra calvin`."
            ) from e
        self._env = get_env(split_dir, obs_space=OBS_SPACE, show_gui=show_gui)

    def reset(self, robot_obs: Optional[np.ndarray] = None, scene_obs: Optional[np.ndarray] = None) -> Obs:
        return self._env.reset(robot_obs=robot_obs, scene_obs=scene_obs)

    def step(self, action: np.ndarray) -> Tuple[Obs, Dict[str, Any]]:
        obs, _, _, info = self._env.step(postprocess_action(action))
        return obs, info

    def get_obs(self) -> Obs:
        return self._env.get_obs()

    def get_info(self) -> Dict[str, Any]:
        return self._env.get_info()

    def close(self) -> None:
        self._env.close()
