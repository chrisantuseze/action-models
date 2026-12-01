"""pi0.5 policy client.

pi0.5 runs inside openpi's own environment (JAX/PyTorch, Python 3.11), usually on a larger GPU, and is served
over websocket by ``scripts/pi05/serve.py``. This client lives in the evaluation environment and only needs
the lightweight ``openpi-client`` package. The observation dict it sends must match ``CalvinInputs`` in
``openpi_calvin/calvin_policy.py`` and the keys written by ``scripts/pi05/convert_calvin_to_lerobot.py``.
"""

from typing import Any, Dict, List, Optional

import numpy as np

from ..calvin.constants import ACTION_DIM, GRIPPER_CAM, STATIC_CAM


def calvin_obs_to_openpi(obs: Dict[str, Any], instruction: str) -> Dict[str, Any]:
    """Raw CALVIN observation -> openpi request. Images are sent at native resolution (200x200 / 84x84);
    openpi's ``ResizeImages`` pads/resizes them to 224 exactly as it does for the training data."""
    return {
        "observation/image": np.ascontiguousarray(obs["rgb_obs"][STATIC_CAM], dtype=np.uint8),
        "observation/wrist_image": np.ascontiguousarray(obs["rgb_obs"][GRIPPER_CAM], dtype=np.uint8),
        "observation/state": np.asarray(obs["robot_obs"], dtype=np.float32),
        "prompt": instruction,
    }


class Pi05Policy:
    """Executes ``replan_steps`` actions of each predicted chunk, then queries the server again."""

    def __init__(self, host: str = "localhost", port: int = 8000, replan_steps: int = 5, client=None):
        if client is None:
            from openpi_client import websocket_client_policy

            client = websocket_client_policy.WebsocketClientPolicy(host, port)
        self.client = client
        self.replan_steps = replan_steps
        self._queue: List[np.ndarray] = []

    @property
    def metadata(self) -> Dict[str, Any]:
        return self.client.get_server_metadata() if hasattr(self.client, "get_server_metadata") else {}

    def reset(self) -> None:
        self._queue = []

    def predict_chunk(self, obs: Dict[str, Any], instruction: str) -> np.ndarray:
        actions = np.asarray(self.client.infer(calvin_obs_to_openpi(obs, instruction))["actions"], np.float32)
        if actions.ndim != 2 or actions.shape[1] != ACTION_DIM:
            raise ValueError(f"Expected an action chunk of shape (H, {ACTION_DIM}), got {actions.shape}")
        return actions

    def sample_candidates(self, obs: Dict[str, Any], instruction: str, num_candidates: int) -> np.ndarray:
        """Draws ``num_candidates`` independent chunks (fresh flow-matching noise each) -> (K, H, 7).

        Uses one round trip when the server is ``scripts/pi05/serve.py`` (which understands
        ``num_candidates``); against a stock openpi server it falls back to K separate requests.
        """
        request = calvin_obs_to_openpi(obs, instruction)
        request["num_candidates"] = int(num_candidates)
        actions = np.asarray(self.client.infer(request)["actions"], np.float32)
        if actions.ndim == 3:
            if actions.shape[0] != num_candidates:
                raise ValueError(f"Server returned {actions.shape[0]} candidates, expected {num_candidates}")
            return actions
        rest = [self.predict_chunk(obs, instruction) for _ in range(num_candidates - 1)]
        return np.stack([actions, *rest])

    def step(self, obs: Dict[str, Any], instruction: str) -> np.ndarray:
        if not self._queue:
            self._queue = list(self.predict_chunk(obs, instruction)[: self.replan_steps])
        return self._queue.pop(0)
