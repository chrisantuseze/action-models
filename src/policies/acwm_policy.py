"""ACWM used directly as a policy through its action head (the world-action-model baseline)."""

from typing import Any, Dict, List

import numpy as np
import torch

from ..models.acwm.model import ACWM
from ..models.acwm.runtime import ACWMRuntime, ObsHistory


class ACWMPolicy:
    def __init__(self, runtime: ACWMRuntime, replan_steps: int = 1):
        if not 1 <= replan_steps <= runtime.cfg.action_chunk:
            raise ValueError(f"replan_steps must be in [1, {runtime.cfg.action_chunk}]")
        self.rt = runtime
        self.replan_steps = replan_steps
        self.history = ObsHistory(runtime)
        self._queue: List[np.ndarray] = []

    def reset(self) -> None:
        self.history.reset()
        self._queue = []

    @torch.no_grad()
    def step(self, obs: Dict[str, Any], instruction: str) -> np.ndarray:
        self.history.observe(obs)
        if not self._queue:
            lat, st, acts = self.history.window_inputs()
            out = self.rt.model(lat, st, acts, self.rt.lang_tensor(instruction))
            chunk = ACWM.actions_to_env(out["action_chunk"][0, -1]).cpu().numpy()
            self._queue = list(chunk[: self.replan_steps])
        action = self._queue.pop(0)
        self.history.record_action(action)
        return action
