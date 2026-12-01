"""pi0.5 + ACWM: imagination-guided re-ranking of VLA action chunks.

Every ``replan_steps`` steps:
  1. sample K action chunks from pi0.5 (different flow-matching noise),
  2. roll each chunk forward ``horizon`` steps through ACWM, conditioned on the real observation history and
     on the candidate actions themselves,
  3. score each imagined future, execute the first ``replan_steps`` actions of the best candidate.

Score = w_progress * (imagined task progress at the end of the rollout - progress now)
      + w_agreement * (-mean |candidate - ACWM's own action chunk| over the overlapping steps)
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from ..models.acwm.runtime import ACWMRuntime, ObsHistory
from .pi05 import Pi05Policy


@dataclass
class SynergyConfig:
    num_candidates: int = 5
    horizon: int = 10  # imagined steps per candidate (<= pi0.5 chunk length)
    replan_steps: int = 5
    w_progress: float = 1.0
    w_agreement: float = 0.0


@dataclass
class Decision:
    scores: List[float]
    progress_gain: List[float]
    agreement: List[float]
    chosen: int


class SynergyPolicy:
    def __init__(self, vla: Pi05Policy, wam: ACWMRuntime, cfg: Optional[SynergyConfig] = None):
        cfg = cfg or SynergyConfig()
        if cfg.replan_steps > cfg.horizon:
            raise ValueError("replan_steps must not exceed horizon")
        self.vla, self.wam, self.cfg = vla, wam, cfg
        self.history = ObsHistory(wam)
        self.decisions: List[Decision] = []
        self._queue: List[np.ndarray] = []

    def reset(self) -> None:
        self.history.reset()
        self.vla.reset()
        self._queue = []

    @staticmethod
    def _binarize_gripper(chunks: np.ndarray) -> np.ndarray:
        out = np.array(chunks, dtype=np.float32, copy=True)
        out[..., :6] = np.clip(out[..., :6], -1.0, 1.0)
        out[..., 6] = np.where(out[..., 6] > 0, 1.0, -1.0)
        return out  # exactly what the simulator would execute, so ACWM imagines the real consequences

    @torch.no_grad()
    def score(self, candidates: np.ndarray, instruction: str) -> Decision:
        K = candidates.shape[0]
        H = min(self.cfg.horizon, candidates.shape[1])
        plan = torch.as_tensor(candidates[:, :H], device=self.wam.device)
        lat, st, past = self.history.tensors(K)
        out = self.wam.model.imagine(lat, st, past, self.wam.lang_tensor(instruction, K), plan)
        gain = (out["progress"][:, -1] - out["progress"][:, 0]).cpu().numpy()
        own = out["own_action_chunk"]
        m = min(own.shape[1], H)
        agreement = -(plan[:, :m] - own[:, :m]).abs().mean(dim=(1, 2)).cpu().numpy()
        scores = self.cfg.w_progress * gain + self.cfg.w_agreement * agreement
        return Decision(
            scores=scores.tolist(),
            progress_gain=gain.tolist(),
            agreement=agreement.tolist(),
            chosen=int(np.argmax(scores)),
        )

    def step(self, obs: Dict[str, Any], instruction: str) -> np.ndarray:
        self.history.observe(obs)
        if not self._queue:
            cands = self._binarize_gripper(self.vla.sample_candidates(obs, instruction, self.cfg.num_candidates))
            decision = self.score(cands, instruction)
            self.decisions.append(decision)
            self._queue = list(cands[decision.chosen, : self.cfg.replan_steps])
        action = self._queue.pop(0)
        self.history.record_action(action)
        return action
