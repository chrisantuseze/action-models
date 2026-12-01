"""Server-side wrapper that lets one request return K independently sampled action chunks.

Each ``Policy.infer`` call splits the policy's RNG, so K calls draw K different flow-matching noise samples
and every sample goes through exactly the same input/output transforms as a normal request.
"""

import numpy as np
from openpi_client import base_policy as _base_policy


class CandidatePolicy(_base_policy.BasePolicy):
    MAX_CANDIDATES = 64

    def __init__(self, policy: _base_policy.BasePolicy):
        self._policy = policy

    @property
    def metadata(self):
        return getattr(self._policy, "metadata", {})

    def infer(self, obs: dict) -> dict:
        obs = dict(obs)
        k = obs.pop("num_candidates", None)
        if k is None:
            return self._policy.infer(obs)
        k = int(k)
        if not 1 <= k <= self.MAX_CANDIDATES:
            raise ValueError(f"num_candidates must be in [1, {self.MAX_CANDIDATES}], got {k}")
        results = [self._policy.infer(obs) for _ in range(k)]
        return {
            "actions": np.stack([np.asarray(r["actions"]) for r in results]),
            "policy_timing": {"infer_ms": float(sum(r.get("policy_timing", {}).get("infer_ms", 0.0) for r in results))},
        }
