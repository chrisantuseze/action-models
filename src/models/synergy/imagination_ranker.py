"""
Imagination Ranker (Synergy Module):
Synthesizes pi0.5 (VLA) and GR-1 (WAM).
1. Samples K candidate action chunks from pi0.5.
2. Uses GR-1 to imagine the future visual state for each candidate.
3. Ranks candidates by goal alignment / physical feasibility.
4. Selects the optimal action chunk for execution.
"""

from typing import List, Dict, Any, Tuple
import numpy as np
from ..vla.pi05_policy import Pi05Policy
from ..wam.gr1_wam import GR1WorldActionModel


class ImaginationRanker:
    """
    Ranks action chunks proposed by a VLA using forward simulation
    from a World Action Model.
    """

    def __init__(
        self,
        vla_policy: Pi05Policy,
        world_model: GR1WorldActionModel,
        num_candidates: int = 5,
        temperature: float = 1.0,
    ):
        self.vla_policy = vla_policy
        self.world_model = world_model
        self.num_candidates = num_candidates
        self.temperature = temperature

    def select_action_chunk(
        self,
        current_obs: np.ndarray,
        instruction: str,
        goal_obs: np.ndarray,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        r"""
        Executes imagination-guided selection:
        1. Sample K candidate action chunks from pi0.5.
        2. Roll each forward through GR-1 to get imagined state \hat{O}.
        3. Score distance || \hat{O} - goal_obs ||_2.
        4. Return best action chunk and diagnostics.
        """
        # Step 1: Sample candidates from pi0.5
        candidate_chunks = self.vla_policy.sample_action_chunks(
            observation=current_obs,
            instruction=instruction,
            num_candidates=self.num_candidates,
            temperature=self.temperature,
        )

        scores = []
        imagined_states = []

        # Step 2 & 3: Simulate future state and score against goal
        for cand in candidate_chunks:
            imagined_obs = self.world_model.predict_future_state(
                current_obs=current_obs,
                action_chunk=cand,
                instruction=instruction,
            )
            imagined_states.append(imagined_obs)

            # Mean squared error to target goal observation
            error = float(np.mean((imagined_obs.astype(np.float32) - goal_obs.astype(np.float32)) ** 2))
            scores.append(error)

        # Step 4: Pick candidate with lowest error (highest alignment)
        best_idx = int(np.argmin(scores))
        best_chunk = candidate_chunks[best_idx]

        diagnostics = {
            "num_candidates": len(candidate_chunks),
            "scores": scores,
            "best_candidate_idx": best_idx,
            "best_score": scores[best_idx],
            "worst_score": max(scores),
            "imagined_states": imagined_states,
        }

        return best_chunk, diagnostics
