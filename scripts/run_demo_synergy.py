#!/usr/bin/env python3
"""
End-to-End Demo: VLA (pi0.5) + WAM (GR-1) Synergy Pipeline
Demonstrates:
1. Synthetic dataset generation.
2. VLA candidate action chunk generation.
3. WAM future state imagination.
4. Imagination-guided candidate re-ranking.
"""

import sys
from pathlib import Path
import numpy as np

# Add src to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.synthetic_generator import generate_synthetic_dataset
from src.models.vla.pi05_policy import Pi05Policy
from src.models.wam.gr1_wam import GR1WorldActionModel
from src.models.synergy.imagination_ranker import ImaginationRanker


def main():
    print("=" * 65)
    print("Action Models Playground: pi0.5 (VLA) + GR-1 (WAM) Synergy Demo")
    print("=" * 65)

    # 1. Generate a small synthetic dataset for testing
    print("\n[Step 1] Initializing Synthetic Trajectory Dataset...")
    dataset = generate_synthetic_dataset(num_episodes=3, episode_length=20, image_shape=(64, 64, 3))
    print(f"  -> Generated {len(dataset.episodes)} episodes, total timesteps: {len(dataset)}")

    sample = dataset[0]
    print(f"  -> Sample Instruction: '{sample['vla']['instruction']}'")
    print(f"  -> VLA Observation shape: {sample['vla']['observations'].shape}")
    print(f"  -> VLA Action chunk shape: {sample['vla']['action_chunk'].shape}")
    print(f"  -> WAM Target Next Obs shape: {sample['wam']['target_next_obs'].shape}")

    # 2. Instantiate Policy, World Model, and Synergy Ranker
    print("\n[Step 2] Initializing Models...")
    vla = Pi05Policy(action_dim=7, chunk_size=16)
    wam = GR1WorldActionModel(action_dim=7)
    ranker = ImaginationRanker(vla_policy=vla, world_model=wam, num_candidates=5, temperature=1.0)
    print("  -> pi0.5 (Flow Matching VLA) ready.")
    print("  -> GR-1 (Joint World Action Model) ready.")
    print("  -> ImaginationRanker ready.")

    # 3. Simulate an inference step with goal observation
    print("\n[Step 3] Running Foresight Action Re-ranking...")
    current_obs = sample["vla"]["observations"][-1]
    instruction = sample["vla"]["instruction"]
    # Target goal: future frame in the demonstration
    goal_obs = dataset.episodes[0].observations[-1]

    best_action_chunk, diag = ranker.select_action_chunk(
        current_obs=current_obs,
        instruction=instruction,
        goal_obs=goal_obs,
    )

    print(f"  -> Evaluated {diag['num_candidates']} candidate action chunks.")
    for idx, score in enumerate(diag["scores"]):
        marker = " (SELECTED)" if idx == diag["best_candidate_idx"] else ""
        print(f"     Candidate {idx}: MSE to goal = {score:.4f}{marker}")

    print(f"\n  -> Best Action Chunk shape: {best_action_chunk.shape}")
    print(f"  -> Mean nominal action: {np.mean(best_action_chunk, axis=0)}")
    print("\n[SUCCESS] Pipeline executed cleanly end-to-end!")
    print("=" * 65)


if __name__ == "__main__":
    main()
