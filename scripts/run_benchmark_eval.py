#!/usr/bin/env python3
"""
CLI Utility: Benchmark Evaluation Harness
Runs closed-loop multi-step evaluation for pi0.5, GR-1, and Synergy Re-ranking.

Usage:
    python scripts/run_benchmark_eval.py --all --num_episodes 5
    python scripts/run_benchmark_eval.py --policy synergy --num_episodes 10
"""

import argparse
import sys
from pathlib import Path
import numpy as np

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.envs.calvin_env import CalvinEnvWrapper
from src.evaluators.benchmark_runner import BenchmarkRunner
from src.models.vla.pi05_policy import Pi05Policy
from src.models.wam.gr1_wam import GR1WorldActionModel
from src.models.synergy.imagination_ranker import ImaginationRanker


def main():
    parser = argparse.ArgumentParser(description="Evaluate policies on closed-loop benchmark.")
    parser.add_argument(
        "--policy",
        choices=["pi05", "gr1", "synergy", "all"],
        default="all",
        help="Which policy to evaluate (default: all).",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Shortcut to evaluate all policies.",
    )
    parser.add_argument(
        "--num_episodes",
        type=int,
        default=5,
        help="Number of evaluation episodes per policy (default: 5).",
    )
    parser.add_argument(
        "--max_steps",
        type=int,
        default=30,
        help="Maximum steps per episode (default: 30).",
    )

    args = parser.parse_args()

    print("=" * 70)
    print("Action Models Playground: Closed-Loop Benchmark Evaluation")
    print(f"Episodes per policy: {args.num_episodes} | Max steps: {args.max_steps}")
    print("=" * 70)

    env = CalvinEnvWrapper(img_shape=(64, 64), max_episode_steps=args.max_steps)
    runner = BenchmarkRunner(env)

    # Initialize policies
    vla_policy = Pi05Policy(action_dim=7, chunk_size=8)
    wam_model = GR1WorldActionModel(action_dim=7)
    synergy_policy = ImaginationRanker(
        vla_policy=vla_policy,
        world_model=wam_model,
        num_candidates=3,
    )

    policies_to_eval = []
    if args.policy in ["pi05", "all"]:
        policies_to_eval.append((vla_policy, "pi0.5 (VLA Flow Matching)"))
    if args.policy in ["gr1", "all"]:
        policies_to_eval.append((wam_model, "GR-1 (Joint World Action Model)"))
    if args.policy in ["synergy", "all"]:
        policies_to_eval.append((synergy_policy, "Synergy (pi0.5 + GR-1 Foresight)"))

    results = []
    for pol, name in policies_to_eval:
        print(f"\nEvaluating: {name}...")
        res = runner.evaluate_policy(pol, policy_name=name, num_episodes=args.num_episodes)
        results.append(res)
        print(f"  -> Success Rate: {res['success_rate'] * 100:.1f}%")
        print(f"  -> Mean Steps:   {res['mean_episode_length']:.1f}")

    # Print Summary Table
    print("\n" + "=" * 70)
    print(f"{'Policy Name':<35} | {'Success Rate':<14} | {'Mean Steps':<12}")
    print("-" * 70)
    for res in results:
        sr_str = f"{res['success_rate'] * 100:.1f}%"
        step_str = f"{res['mean_episode_length']:.1f}"
        print(f"{res['policy']:<35} | {sr_str:<14} | {step_str:<12}")
    print("=" * 70)


if __name__ == "__main__":
    main()
