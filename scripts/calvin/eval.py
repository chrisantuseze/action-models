#!/usr/bin/env python3
"""Closed-loop CALVIN evaluation (official 1000 x 5-subtask protocol) for pi0.5, ACWM, or both combined.

    # pi0.5 (start scripts/pi05/serve.py first, locally or on a remote GPU)
    uv run python scripts/calvin/eval.py --policy pi05 --split-dir data/calvin/task_ABC_D/validation

    # ACWM's own action head
    uv run python scripts/calvin/eval.py --policy acwm --acwm-ckpt outputs/acwm/abc/last.pt ...

    # pi0.5 candidates re-ranked by ACWM imagination
    uv run python scripts/calvin/eval.py --policy synergy --acwm-ckpt ... --num-candidates 5

Results: <out-dir>/results.jsonl (one line per chain, resumable) and <out-dir>/summary.json.
"""

import argparse
import dataclasses
import json
import logging
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.calvin.constants import EP_LEN, NUM_SEQUENCES  # noqa: E402


def build_policy(args):
    import torch

    torch.manual_seed(args.seed)
    if args.policy == "pi05":
        from src.policies.pi05 import Pi05Policy

        return Pi05Policy(args.pi05_host, args.pi05_port, replan_steps=args.replan_steps)

    from src.models.acwm.runtime import ACWMRuntime

    device = args.device if torch.cuda.is_available() else "cpu"
    wam = ACWMRuntime.load(args.acwm_ckpt, device=device)
    if args.policy == "acwm":
        from src.policies.acwm_policy import ACWMPolicy

        return ACWMPolicy(wam, replan_steps=min(args.replan_steps, wam.cfg.action_chunk))

    from src.policies.pi05 import Pi05Policy
    from src.policies.synergy import SynergyConfig, SynergyPolicy

    cfg = SynergyConfig(
        num_candidates=args.num_candidates,
        horizon=args.horizon,
        replan_steps=args.replan_steps,
        w_progress=args.w_progress,
        w_agreement=args.w_agreement,
    )
    return SynergyPolicy(Pi05Policy(args.pi05_host, args.pi05_port, replan_steps=args.replan_steps), wam, cfg)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--policy", choices=["pi05", "acwm", "synergy"], required=True)
    p.add_argument("--split-dir", type=Path, required=True, help="CALVIN validation split (has .hydra/)")
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--num-sequences", type=int, default=NUM_SEQUENCES)
    p.add_argument("--ep-len", type=int, default=EP_LEN)
    p.add_argument("--num-videos", type=int, default=0)
    p.add_argument("--no-resume", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--replan-steps", type=int, default=5)
    p.add_argument("--pi05-host", default="localhost")
    p.add_argument("--pi05-port", type=int, default=8000)
    p.add_argument("--acwm-ckpt", type=Path)
    p.add_argument("--num-candidates", type=int, default=5)
    p.add_argument("--horizon", type=int, default=10)
    p.add_argument("--w-progress", type=float, default=1.0)
    p.add_argument("--w-agreement", type=float, default=0.0)
    args = p.parse_args()
    if args.policy in ("acwm", "synergy") and args.acwm_ckpt is None:
        p.error("--acwm-ckpt is required for --policy acwm/synergy")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    random.seed(args.seed)
    np.random.seed(args.seed)
    out_dir = args.out_dir or Path("outputs/calvin_eval") / args.policy
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "args.json").write_text(json.dumps({k: str(v) for k, v in vars(args).items()}, indent=2))

    from src.calvin.env import CalvinSimEnv
    from src.calvin.evaluate import EvalConfig, MultistepEvaluator

    policy = build_policy(args)
    env = CalvinSimEnv(args.split_dir, cuda_device=0)
    cfg = EvalConfig(
        out_dir=out_dir,
        num_sequences=args.num_sequences,
        ep_len=args.ep_len,
        num_videos=args.num_videos,
        resume=not args.no_resume,
    )
    summary = MultistepEvaluator(env, policy, cfg).run()

    if hasattr(policy, "decisions") and policy.decisions:
        with (out_dir / "synergy_decisions.jsonl").open("w") as f:
            for d in policy.decisions:
                f.write(json.dumps(dataclasses.asdict(d)) + "\n")

    sr = summary["success_rate_by_length"]
    print(f"\n{args.policy}: avg len {summary['avg_len']:.3f} | " + " | ".join(f"{k}/5 {v * 100:.1f}%" for k, v in sr.items()))
    print(f"Results in {out_dir}")


if __name__ == "__main__":
    main()
