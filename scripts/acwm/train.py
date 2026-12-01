#!/usr/bin/env python3
"""Train the Action-Conditioned World-Action Model on CALVIN.

    uv run python scripts/acwm/train.py --config configs/acwm/calvin_abc.yaml
    uv run python scripts/acwm/train.py --config configs/acwm/calvin_debug.yaml --set train.max_steps=200
"""

import argparse
import logging
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.training.train_acwm import train  # noqa: E402


def apply_override(cfg: dict, expr: str) -> None:
    key, _, raw = expr.partition("=")
    if not _:
        raise ValueError(f"--set expects key.path=value, got {expr!r}")
    *parents, leaf = key.split(".")
    node = cfg
    for p in parents:
        node = node.setdefault(p, {})
    node[leaf] = yaml.safe_load(raw)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override a config value")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = yaml.safe_load(args.config.read_text())
    for expr in args.set:
        apply_override(cfg, expr)
    ckpt = train(cfg)
    print(f"Checkpoint: {ckpt}")


if __name__ == "__main__":
    main()
