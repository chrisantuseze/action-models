#!/usr/bin/env python3
"""Serve a fine-tuned pi0.5 CALVIN checkpoint over websocket (with multi-candidate sampling support).

    uv run --project external/openpi python scripts/pi05/serve.py \
        --checkpoint-dir checkpoints/openpi/pi05_calvin_lora/calvin_abc_lora/29999 --port 8000

Clients: src/policies/pi05.py (Pi05Policy / SynergyPolicy) from the evaluation environment. The server can
run on a remote GPU box; point the client at it with --pi05-host.
"""

import dataclasses
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import tyro  # noqa: E402
from openpi.policies import policy_config as _policy_config  # noqa: E402
from openpi.serving import websocket_policy_server  # noqa: E402
from openpi.training import config as _config  # noqa: E402

from openpi_calvin.candidate_policy import CandidatePolicy  # noqa: E402
from openpi_calvin.config import DEFAULT_REPO_ID, register  # noqa: E402


@dataclasses.dataclass
class Args:
    checkpoint_dir: str
    config: str = "pi05_calvin_lora"
    repo_id: str = DEFAULT_REPO_ID  # must match training: selects the norm stats stored in the checkpoint
    port: int = 8000
    pytorch_device: str | None = None  # only for PyTorch-converted checkpoints


def main(args: Args) -> None:
    register(args.repo_id)
    policy = _policy_config.create_trained_policy(
        _config.get_config(args.config), args.checkpoint_dir, pytorch_device=args.pytorch_device
    )
    logging.info("Serving %s from %s on port %d", args.config, args.checkpoint_dir, args.port)
    websocket_policy_server.WebsocketPolicyServer(
        policy=CandidatePolicy(policy), host="0.0.0.0", port=args.port, metadata=policy.metadata
    ).serve_forever()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main(tyro.cli(Args))
