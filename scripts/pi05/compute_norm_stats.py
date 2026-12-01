#!/usr/bin/env python3
"""Compute pi0.5 normalisation statistics for a CALVIN LeRobot dataset (run before training).

    uv run --project external/openpi python scripts/pi05/compute_norm_stats.py \
        --config-name pi05_calvin_lora --repo-id calvin/task_ABC_D

Writes assets/openpi/<config-name>/<repo-id>/norm_stats.json.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import tyro  # noqa: E402

from openpi_calvin.config import DEFAULT_REPO_ID, register  # noqa: E402
from openpi_calvin.scripts import load_openpi_script, pop_cli_option  # noqa: E402

if __name__ == "__main__":
    register(pop_cli_option("--repo-id", DEFAULT_REPO_ID))
    tyro.cli(load_openpi_script("compute_norm_stats").main)
