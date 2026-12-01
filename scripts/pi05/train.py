#!/usr/bin/env python3
"""Fine-tune pi0.5 on CALVIN with openpi's trainer (JAX).

    uv run --project external/openpi python scripts/pi05/train.py pi05_calvin_lora \
        --exp-name calvin_abc_lora --repo-id calvin/task_ABC_D [--overwrite] [--wandb-enabled]

Any openpi TrainConfig field can be overridden on the command line (e.g. --batch-size 16,
--num-train-steps 20000). Checkpoints: checkpoints/openpi/<config>/<exp-name>/<step>/.
Memory (openpi docs): LoRA > 22.5 GB, full fine-tune > 70 GB.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from openpi.training import config as _config  # noqa: E402

from openpi_calvin.config import DEFAULT_REPO_ID, register  # noqa: E402
from openpi_calvin.scripts import load_openpi_script, pop_cli_option  # noqa: E402

if __name__ == "__main__":
    register(pop_cli_option("--repo-id", DEFAULT_REPO_ID))
    load_openpi_script("train").main(_config.cli())
