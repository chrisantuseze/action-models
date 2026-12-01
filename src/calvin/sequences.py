"""Evaluation sequences and initial states for the CALVIN multistep protocol.

The chains are produced by CALVIN's own ``calvin_agent/evaluation/multistep_sequences.py`` so the 1000
evaluation sequences are identical to every published CALVIN number. That module imports ``temp_seed`` from
``calvin_agent.evaluation.utils``, which in turn imports the MCIL model (pytorch-lightning 1.8 / torch 1.13,
unusable on current GPUs). We therefore load the upstream file directly with a minimal stand-in for that
one import, and port the two small helpers below (``get_env_state_for_initial_condition``, ``count_success``)
with a dependency-free FNV-1 hash in place of ``pyhash``. Upstream code: MIT License, (c) 2021 Oier Mees.
"""

import contextlib
import importlib.util
import os
import sys
import types
from collections import Counter
from functools import lru_cache
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .constants import CALVIN_ROOT, NUM_SEQUENCES

_UPSTREAM = CALVIN_ROOT / "calvin_models" / "calvin_agent" / "evaluation" / "multistep_sequences.py"
_MODULE_NAME = "_calvin_multistep_sequences"


@contextlib.contextmanager
def temp_seed(seed: int):
    state = np.random.get_state()
    np.random.seed(seed)
    try:
        yield
    finally:
        np.random.set_state(state)


def fnv1_32(data: bytes) -> int:
    """32-bit FNV-1 hash (identical to ``pyhash.fnv1_32()`` with its default seed)."""
    h = 0x811C9DC5
    for byte in data:
        h = (h * 0x01000193) & 0xFFFFFFFF
        h ^= byte
    return h


def _load_upstream() -> types.ModuleType:
    if _MODULE_NAME in sys.modules:
        return sys.modules[_MODULE_NAME]
    if not _UPSTREAM.exists():
        raise FileNotFoundError(
            f"{_UPSTREAM} not found. Run `git submodule update --init --recursive` to fetch external/calvin."
        )
    shim = types.ModuleType("calvin_agent.evaluation.utils")
    shim.temp_seed = temp_seed
    saved = {k: sys.modules.get(k) for k in ("calvin_agent", "calvin_agent.evaluation", "calvin_agent.evaluation.utils")}
    sys.modules.setdefault("calvin_agent", types.ModuleType("calvin_agent"))
    sys.modules.setdefault("calvin_agent.evaluation", types.ModuleType("calvin_agent.evaluation"))
    sys.modules["calvin_agent.evaluation.utils"] = shim
    try:
        spec = importlib.util.spec_from_file_location(_MODULE_NAME, _UPSTREAM)
        module = importlib.util.module_from_spec(spec)
        sys.modules[_MODULE_NAME] = module  # registered before exec so worker processes can unpickle functions
        spec.loader.exec_module(module)
    finally:
        for name, mod in saved.items():  # never leave stand-ins behind for a real calvin_agent install
            if mod is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = mod
    return module


@lru_cache(maxsize=4)
def get_sequences(
    num_sequences: int = NUM_SEQUENCES, num_workers: Optional[int] = None
) -> Tuple[Tuple[Dict, Tuple[str, ...]], ...]:
    """Returns ``num_sequences`` (initial_condition, 5-subtask chain) pairs, exactly as upstream CALVIN.

    Upstream seeds each initial state independently, so the result does not depend on ``num_workers``
    (default: one per CPU, as upstream; generation takes ~100 s on a single core).
    """
    upstream = _load_upstream()
    seqs = upstream.get_sequences.__wrapped__(num_sequences, num_workers=num_workers or os.cpu_count())
    return tuple((dict(state), tuple(chain)) for state, chain in seqs)


def get_env_state_for_initial_condition(initial_condition: Dict) -> Tuple[np.ndarray, np.ndarray]:
    """Maps a symbolic initial condition to (robot_obs, scene_obs) for ``env.reset``. Port of upstream."""
    robot_obs = np.array(
        [
            0.02586889, -0.2313129, 0.5712808, 3.09045411, -0.02908596, 1.50013585, 0.07999963,
            -1.21779124, 1.03987629, 2.11978254, -2.34205014, -0.87015899, 1.64119093, 0.55344928, 1.0,
        ]
    )
    block_rot_z_range = (np.pi / 2 - np.pi / 8, np.pi / 2 + np.pi / 8)
    block_slider_left = np.array([-2.40851662e-01, 9.24044687e-02, 4.60990009e-01])
    block_slider_right = np.array([7.03416330e-02, 9.24044687e-02, 4.60990009e-01])
    block_table = [
        np.array([5.00000896e-02, -1.20000177e-01, 4.59990009e-01]),
        np.array([2.29995412e-01, -1.19995140e-01, 4.59990010e-01]),
    ]
    # Upstream hashes str(dict.values()) to get a deterministic per-condition seed.
    seed = fnv1_32(str(initial_condition.values()).encode())
    with temp_seed(seed):
        np.random.shuffle(block_table)
        scene_obs = np.zeros(24)
        if initial_condition["slider"] == "left":
            scene_obs[0] = 0.28
        if initial_condition["drawer"] == "open":
            scene_obs[1] = 0.22
        if initial_condition["lightbulb"] == 1:
            scene_obs[3] = 0.088
        scene_obs[4] = initial_condition["lightbulb"]
        scene_obs[5] = initial_condition["led"]
        # red block
        if initial_condition["red_block"] == "slider_right":
            scene_obs[6:9] = block_slider_right
        elif initial_condition["red_block"] == "slider_left":
            scene_obs[6:9] = block_slider_left
        else:
            scene_obs[6:9] = block_table[0]
        scene_obs[11] = np.random.uniform(*block_rot_z_range)
        # blue block
        if initial_condition["blue_block"] == "slider_right":
            scene_obs[12:15] = block_slider_right
        elif initial_condition["blue_block"] == "slider_left":
            scene_obs[12:15] = block_slider_left
        elif initial_condition["red_block"] == "table":
            scene_obs[12:15] = block_table[1]
        else:
            scene_obs[12:15] = block_table[0]
        scene_obs[17] = np.random.uniform(*block_rot_z_range)
        # pink block
        if initial_condition["pink_block"] == "slider_right":
            scene_obs[18:21] = block_slider_right
        elif initial_condition["pink_block"] == "slider_left":
            scene_obs[18:21] = block_slider_left
        else:
            scene_obs[18:21] = block_table[1]
        scene_obs[23] = np.random.uniform(*block_rot_z_range)
    return robot_obs, scene_obs


def count_success(results: Sequence[int]) -> List[float]:
    """Fraction of chains that completed at least i subtasks, for i = 1..5."""
    count = Counter(results)
    n = max(len(results), 1)
    return [sum(count[j] for j in range(i, 6)) / n for i in range(1, 6)]


def average_length(results: Sequence[int]) -> float:
    """CALVIN's headline metric: mean number of consecutively completed subtasks (0-5)."""
    return float(np.mean(results)) if len(results) else 0.0
