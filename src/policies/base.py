"""The single interface every closed-loop CALVIN policy implements."""

from typing import Any, Dict, Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class CalvinPolicy(Protocol):
    """A language-conditioned controller for one CALVIN subtask at a time.

    ``reset`` is called at the start of every subtask (the official protocol resets agent state, not the
    scene, between the 5 chained subtasks). ``step`` receives the raw simulator observation and returns a
    7-d relative action ``[dx, dy, dz, droll, dpitch, dyaw, gripper]`` in the dataset's ``rel_actions`` scale.
    """

    def reset(self) -> None: ...

    def step(self, obs: Dict[str, Any], instruction: str) -> np.ndarray: ...
