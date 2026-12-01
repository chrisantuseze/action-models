"""CALVIN benchmark pipeline: raw dataset reader, simulator wrapper, and the official multistep evaluation.

Only `constants`, `dataset`, and `sequences` are imported eagerly; they depend on numpy alone so that other
environments (e.g. openpi's uv env for LeRobot conversion) can use them. `env` and `evaluate` need the
CALVIN simulator (`calvin_env`, pybullet) and are imported explicitly by callers.
"""

from .constants import ACTION_DIM, EP_LEN, NUM_SEQUENCES, ROBOT_OBS_DIM
from .dataset import CalvinSplit, LangSegment

__all__ = ["ACTION_DIM", "EP_LEN", "NUM_SEQUENCES", "ROBOT_OBS_DIM", "CalvinSplit", "LangSegment"]
