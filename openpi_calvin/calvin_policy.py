"""openpi data transforms for CALVIN (modelled on openpi/policies/libero_policy.py).

Keys must match the LeRobot dataset written by scripts/pi05/convert_calvin_to_lerobot.py (after the repack
transform in config.py) and the request built by src/policies/pi05.py:calvin_obs_to_openpi.
"""

import dataclasses

import einops
import numpy as np
from openpi import transforms
from openpi.models import model as _model

from src.calvin.state import encode_state

CALVIN_ACTION_DIM = 7


def _parse_image(image) -> np.ndarray:
    image = np.asarray(image)
    if np.issubdtype(image.dtype, np.floating):  # LeRobot returns float32 (C, H, W) in [0, 1]
        image = (255 * image).astype(np.uint8)
    if image.shape[0] == 3:
        image = einops.rearrange(image, "c h w -> h w c")
    return image


@dataclasses.dataclass(frozen=True)
class CalvinInputs(transforms.DataTransformFn):
    """Static camera -> base view, gripper camera -> left wrist view, robot_obs (15) -> encoded state (17).

    The dataset and requests carry raw robot_obs. Norm stats are computed after this transform. The current
    configs set discrete_state_input=False, with which pi0.5 ignores the state altogether.
    """

    model_type: _model.ModelType

    def __call__(self, data: dict) -> dict:
        base_image = _parse_image(data["observation/image"])
        wrist_image = _parse_image(data["observation/wrist_image"])
        inputs = {
            "state": encode_state(data["observation/state"]),
            "image": {
                "base_0_rgb": base_image,
                "left_wrist_0_rgb": wrist_image,
                "right_wrist_0_rgb": np.zeros_like(base_image),
            },
            "image_mask": {
                "base_0_rgb": np.True_,
                "left_wrist_0_rgb": np.True_,
                "right_wrist_0_rgb": np.True_ if self.model_type == _model.ModelType.PI0_FAST else np.False_,
            },
        }
        if "actions" in data:
            inputs["actions"] = data["actions"]
        if "prompt" in data:
            inputs["prompt"] = data["prompt"]
        return inputs


@dataclasses.dataclass(frozen=True)
class CalvinOutputs(transforms.DataTransformFn):
    """Drops the padding the model adds beyond CALVIN's 7 action dims."""

    def __call__(self, data: dict) -> dict:
        return {"actions": np.asarray(data["actions"][..., :CALVIN_ACTION_DIM])}
