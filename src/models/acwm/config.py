"""Configuration of the Action-Conditioned World-Action Model (ACWM)."""

from dataclasses import asdict, dataclass, field, fields
from typing import Any, Dict, Tuple

from ...calvin.state import STATE_DIM


@dataclass
class ACWMConfig:
    # --- Perception (frozen) -------------------------------------------------------------------------
    encoder: str = "dinov2_vits14"  # see encoders.ENCODERS
    encoder_img_size: int = 224
    latent_grid: int = 4  # patch tokens are average-pooled to grid x grid, plus the CLS token
    cameras: Tuple[str, ...] = ("rgb_static", "rgb_gripper")

    # --- Interfaces ----------------------------------------------------------------------------------
    state_dim: int = STATE_DIM  # encoded robot_obs, see src/calvin/state.py
    action_dim: int = 7  # CALVIN rel_actions (last dim = gripper in {-1, 1})
    lang_dim: int = 384  # CALVIN ships paraphrase-MiniLM-L3-v2 instruction embeddings

    # --- Transformer ---------------------------------------------------------------------------------
    d_model: int = 512
    n_layers: int = 8
    n_heads: int = 8
    dropout: float = 0.1
    history_len: int = 10  # steps per training window == context window at inference
    action_chunk: int = 10  # actions predicted per step by the action head

    # --- Loss weights --------------------------------------------------------------------------------
    loss_weights: Dict[str, float] = field(
        default_factory=lambda: {"latent": 1.0, "state": 1.0, "arm": 1.0, "gripper": 0.1, "progress": 0.1}
    )

    @property
    def tokens_per_camera(self) -> int:
        return 1 + self.latent_grid * self.latent_grid

    @property
    def num_latent_tokens(self) -> int:
        return len(self.cameras) * self.tokens_per_camera

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["cameras"] = list(self.cameras)
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ACWMConfig":
        known = {f.name for f in fields(cls)}
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"Unknown ACWMConfig keys: {sorted(unknown)}")
        d = dict(d)
        if "cameras" in d:
            d["cameras"] = tuple(d["cameras"])
        if "loss_weights" in d:
            d["loss_weights"] = {**cls().loss_weights, **d["loss_weights"]}
        return cls(**d)
