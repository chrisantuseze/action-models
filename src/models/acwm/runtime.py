"""Inference-side bundle for ACWM: frozen encoder + model + language table, saved as one checkpoint."""

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
import torch

from ...calvin.state import STATE_DIM, encode_state
from .config import ACWMConfig
from .encoders import FrozenImageEncoder, encoder_dim
from .model import ACWM


class LanguageTable:
    """Instruction -> MiniLM embedding. Exact lookup first (CALVIN ships embeddings for every training and
    evaluation instruction); unseen strings are embedded with the same sentence-transformers model CALVIN
    used, if that optional package is installed."""

    MODEL_NAME = "sentence-transformers/paraphrase-MiniLM-L3-v2"

    def __init__(self, table: Optional[Dict[str, np.ndarray]] = None):
        self.table: Dict[str, np.ndarray] = {k: np.asarray(v, np.float32) for k, v in (table or {}).items()}
        self._st_model = None

    def update(self, table: Dict[str, np.ndarray]) -> None:
        for k, v in table.items():
            self.table.setdefault(k, np.asarray(v, np.float32))

    def __call__(self, instruction: str) -> np.ndarray:
        if instruction in self.table:
            return self.table[instruction]
        if self._st_model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as e:
                raise KeyError(
                    f"No stored embedding for instruction {instruction!r} and sentence-transformers is not "
                    "installed to compute one."
                ) from e
            self._st_model = SentenceTransformer(self.MODEL_NAME, device="cpu")
        emb = np.asarray(self._st_model.encode([instruction])[0], np.float32)
        self.table[instruction] = emb
        return emb


class ACWMRuntime:
    def __init__(
        self,
        model: ACWM,
        encoder: FrozenImageEncoder,
        language: LanguageTable,
        device: Union[str, torch.device] = "cpu",
    ):
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        self.encoder = encoder.to(self.device)
        self.language = language
        self.cfg = model.cfg

    @classmethod
    def build(cls, cfg: ACWMConfig, device="cpu", pretrained_encoder: bool = True) -> "ACWMRuntime":
        encoder = FrozenImageEncoder(cfg.encoder, cfg.encoder_img_size, cfg.latent_grid, pretrained=pretrained_encoder)
        model = ACWM(cfg, encoder_dim(cfg.encoder))
        return cls(model, encoder, LanguageTable(), device)

    # ---- checkpoints -------------------------------------------------------------------------------
    def save(self, path: Union[str, Path], extra: Optional[Dict[str, Any]] = None) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "config": self.cfg.to_dict(),
                "model": self.model.state_dict(),  # encoder excluded: frozen and rebuilt from its name
                "language": self.language.table,
                "extra": extra or {},
            },
            path,
        )

    @classmethod
    def load(cls, path: Union[str, Path], device="cpu") -> "ACWMRuntime":
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        cfg = ACWMConfig.from_dict(ckpt["config"])
        if cfg.state_dim != STATE_DIM:
            raise ValueError(
                f"{path} was trained with state_dim={cfg.state_dim}, but states are now encoded to {STATE_DIM} dims "
                "(sin/cos roll and yaw); retrain it."
            )
        rt = cls.build(cfg, device=device)
        rt.model.load_state_dict(ckpt["model"])
        rt.language = LanguageTable(ckpt.get("language"))
        return rt

    # ---- perception --------------------------------------------------------------------------------
    @torch.no_grad()
    def encode_images(self, images: Dict[str, Union[np.ndarray, torch.Tensor]]) -> torch.Tensor:
        """images[cam]: (..., H, W, 3) uint8 -> latents (..., N, D) with cameras concatenated in config order."""
        out = []
        for cam in self.cfg.cameras:
            x = torch.as_tensor(images[cam], device=self.device)
            lead = x.shape[:-3]
            z = self.encoder(x.reshape(-1, *x.shape[-3:]))
            out.append(z.view(*lead, *z.shape[1:]))
        return torch.cat(out, dim=-2)

    def encode_obs(self, obs: Dict[str, Any]) -> torch.Tensor:
        """Raw CALVIN observation -> (N, D) latents."""
        return self.encode_images({cam: np.asarray(obs["rgb_obs"][cam]) for cam in self.cfg.cameras})

    def lang_tensor(self, instruction: str, batch: int = 1) -> torch.Tensor:
        emb = torch.as_tensor(self.language(instruction), device=self.device).view(1, -1)
        return emb.expand(batch, -1)


class ObsHistory:
    """Rolling (latent, state, executed action) history of the current subtask, as ACWM consumes it."""

    def __init__(self, runtime: ACWMRuntime):
        self.rt = runtime
        self.reset()

    def reset(self) -> None:
        self.latents: List[torch.Tensor] = []
        self.states: List[torch.Tensor] = []
        self.actions: List[torch.Tensor] = []

    def observe(self, obs: Dict[str, Any]) -> None:
        if len(self.latents) > len(self.actions):
            raise RuntimeError("observe() called twice without record_action() in between")
        T = self.rt.cfg.history_len
        self.latents = (self.latents + [self.rt.encode_obs(obs)])[-T:]
        state = torch.as_tensor(encode_state(obs["robot_obs"]), device=self.rt.device)
        self.states = (self.states + [state])[-T:]
        self.actions = self.actions[-(T - 1):] if T > 1 else []

    def record_action(self, action: np.ndarray) -> None:
        self.actions.append(torch.as_tensor(np.asarray(action, np.float32), device=self.rt.device))

    def tensors(self, batch: int = 1):
        """(latents (B,Th,N,D), states (B,Th,S), past actions (B,Th-1,A)) for the current window."""
        lat = torch.stack(self.latents)[None].expand(batch, -1, -1, -1)
        st = torch.stack(self.states)[None].expand(batch, -1, -1)
        A = self.rt.cfg.action_dim
        past = (
            torch.stack(self.actions[-(len(self.latents) - 1):])
            if len(self.latents) > 1
            else torch.zeros(0, A, device=self.rt.device)
        )
        return lat, st, past[None].expand(batch, -1, -1)

    def window_inputs(self):
        """Inputs for a plain forward pass; the last step's action slot is zero (masked for state read-outs)."""
        lat, st, past = self.tensors(1)
        zero = torch.zeros(1, 1, self.rt.cfg.action_dim, device=self.rt.device)
        return lat, st, torch.cat([past, zero], dim=1)
