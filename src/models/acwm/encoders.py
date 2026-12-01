"""Frozen image encoders that map camera frames to a small set of latent tokens.

The world model both *consumes* and *predicts* these latents, so imagined frames can be fed back in for
multi-step rollouts. Tokens are the encoder's CLS token plus patch tokens average-pooled to a coarse grid,
each layer-normalised (no affine) so targets have a fixed scale regardless of the backbone.
"""

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

# name -> (timm model id, embedding dim)
ENCODERS: Dict[str, tuple] = {
    "dinov2_vits14": ("vit_small_patch14_dinov2.lvd142m", 384),
    "dinov2_vitb14": ("vit_base_patch14_dinov2.lvd142m", 768),
    "mae_vitb16": ("vit_base_patch16_224.mae", 768),  # GR-1's visual backbone
    "tiny_cnn": (None, 64),  # random, untrained; for tests only
}


def encoder_dim(name: str) -> int:
    if name not in ENCODERS:
        raise ValueError(f"Unknown encoder '{name}'. Options: {sorted(ENCODERS)}")
    return ENCODERS[name][1]


class _TinyCNN(nn.Module):
    """Deterministic stand-in backbone returning (B, 1 + h*w, D) tokens, so tests need no downloads."""

    num_prefix_tokens = 1

    def __init__(self, dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 5, stride=4, padding=2), nn.GELU(), nn.Conv2d(32, dim, 3, stride=2, padding=1)
        )

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        f = self.net(x)  # (B, D, h, w)
        tokens = f.flatten(2).transpose(1, 2)
        return torch.cat([tokens.mean(1, keepdim=True), tokens], dim=1)


class FrozenImageEncoder(nn.Module):
    """uint8 images (B, H, W, 3) -> latent tokens (B, 1 + grid*grid, D)."""

    def __init__(self, name: str, img_size: int = 224, grid: int = 4, pretrained: bool = True):
        super().__init__()
        timm_id, self.dim = ENCODERS[name] if name in ENCODERS else (None, None)
        if self.dim is None:
            raise ValueError(f"Unknown encoder '{name}'. Options: {sorted(ENCODERS)}")
        self.name, self.img_size, self.grid = name, img_size, grid
        if timm_id is None:
            torch.manual_seed(0)
            self.backbone = _TinyCNN(self.dim)
            mean, std = (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)
        else:
            import timm

            self.backbone = timm.create_model(timm_id, pretrained=pretrained, num_classes=0, img_size=img_size)
            cfg = self.backbone.pretrained_cfg
            mean, std = cfg["mean"], cfg["std"]
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1), persistent=False)
        self.requires_grad_(False)
        self.eval()

    def train(self, mode: bool = True):  # always frozen
        return super().train(False)

    @torch.no_grad()
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        if images.dtype != torch.uint8 or images.shape[-1] != 3:
            raise ValueError(f"Expected uint8 (B, H, W, 3) images, got {images.dtype} {tuple(images.shape)}")
        x = images.permute(0, 3, 1, 2).float().div_(255.0)
        x = F.interpolate(x, size=(self.img_size, self.img_size), mode="bilinear", antialias=True, align_corners=False)
        x = (x - self.mean) / self.std
        tokens = self.backbone.forward_features(x)  # (B, prefix + N, D)
        n_prefix = getattr(self.backbone, "num_prefix_tokens", 1)
        cls, patches = tokens[:, 0], tokens[:, n_prefix:]
        side = int(round(patches.shape[1] ** 0.5))
        if side * side != patches.shape[1]:
            raise RuntimeError(f"Non-square patch grid ({patches.shape[1]} tokens)")
        grid = patches.transpose(1, 2).reshape(patches.shape[0], self.dim, side, side)
        pooled = F.adaptive_avg_pool2d(grid.float(), self.grid).flatten(2).transpose(1, 2)
        out = torch.cat([cls.float().unsqueeze(1), pooled], dim=1)
        return F.layer_norm(out, (self.dim,))
