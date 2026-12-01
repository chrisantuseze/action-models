"""ACWM training loop (single GPU, bf16 autocast, frozen image encoder run on the fly)."""

import json
import logging
import math
import time
from pathlib import Path
from typing import Any, Dict, Iterator

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..calvin.dataset import CalvinSplit
from ..models.acwm.config import ACWMConfig
from ..models.acwm.runtime import ACWMRuntime
from .acwm_data import CalvinWindowDataset, estimate_state_stats, to_device

logger = logging.getLogger(__name__)

DEFAULT_TRAIN = {
    "batch_size": 16,
    "lr": 3e-4,
    "weight_decay": 0.05,
    "warmup_steps": 500,
    "max_steps": 50_000,
    "grad_clip": 1.0,
    "amp": "bf16",  # bf16 | none
    "log_every": 50,
    "val_every": 1000,
    "val_batches": 20,
    "save_every": 2000,
    "seed": 0,
    "device": "cuda",
    "out_dir": "outputs/acwm/run",
    "pretrained_encoder": True,
}
DEFAULT_DATA = {"train_dir": None, "val_dir": None, "num_workers": 4, "stride": 1, "max_segments": None}


def _infinite(loader: DataLoader) -> Iterator[Dict[str, torch.Tensor]]:
    while True:
        yield from loader


def _lr_at(step: int, cfg: Dict[str, Any]) -> float:
    if step < cfg["warmup_steps"]:
        return cfg["lr"] * (step + 1) / cfg["warmup_steps"]
    progress = (step - cfg["warmup_steps"]) / max(cfg["max_steps"] - cfg["warmup_steps"], 1)
    return cfg["lr"] * 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))


def _model_batch(rt: ACWMRuntime, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Replaces raw frames by encoder latents (B, T+1, N, D)."""
    out = {k: v for k, v in batch.items() if k not in rt.cfg.cameras}
    out["latents"] = rt.encode_images({cam: batch[cam] for cam in rt.cfg.cameras})
    return out


@torch.no_grad()
def evaluate(rt: ACWMRuntime, loader: DataLoader, max_batches: int, amp_dtype) -> Dict[str, float]:
    rt.model.eval()
    sums: Dict[str, float] = {}
    n = 0
    for i, batch in enumerate(loader):
        if i >= max_batches:
            break
        batch = to_device(batch, rt.device)
        with torch.autocast(rt.device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            losses = rt.model.loss(_model_batch(rt, batch))
        for k, v in losses.items():
            sums[k] = sums.get(k, 0.0) + float(v)
        n += 1
    rt.model.train()
    return {k: v / max(n, 1) for k, v in sums.items()}


def train(config: Dict[str, Any]) -> Path:
    data_cfg = {**DEFAULT_DATA, **config.get("data", {})}
    train_cfg = {**DEFAULT_TRAIN, **config.get("train", {})}
    model_cfg = ACWMConfig.from_dict(config.get("model", {}))
    if not data_cfg["train_dir"]:
        raise ValueError("data.train_dir is required")

    torch.manual_seed(train_cfg["seed"])
    np.random.seed(train_cfg["seed"])
    device = torch.device(train_cfg["device"] if torch.cuda.is_available() or train_cfg["device"] == "cpu" else "cpu")
    amp_dtype = torch.bfloat16 if train_cfg["amp"] == "bf16" and device.type == "cuda" else None
    out_dir = Path(train_cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(
        json.dumps({"data": data_cfg, "train": train_cfg, "model": model_cfg.to_dict()}, indent=2)
    )

    def make_ds(split_dir):
        return CalvinWindowDataset(
            split_dir, model_cfg.history_len, model_cfg.action_chunk, model_cfg.cameras,
            stride=data_cfg["stride"], max_segments=data_cfg["max_segments"],
        )

    train_ds = make_ds(data_cfg["train_dir"])
    loader_kw = dict(
        batch_size=train_cfg["batch_size"],
        num_workers=data_cfg["num_workers"],
        pin_memory=device.type == "cuda",
        persistent_workers=data_cfg["num_workers"] > 0,
    )
    train_loader = DataLoader(train_ds, shuffle=True, drop_last=len(train_ds) >= train_cfg["batch_size"], **loader_kw)
    val_loader = None
    if data_cfg["val_dir"]:
        val_loader = DataLoader(make_ds(data_cfg["val_dir"]), shuffle=True, **loader_kw)

    rt = ACWMRuntime.build(model_cfg, device=device, pretrained_encoder=train_cfg["pretrained_encoder"])
    mean, std = estimate_state_stats(train_ds.split)
    rt.model.set_state_stats(torch.from_numpy(mean), torch.from_numpy(std))
    rt.language.update(train_ds.split.instruction_embeddings())
    if data_cfg["val_dir"]:
        rt.language.update(CalvinSplit(data_cfg["val_dir"]).instruction_embeddings())
    rt.model.train()

    n_params = sum(p.numel() for p in rt.model.parameters() if p.requires_grad)
    logger.info("ACWM: %.1fM trainable params, %d train windows, device %s", n_params / 1e6, len(train_ds), device)

    decay = [p for n, p in rt.model.named_parameters() if p.ndim >= 2]
    no_decay = [p for n, p in rt.model.named_parameters() if p.ndim < 2]
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": train_cfg["weight_decay"]}, {"params": no_decay, "weight_decay": 0.0}],
        lr=train_cfg["lr"], betas=(0.9, 0.95),
    )

    metrics_f = (out_dir / "metrics.jsonl").open("a")
    batches = _infinite(train_loader)
    t_last = time.time()
    for step in range(train_cfg["max_steps"]):
        for g in opt.param_groups:
            g["lr"] = _lr_at(step, train_cfg)
        batch = to_device(next(batches), device)
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            losses = rt.model.loss(_model_batch(rt, batch))
        opt.zero_grad(set_to_none=True)
        losses["total"].backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(rt.model.parameters(), train_cfg["grad_clip"])
        opt.step()

        is_last = step + 1 == train_cfg["max_steps"]
        if (step + 1) % train_cfg["log_every"] == 0 or is_last:
            rec = {"step": step + 1, "lr": opt.param_groups[0]["lr"], "grad_norm": float(grad_norm)}
            rec.update({f"train/{k}": float(v.detach()) for k, v in losses.items()})
            rec["sec_per_step"] = (time.time() - t_last) / train_cfg["log_every"]
            t_last = time.time()
            metrics_f.write(json.dumps(rec) + "\n")
            metrics_f.flush()
            logger.info("step %d | loss %.4f | %s", step + 1, rec["train/total"],
                        " ".join(f"{k}={float(v.detach()):.4f}" for k, v in losses.items() if k != "total"))
        if val_loader is not None and ((step + 1) % train_cfg["val_every"] == 0 or is_last):
            val = evaluate(rt, val_loader, train_cfg["val_batches"], amp_dtype)
            metrics_f.write(json.dumps({"step": step + 1, **{f"val/{k}": v for k, v in val.items()}}) + "\n")
            metrics_f.flush()
            logger.info("step %d | val loss %.4f", step + 1, val["total"])
        if (step + 1) % train_cfg["save_every"] == 0 or is_last:
            rt.save(out_dir / "last.pt", extra={"step": step + 1})
    metrics_f.close()
    return out_dir / "last.pt"
