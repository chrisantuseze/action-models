"""Training windows for ACWM drawn from language-annotated CALVIN segments."""

from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from torch.utils.data import Dataset

from ..calvin.dataset import CalvinSplit
from ..calvin.state import SIN_COS_PAIRS, encode_state


class CalvinWindowDataset(Dataset):
    """Each item is a window of ``history_len`` steps (plus the following frame as the dynamics target) inside
    one annotated segment. Returned arrays (T = history_len, k = action_chunk):

        <camera>        (T+1, H, W, 3) uint8     frames t0 .. t0+T
        states          (T+1, 17)      float32   encoded robot_obs  t0 .. t0+T
        actions         (T, 7)         float32   rel_actions executed at t0 .. t0+T-1 (dynamics inputs)
        action_targets  (T, k, 7)      float32   a_{t:t+k} for each t (action-head targets)
        action_mask     (T, k)         float32   0 where t+j runs past the segment's end (next task)
        progress        (T,)           float32   (t - start) / (end - start), task progress in [0, 1]
        lang            (384,)         float32   instruction embedding
    """

    def __init__(
        self,
        split_dir: Union[str, Path],
        history_len: int,
        action_chunk: int,
        cameras: Sequence[str] = ("rgb_static", "rgb_gripper"),
        stride: int = 1,
        max_segments: Optional[int] = None,
    ):
        self.split = CalvinSplit(split_dir)
        self.T, self.k, self.cameras = history_len, action_chunk, tuple(cameras)
        segments = self.split.segments[:max_segments] if max_segments else self.split.segments
        missing = [s.index for s in segments if s.embedding is None]
        if missing:
            raise ValueError(f"{len(missing)} segments in {split_dir} have no language embedding")
        self.segments = segments
        self.index: list[Tuple[int, int]] = []
        for i, seg in enumerate(segments):
            for t0 in range(seg.start, seg.end - history_len + 1, stride):  # needs frames t0..t0+T <= end
                self.index.append((i, t0))
        if not self.index:
            raise ValueError(f"No segment in {split_dir} is longer than history_len={history_len}")

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, i: int) -> Dict[str, np.ndarray]:
        seg_i, t0 = self.index[i]
        seg = self.segments[seg_i]
        T, k = self.T, self.k
        frames = self.split.load_steps(range(t0, t0 + T + 1), keys=(*self.cameras, "robot_obs", "rel_actions"))

        # Actions a_{t0} .. a_{t0+T-1+k-1}, truncated at the segment end.
        last = min(seg.end, t0 + T + k - 2)
        acts = frames["rel_actions"][: last - t0 + 1] if last <= t0 + T else np.concatenate(
            [frames["rel_actions"], self.split.load_steps(range(t0 + T + 1, last + 1), keys=("rel_actions",))["rel_actions"]]
        )
        acts = acts.astype(np.float32)
        targets = np.zeros((T, k, acts.shape[-1]), np.float32)
        mask = np.zeros((T, k), np.float32)
        for t in range(T):
            n = min(k, len(acts) - t)
            targets[t, :n] = acts[t : t + n]
            mask[t, :n] = 1.0

        steps = np.arange(t0, t0 + T)
        item = {cam: frames[cam] for cam in self.cameras}
        item.update(
            states=encode_state(frames["robot_obs"]),
            actions=frames["rel_actions"][:T].astype(np.float32),
            action_targets=targets,
            action_mask=mask,
            progress=((steps - seg.start) / max(seg.end - seg.start, 1)).astype(np.float32),
            lang=seg.embedding.astype(np.float32),
        )
        return item


# cos(roll) barely varies (std ~0.003); without a floor, small tilts become huge normalised values.
SIN_COS_MIN_STD = 0.05


def estimate_state_stats(split: CalvinSplit, max_frames: int = 20000, seed: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """Mean / std of the encoded state over (a random subset of) annotated frames."""
    steps = np.unique(np.concatenate([np.arange(s.start, s.end + 1) for s in split.segments]))
    rng = np.random.default_rng(seed)
    if len(steps) > max_frames:
        steps = rng.choice(steps, max_frames, replace=False)
    obs = np.stack([split.load_step(int(s), keys=("robot_obs",))["robot_obs"] for s in steps])
    obs = encode_state(obs).astype(np.float64)
    std = obs.std(0)
    dims = [i for pair in SIN_COS_PAIRS for i in pair]
    std[dims] = np.maximum(std[dims], SIN_COS_MIN_STD)
    return obs.mean(0).astype(np.float32), std.astype(np.float32)


def to_device(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}
