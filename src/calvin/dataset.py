"""Reader for raw CALVIN splits (``task_*/training`` or ``task_*/validation``).

Layout of a split directory::

    episode_0000000.npz ...            one file per 30 Hz control step
    lang_annotations/auto_lang_ann.npy language-annotated segments (start/end step, instruction, embedding)
    lang_annotations/embeddings.npy    (validation only) per-task MiniLM embeddings of the eval instructions
    .hydra/merged_config.yaml          simulator config used by calvin_env.get_env

Every learned model in this repo trains on the language-annotated segments, the standard CALVIN setup.
This module depends on numpy only.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Union

import numpy as np

from .constants import GRIPPER_CAM, STATIC_CAM


@dataclass(frozen=True)
class LangSegment:
    """A language-annotated window of steps ``[start, end]`` (inclusive) in which ``task`` is completed."""

    index: int
    start: int
    end: int
    instruction: str
    task: str
    embedding: Optional[np.ndarray]  # (384,) MiniLM sentence embedding shipped with CALVIN

    def __len__(self) -> int:
        return self.end - self.start + 1


class CalvinSplit:
    """Random access to steps and language segments of one CALVIN split."""

    STEP_KEYS = (STATIC_CAM, GRIPPER_CAM, "robot_obs", "rel_actions")

    def __init__(self, split_dir: Union[str, Path]):
        self.root = Path(split_dir)
        if not self.root.is_dir():
            raise FileNotFoundError(f"CALVIN split directory not found: {self.root}")
        ann_file = self.root / "lang_annotations" / "auto_lang_ann.npy"
        if not ann_file.exists():
            raise FileNotFoundError(f"Missing language annotations: {ann_file}")
        self.segments: List[LangSegment] = self._load_segments(ann_file)

    @staticmethod
    def _load_segments(ann_file: Path) -> List[LangSegment]:
        ann = np.load(ann_file, allow_pickle=True).item()
        ranges = ann["info"]["indx"]
        lang = ann["language"]
        instructions = lang["ann"]
        tasks = lang.get("task", [""] * len(ranges))
        embs = lang.get("emb")
        segments = []
        for i, (start, end) in enumerate(ranges):
            emb = None if embs is None else np.asarray(embs[i], dtype=np.float32).reshape(-1)
            segments.append(
                LangSegment(
                    index=i,
                    start=int(start),
                    end=int(end),
                    instruction=str(instructions[i]),
                    task=str(tasks[i]),
                    embedding=emb,
                )
            )
        return segments

    def step_path(self, step: int) -> Path:
        return self.root / f"episode_{step:07d}.npz"

    def load_step(self, step: int, keys: Sequence[str] = STEP_KEYS) -> Dict[str, np.ndarray]:
        """Loads only the requested arrays of one step (npz members are read lazily)."""
        with np.load(self.step_path(step)) as data:
            return {k: np.asarray(data[k]) for k in keys}

    def load_steps(self, steps: Sequence[int], keys: Sequence[str] = STEP_KEYS) -> Dict[str, np.ndarray]:
        """Loads a list of steps and stacks each key along a new leading axis."""
        per_step = [self.load_step(s, keys) for s in steps]
        return {k: np.stack([d[k] for d in per_step], axis=0) for k in keys}

    def iter_segment(self, seg: LangSegment, keys: Sequence[str] = STEP_KEYS) -> Iterator[Dict[str, np.ndarray]]:
        for step in range(seg.start, seg.end + 1):
            yield self.load_step(step, keys)

    def instruction_embeddings(self) -> Dict[str, np.ndarray]:
        """Maps every instruction string available in this split to its MiniLM embedding."""
        table: Dict[str, np.ndarray] = {}
        for seg in self.segments:
            if seg.embedding is not None:
                table.setdefault(seg.instruction, seg.embedding)
        emb_file = self.root / "lang_annotations" / "embeddings.npy"
        if emb_file.exists():
            for entry in np.load(emb_file, allow_pickle=True).item().values():
                anns = entry["ann"]
                anns = [anns] if isinstance(anns, str) else list(anns)
                emb = np.asarray(entry["emb"], dtype=np.float32).reshape(len(anns), -1)
                for text, e in zip(anns, emb):
                    table.setdefault(str(text), e)
        return table


def create_mock_split(
    target_dir: Union[str, Path],
    num_segments: int = 3,
    segment_len: int = 24,
    static_hw: int = 200,
    gripper_hw: int = 84,
    emb_dim: int = 384,
    seed: int = 0,
) -> Path:
    """Writes a tiny split with the real CALVIN file layout, for tests that must not download data."""
    rng = np.random.default_rng(seed)
    root = Path(target_dir)
    (root / "lang_annotations").mkdir(parents=True, exist_ok=True)
    tasks = ["open_drawer", "turn_on_led", "move_slider_left"]
    texts = ["open the drawer", "turn on the led", "push the sliding door to the left"]
    ranges, anns, task_names, embs = [], [], [], []
    step = 0
    for i in range(num_segments):
        start = step
        for t in range(segment_len):
            np.savez(
                root / f"episode_{step:07d}.npz",
                rgb_static=rng.integers(0, 255, (static_hw, static_hw, 3), dtype=np.uint8),
                rgb_gripper=rng.integers(0, 255, (gripper_hw, gripper_hw, 3), dtype=np.uint8),
                robot_obs=rng.normal(size=15).astype(np.float32),
                rel_actions=np.concatenate(
                    [rng.uniform(-1, 1, 6), [1.0 if t < segment_len // 2 else -1.0]]
                ).astype(np.float32),
            )
            step += 1
        ranges.append((start, step - 1))
        anns.append(texts[i % len(texts)])
        task_names.append(tasks[i % len(tasks)])
        embs.append(rng.normal(size=(1, emb_dim)).astype(np.float32))
    np.save(
        root / "lang_annotations" / "auto_lang_ann.npy",
        {"info": {"indx": ranges}, "language": {"ann": anns, "task": task_names, "emb": np.stack(embs)}},
    )
    return root
