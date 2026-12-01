"""Official CALVIN long-horizon evaluation: 1000 chains of 5 language-specified subtasks.

For each chain the scene is reset to the chain's initial condition once; the policy then gets up to
``ep_len`` steps per subtask, and the chain stops at the first failure. Success of a subtask is decided by
CALVIN's task oracle comparing the scene info at the start of the subtask with the current one.
Reported metrics: success rate for completing 1..5 subtasks in a row, and the average chain length.

Results are appended per chain to ``results.jsonl`` so long runs can be resumed.
"""

import json
import logging
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..policies.base import CalvinPolicy
from .constants import EP_LEN, NUM_SEQUENCES, STATIC_CAM, TASKS_CONFIG, VAL_ANNOTATIONS
from .sequences import average_length, count_success, get_env_state_for_initial_condition, get_sequences

logger = logging.getLogger(__name__)


@dataclass
class EvalConfig:
    out_dir: Path
    num_sequences: int = NUM_SEQUENCES
    ep_len: int = EP_LEN
    num_videos: int = 0  # record the static camera for the first N chains
    video_fps: int = 30
    resume: bool = True


@dataclass
class ChainResult:
    index: int
    initial_state: Dict[str, Any]
    chain: List[str]
    completed: int
    steps: List[int] = field(default_factory=list)  # steps used per attempted subtask
    seconds: float = 0.0


def load_task_oracle():
    import hydra
    from omegaconf import OmegaConf

    return hydra.utils.instantiate(OmegaConf.load(TASKS_CONFIG))


def load_val_annotations() -> Dict[str, List[str]]:
    from omegaconf import OmegaConf

    return {k: list(v) for k, v in OmegaConf.to_container(OmegaConf.load(VAL_ANNOTATIONS)).items()}


class MultistepEvaluator:
    def __init__(
        self,
        env,
        policy: CalvinPolicy,
        cfg: EvalConfig,
        task_oracle=None,
        val_annotations: Optional[Dict[str, List[str]]] = None,
        sequences: Optional[Sequence[Tuple[Dict, Sequence[str]]]] = None,
    ):
        self.env = env
        self.policy = policy
        self.cfg = cfg
        self.task_oracle = task_oracle if task_oracle is not None else load_task_oracle()
        self.val_annotations = val_annotations if val_annotations is not None else load_val_annotations()
        self.sequences = list(sequences) if sequences is not None else list(get_sequences(cfg.num_sequences))
        self.cfg.out_dir = Path(self.cfg.out_dir)
        self.cfg.out_dir.mkdir(parents=True, exist_ok=True)
        self.results_path = self.cfg.out_dir / "results.jsonl"

    def _load_previous(self) -> Dict[int, ChainResult]:
        if not (self.cfg.resume and self.results_path.exists()):
            return {}
        done = {}
        for line in self.results_path.read_text().splitlines():
            if line.strip():
                r = ChainResult(**json.loads(line))
                done[r.index] = r
        return done

    def run(self) -> Dict[str, Any]:
        done = self._load_previous()
        if done:
            logger.info("Resuming: %d/%d chains already evaluated", len(done), len(self.sequences))
        results: List[ChainResult] = []
        for i, (initial_state, chain) in enumerate(self.sequences):
            if i in done:
                results.append(done[i])
                continue
            t0 = time.time()
            result = self.evaluate_chain(i, initial_state, list(chain))
            result.seconds = time.time() - t0
            results.append(result)
            with self.results_path.open("a") as f:
                f.write(json.dumps(asdict(result)) + "\n")
            completed = [r.completed for r in results]
            sr = count_success(completed)
            logger.info(
                "chain %d/%d: %d/5 | avg len %.3f | SR %s",
                i + 1,
                len(self.sequences),
                result.completed,
                average_length(completed),
                " ".join(f"{s * 100:.1f}" for s in sr),
            )
        summary = summarize(results)
        (self.cfg.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
        return summary

    def evaluate_chain(self, index: int, initial_state: Dict, chain: List[str]) -> ChainResult:
        robot_obs, scene_obs = get_env_state_for_initial_condition(initial_state)
        self.env.reset(robot_obs=robot_obs, scene_obs=scene_obs)
        result = ChainResult(index=index, initial_state=dict(initial_state), chain=chain, completed=0)
        frames: Optional[List[np.ndarray]] = [] if index < self.cfg.num_videos else None
        for subtask in chain:
            success, steps = self.rollout(subtask, frames)
            result.steps.append(steps)
            if not success:
                break
            result.completed += 1
        if frames:
            self._save_video(frames, f"chain_{index:04d}_{result.completed}of5.mp4")
        return result

    def rollout(self, subtask: str, frames: Optional[List[np.ndarray]] = None) -> Tuple[bool, int]:
        instruction = self.val_annotations[subtask][0]
        obs = self.env.get_obs()
        start_info = self.env.get_info()
        self.policy.reset()
        for step in range(1, self.cfg.ep_len + 1):
            action = self.policy.step(obs, instruction)
            obs, info = self.env.step(action)
            if frames is not None:
                frames.append(np.asarray(obs["rgb_obs"][STATIC_CAM]))
            if subtask in self.task_oracle.get_task_info_for_set(start_info, info, {subtask}):
                return True, step
        return False, self.cfg.ep_len

    def _save_video(self, frames: List[np.ndarray], name: str) -> None:
        import imageio.v2 as imageio

        path = self.cfg.out_dir / "videos" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(path, frames, fps=self.cfg.video_fps)


def summarize(results: Sequence[ChainResult]) -> Dict[str, Any]:
    completed = [r.completed for r in results]
    per_task: Dict[str, Dict[str, int]] = {}
    for r in results:
        attempted = r.chain[: min(r.completed + 1, len(r.chain))]
        for j, task in enumerate(attempted):
            stats = per_task.setdefault(task, {"attempted": 0, "succeeded": 0})
            stats["attempted"] += 1
            stats["succeeded"] += int(j < r.completed)
    return {
        "num_chains": len(results),
        "avg_len": average_length(completed),
        "success_rate_by_length": {str(i + 1): s for i, s in enumerate(count_success(completed))},
        "per_task": {
            t: {**s, "success_rate": s["succeeded"] / s["attempted"]} for t, s in sorted(per_task.items())
        },
    }
