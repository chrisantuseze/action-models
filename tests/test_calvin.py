"""CALVIN data reader, evaluation sequences (parity with upstream), and the multistep evaluator."""

import ast
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.calvin.constants import CALVIN_ROOT
from src.calvin.dataset import CalvinSplit, create_mock_split
from src.calvin.evaluate import EvalConfig, MultistepEvaluator, summarize, ChainResult
from src.calvin.state import STATE_DIM
from src.calvin.sequences import (
    count_success,
    fnv1_32,
    get_env_state_for_initial_condition,
    get_sequences,
    temp_seed,
)
from src.training.acwm_data import CalvinWindowDataset

DEBUG_SPLIT = Path(__file__).resolve().parents[1] / "data" / "calvin" / "calvin_debug_dataset" / "training"


class TestCalvinSplit(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = create_mock_split(self.tmp.name, num_segments=3, segment_len=24)

    def tearDown(self):
        self.tmp.cleanup()

    def test_segments_and_steps(self):
        split = CalvinSplit(self.root)
        self.assertEqual(len(split.segments), 3)
        seg = split.segments[1]
        self.assertEqual((seg.start, seg.end, len(seg)), (24, 47, 24))
        step = split.load_step(seg.start)
        self.assertEqual(step["rgb_static"].shape, (200, 200, 3))
        self.assertEqual(step["rgb_gripper"].shape, (84, 84, 3))
        self.assertEqual(step["rel_actions"].shape, (7,))
        self.assertIn("open the drawer", split.instruction_embeddings())

    def test_window_dataset(self):
        ds = CalvinWindowDataset(self.root, history_len=6, action_chunk=4)
        self.assertEqual(len(ds), 3 * (24 - 6))
        item = ds[len(ds) // 3 - 1]  # last window of the first segment: t0 = 17, frames 17..23
        self.assertEqual(item["rgb_static"].shape, (7, 200, 200, 3))
        self.assertEqual(item["states"].shape, (7, STATE_DIM))
        self.assertEqual(item["actions"].shape, (6, 7))
        self.assertEqual(item["action_targets"].shape, (6, 4, 7))
        # t = 5 is step 22: only a_22, a_23 lie inside the segment (end = 23)
        np.testing.assert_array_equal(item["action_mask"][5], [1, 1, 0, 0])
        np.testing.assert_array_equal(item["action_mask"][0], [1, 1, 1, 1])
        split = CalvinSplit(self.root)
        np.testing.assert_allclose(item["action_targets"][1, 0], split.load_step(18)["rel_actions"])
        np.testing.assert_allclose(item["actions"], item["action_targets"][:, 0])
        self.assertAlmostEqual(float(item["progress"][0]), 17 / 23)

    @unittest.skipUnless(DEBUG_SPLIT.exists(), "CALVIN debug dataset not downloaded")
    def test_real_debug_split(self):
        split = CalvinSplit(DEBUG_SPLIT)
        self.assertGreater(len(split.segments), 0)
        seg = split.segments[0]
        self.assertEqual(seg.embedding.shape, (384,))
        step = split.load_step(seg.start)
        self.assertEqual(step["robot_obs"].shape, (15,))
        self.assertTrue(set(np.unique(step["rel_actions"][-1])) <= {-1.0, 1.0})
        ds = CalvinWindowDataset(DEBUG_SPLIT, history_len=10, action_chunk=10)
        self.assertEqual(ds[0]["action_targets"].shape, (10, 10, 7))


def _upstream_initial_state_fn(hasher):
    """Executes upstream get_env_state_for_initial_condition source with the given hasher, for parity."""
    src = (CALVIN_ROOT / "calvin_models" / "calvin_agent" / "evaluation" / "utils.py").read_text()
    fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "get_env_state_for_initial_condition")
    ns = {"np": np, "pi": np.pi, "temp_seed": temp_seed, "hasher": hasher}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "upstream_utils", "exec"), ns)
    return ns["get_env_state_for_initial_condition"]


class TestSequences(unittest.TestCase):
    def test_fnv1_32_vectors(self):
        self.assertEqual(fnv1_32(b""), 0x811C9DC5)
        self.assertEqual(fnv1_32(b"a"), 0x050C5D7E)
        self.assertEqual(fnv1_32(b"foobar"), 0x31F0B262)

    def test_sequences_match_protocol(self):
        seqs = get_sequences(1000)
        self.assertEqual(len(seqs), 1000)
        self.assertTrue(all(len(chain) == 5 and len(set(chain)) == 5 for _, chain in seqs))
        self.assertEqual(len(set(seqs[0][0])), 8)  # led, lightbulb, slider, drawer, 3 blocks, grasped

    def test_initial_state_matches_upstream(self):
        upstream = _upstream_initial_state_fn(lambda s: fnv1_32(s.encode()))
        for state, _ in get_sequences(1000)[:50]:
            r1, s1 = get_env_state_for_initial_condition(state)
            r2, s2 = upstream(state)
            np.testing.assert_array_equal(r1, r2)
            np.testing.assert_array_equal(s1, s2)

    def test_count_success(self):
        np.testing.assert_allclose(count_success([0, 1, 5, 3]), [0.75, 0.5, 0.5, 0.25, 0.25])


class _FakeEnv:
    """Subtask k of a chain succeeds after `succeed_after[k]` steps."""

    def __init__(self, succeed_after):
        self.succeed_after = succeed_after
        self.resets = 0

    def reset(self, robot_obs=None, scene_obs=None):
        self.resets += 1
        self.t = 0

    def _obs(self):
        return {"rgb_obs": {"rgb_static": np.zeros((4, 4, 3), np.uint8)}, "robot_obs": np.zeros(15)}

    def get_obs(self):
        return self._obs()

    def get_info(self):
        self.t = 0
        return {"t": 0}

    def step(self, action):
        self.t += 1
        return self._obs(), {"t": self.t}


class _FakeOracle:
    def __init__(self, env, subtask_budget):
        self.env, self.budget = env, subtask_budget

    def get_task_info_for_set(self, start_info, info, tasks):
        task = next(iter(tasks))
        return {task} if info["t"] >= self.budget[task] else set()


class _CountingPolicy:
    def __init__(self):
        self.resets = 0
        self.steps = 0

    def reset(self):
        self.resets += 1

    def step(self, obs, instruction):
        self.steps += 1
        return np.zeros(7)


class TestEvaluator(unittest.TestCase):
    def test_chain_stops_at_first_failure_and_resumes(self):
        chain = ("a", "b", "c", "d", "e")
        budget = {"a": 3, "b": 5, "c": 100, "d": 1, "e": 1}  # c exceeds ep_len -> chain length 2
        with tempfile.TemporaryDirectory() as tmp:
            env, policy = _FakeEnv(None), _CountingPolicy()
            cfg = EvalConfig(out_dir=Path(tmp), num_sequences=2, ep_len=10)
            ev = MultistepEvaluator(
                env, policy, cfg, task_oracle=_FakeOracle(env, budget),
                val_annotations={k: [f"do {k}"] for k in chain},
                sequences=[({"slider": "left", "drawer": "open", "lightbulb": 0, "led": 0, "red_block": "table",
                             "blue_block": "slider_right", "pink_block": "slider_left", "grasped": 0}, chain)] * 2,
            )
            summary = ev.run()
            self.assertEqual(summary["avg_len"], 2.0)
            self.assertEqual(policy.resets, 2 * 3)  # a, b, c attempted per chain
            self.assertEqual(policy.steps, 2 * (3 + 5 + 10))
            self.assertEqual(summary["per_task"]["c"], {"attempted": 2, "succeeded": 0, "success_rate": 0.0})
            # Resume: nothing re-run
            policy2 = _CountingPolicy()
            ev2 = MultistepEvaluator(env, policy2, cfg, task_oracle=_FakeOracle(env, budget),
                                     val_annotations=ev.val_annotations, sequences=ev.sequences)
            self.assertEqual(ev2.run()["avg_len"], 2.0)
            self.assertEqual(policy2.steps, 0)
            self.assertEqual(len((Path(tmp) / "results.jsonl").read_text().splitlines()), 2)
            self.assertIn("avg_len", json.loads((Path(tmp) / "summary.json").read_text()))

    def test_summarize_per_task(self):
        res = [ChainResult(0, {}, ["a", "b", "c", "d", "e"], completed=5), ChainResult(1, {}, ["b", "a", "c", "d", "e"], 0)]
        s = summarize(res)
        self.assertEqual(s["per_task"]["b"], {"attempted": 2, "succeeded": 1, "success_rate": 0.5})
        self.assertEqual(s["success_rate_by_length"]["5"], 0.5)


if __name__ == "__main__":
    unittest.main()
