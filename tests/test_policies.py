"""Closed-loop policies: pi0.5 client, ACWM policy, and the synergy re-ranker (with fake pi0.5 servers)."""

import unittest

import numpy as np
import torch

from src.calvin.env import postprocess_action
from src.models.acwm import ACWMConfig, ACWMRuntime
from src.policies.acwm_policy import ACWMPolicy
from src.policies.base import CalvinPolicy
from src.policies.pi05 import Pi05Policy, calvin_obs_to_openpi
from src.policies.synergy import SynergyConfig, SynergyPolicy

TINY = dict(encoder="tiny_cnn", latent_grid=2, d_model=32, n_layers=2, n_heads=2, dropout=0.0, history_len=4, action_chunk=3)


def _obs(seed=0):
    rng = np.random.default_rng(seed)
    return {
        "rgb_obs": {"rgb_static": rng.integers(0, 255, (200, 200, 3), dtype=np.uint8),
                    "rgb_gripper": rng.integers(0, 255, (84, 84, 3), dtype=np.uint8)},
        "robot_obs": rng.normal(size=15),
    }


def _runtime():
    torch.manual_seed(0)
    rt = ACWMRuntime.build(ACWMConfig(**TINY), device="cpu", pretrained_encoder=False)
    rt.language.update({"open the drawer": np.ones(384, np.float32)})
    return rt


class FakeServer:
    """Mimics scripts/pi05/serve.py (supports_candidates=True) or a stock openpi server."""

    def __init__(self, horizon=10, supports_candidates=True):
        self.horizon, self.supports, self.requests = horizon, supports_candidates, []
        self.rng = np.random.default_rng(0)

    def infer(self, obs):
        self.requests.append(obs)
        k = obs.get("num_candidates")
        if k is not None and self.supports:
            return {"actions": self.rng.uniform(-1, 1, (k, self.horizon, 7)).astype(np.float32)}
        return {"actions": self.rng.uniform(-1, 1, (self.horizon, 7)).astype(np.float32)}


class TestPi05Client(unittest.TestCase):
    def test_request_format(self):
        req = calvin_obs_to_openpi(_obs(), "open the drawer")
        self.assertEqual(set(req), {"observation/image", "observation/wrist_image", "observation/state", "prompt"})
        self.assertEqual(req["observation/image"].shape, (200, 200, 3))
        self.assertEqual(req["observation/state"].dtype, np.float32)

    def test_chunk_queue(self):
        server = FakeServer()
        pol = Pi05Policy(client=server, replan_steps=4)
        self.assertIsInstance(pol, CalvinPolicy)
        for _ in range(9):
            a = pol.step(_obs(), "open the drawer")
            self.assertEqual(a.shape, (7,))
        self.assertEqual(len(server.requests), 3)  # steps 0, 4, 8
        pol.reset()
        pol.step(_obs(), "x")
        self.assertEqual(len(server.requests), 4)

    def test_candidates_both_server_kinds(self):
        for supports, n_requests in ((True, 1), (False, 3)):
            server = FakeServer(supports_candidates=supports)
            c = Pi05Policy(client=server).sample_candidates(_obs(), "x", 3)
            self.assertEqual(c.shape, (3, 10, 7))
            self.assertEqual(len(server.requests), n_requests)


class TestACWMPolicy(unittest.TestCase):
    def test_runs_and_replans(self):
        rt = _runtime()
        pol = ACWMPolicy(rt, replan_steps=2)
        for t in range(7):  # longer than history_len: window slides
            a = pol.step(_obs(t), "open the drawer")
            self.assertEqual(a.shape, (7,))
            self.assertIn(a[-1], (-1.0, 1.0))
            self.assertTrue(np.all(np.abs(a[:6]) <= 1.0))
        self.assertEqual(len(pol.history.latents), rt.cfg.history_len)
        self.assertEqual(len(pol.history.actions), rt.cfg.history_len)
        pol.reset()
        self.assertEqual(len(pol.history.latents), 0)


class TestSynergy(unittest.TestCase):
    def test_executes_best_scored_candidate(self):
        rt = _runtime()
        server = FakeServer()
        pol = SynergyPolicy(Pi05Policy(client=server), rt, SynergyConfig(num_candidates=4, horizon=5, replan_steps=3))
        actions = [pol.step(_obs(t), "open the drawer") for t in range(6)]
        self.assertEqual(len(pol.decisions), 2)
        self.assertEqual(len(server.requests), 2)
        d = pol.decisions[0]
        self.assertEqual(d.chosen, int(np.argmax(d.scores)))
        self.assertEqual(len(d.scores), 4)
        # The executed actions are the chosen candidate (gripper binarised, arm clipped).
        first_cands = SynergyPolicy._binarize_gripper(np.asarray(server_first_response(server)))
        np.testing.assert_allclose(np.stack(actions[:3]), first_cands[d.chosen, :3])

    def test_rejects_bad_config(self):
        with self.assertRaises(ValueError):
            SynergyPolicy(Pi05Policy(client=FakeServer()), _runtime(), SynergyConfig(horizon=3, replan_steps=5))


def server_first_response(server):
    """Replays the fake server's RNG to recover the first candidate batch it returned."""
    rng = np.random.default_rng(0)
    k = server.requests[0]["num_candidates"]
    return rng.uniform(-1, 1, (k, server.horizon, 7)).astype(np.float32)


class TestEnvActions(unittest.TestCase):
    def test_postprocess(self):
        a = np.array([2.0, -3.0, 0.5, 0, 0, 0, 0.2])
        out = postprocess_action(a)
        np.testing.assert_allclose(out, [1.0, -1.0, 0.5, 0, 0, 0, 1.0])
        self.assertEqual(a[0], 2.0)  # caller's array untouched
        with self.assertRaises(ValueError):
            postprocess_action(np.zeros(6))
        with self.assertRaises(ValueError):
            postprocess_action(np.array([np.nan] * 7))


if __name__ == "__main__":
    unittest.main()
