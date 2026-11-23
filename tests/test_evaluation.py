"""
Unit tests for the CALVIN environment wrapper and BenchmarkRunner.
"""

import unittest
import numpy as np
from src.envs.calvin_env import CalvinEnvWrapper
from src.evaluators.benchmark_runner import BenchmarkRunner
from src.models.vla.pi05_policy import Pi05Policy
from src.models.wam.gr1_wam import GR1WorldActionModel
from src.models.synergy.imagination_ranker import ImaginationRanker


class TestEvaluationHarness(unittest.TestCase):

    def setUp(self):
        self.env = CalvinEnvWrapper(img_shape=(32, 32), max_episode_steps=10)
        self.runner = BenchmarkRunner(self.env)
        self.vla = Pi05Policy(action_dim=7, chunk_size=4)
        self.wam = GR1WorldActionModel(action_dim=7)
        self.synergy = ImaginationRanker(self.vla, self.wam, num_candidates=2)

    def test_env_reset_and_step(self):
        obs = self.env.reset()
        self.assertIn("rgb_obs", obs)
        self.assertEqual(obs["rgb_obs"]["rgb_static"].shape, (32, 32, 3))
        self.assertEqual(obs["rgb_obs"]["rgb_gripper"].shape, (32, 32, 3))
        self.assertEqual(obs["robot_obs"].shape, (15,))

        action = np.zeros(7, dtype=np.float32)
        next_obs, reward, done, info = self.env.step(action)
        self.assertIn("success", info)
        self.assertIsInstance(done, bool)

    def test_vla_rollout(self):
        res = self.runner.evaluate_policy(self.vla, policy_name="pi05_test", num_episodes=2)
        self.assertEqual(res["num_episodes"], 2)
        self.assertIn("success_rate", res)
        self.assertIn("mean_episode_length", res)

    def test_wam_rollout(self):
        res = self.runner.evaluate_policy(self.wam, policy_name="gr1_test", num_episodes=2)
        self.assertEqual(res["num_episodes"], 2)
        self.assertIn("success_rate", res)

    def test_synergy_rollout(self):
        res = self.runner.evaluate_policy(self.synergy, policy_name="synergy_test", num_episodes=2)
        self.assertEqual(res["num_episodes"], 2)
        self.assertIn("success_rate", res)


if __name__ == "__main__":
    unittest.main()
