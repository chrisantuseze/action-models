"""
Unit and integration tests for the action_models testbed.
"""

import unittest
import numpy as np
from src.data.synthetic_generator import generate_synthetic_dataset
from src.models.vla.pi05_policy import Pi05Policy
from src.models.wam.gr1_wam import GR1WorldActionModel
from src.models.synergy.imagination_ranker import ImaginationRanker


class TestActionModelsPipeline(unittest.TestCase):

    def setUp(self):
        self.dataset = generate_synthetic_dataset(
            num_episodes=2,
            episode_length=15,
            image_shape=(32, 32, 3),
            action_dim=7,
            action_chunk_size=8,
        )
        self.vla = Pi05Policy(action_dim=7, chunk_size=8)
        self.wam = GR1WorldActionModel(action_dim=7)
        self.ranker = ImaginationRanker(
            vla_policy=self.vla,
            world_model=self.wam,
            num_candidates=3,
        )

    def test_unified_dataset_shapes(self):
        sample = self.dataset[0]
        self.assertIn("vla", sample)
        self.assertIn("wam", sample)

        # Check VLA shapes
        vla = sample["vla"]
        self.assertEqual(vla["observations"].shape, (2, 32, 32, 3))
        self.assertEqual(vla["action_chunk"].shape, (8, 7))
        self.assertIsInstance(vla["instruction"], str)

        # Check WAM shapes
        wam = sample["wam"]
        self.assertEqual(wam["current_obs"].shape, (32, 32, 3))
        self.assertEqual(wam["target_next_obs"].shape, (32, 32, 3))
        self.assertEqual(wam["current_action"].shape, (7,))

    def test_vla_candidate_sampling(self):
        obs = np.zeros((32, 32, 3), dtype=np.uint8)
        candidates = self.vla.sample_action_chunks(obs, "test task", num_candidates=4)
        self.assertEqual(len(candidates), 4)
        for cand in candidates:
            self.assertEqual(cand.shape, (8, 7))

    def test_wam_future_prediction(self):
        obs = np.zeros((32, 32, 3), dtype=np.uint8)
        action_chunk = np.zeros((8, 7), dtype=np.float32)
        next_obs = self.wam.predict_future_state(obs, action_chunk, "test task")
        self.assertEqual(next_obs.shape, (32, 32, 3))

    def test_imagination_ranking(self):
        current_obs = np.zeros((32, 32, 3), dtype=np.uint8)
        goal_obs = np.ones((32, 32, 3), dtype=np.uint8) * 100
        best_chunk, diag = self.ranker.select_action_chunk(
            current_obs=current_obs,
            instruction="test task",
            goal_obs=goal_obs,
        )
        self.assertEqual(best_chunk.shape, (8, 7))
        self.assertEqual(len(diag["scores"]), 3)
        self.assertIn(diag["best_candidate_idx"], [0, 1, 2])


if __name__ == "__main__":
    unittest.main()
