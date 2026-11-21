"""
Unit tests for CALVIN and LeRobot dataset adapters.
"""

import shutil
import tempfile
import unittest
from pathlib import Path

from src.data.calvin_adapter import create_calvin_mock_dir, load_calvin_split
from src.data.lerobot_adapter import create_lerobot_mock_dir, load_lerobot_from_local_dir


class TestDatasetAdapters(unittest.TestCase):

    def setUp(self):
        self.test_dir = Path(tempfile.mkdtemp(prefix="action_models_test_"))

    def tearDown(self):
        shutil.rmtree(self.test_dir, ignore_errors=True)

    def test_calvin_adapter(self):
        calvin_dir = self.test_dir / "calvin"
        create_calvin_mock_dir(
            target_dir=calvin_dir,
            num_episodes=3,
            steps_per_episode=10,
            img_shape=(48, 48),
        )

        dataset = load_calvin_split(
            split_dir=calvin_dir,
            camera="static",
            action_chunk_size=8,
            history_length=2,
        )

        self.assertEqual(len(dataset.episodes), 3)
        self.assertEqual(len(dataset), 30)

        # Test VLA sample
        vla_sample = dataset[0]["vla"]
        self.assertEqual(vla_sample["observations"].shape, (2, 48, 48, 3))
        self.assertEqual(vla_sample["action_chunk"].shape, (8, 7))
        self.assertIn("drawer", vla_sample["instruction"])

        # Test WAM sample
        wam_sample = dataset[0]["wam"]
        self.assertEqual(wam_sample["current_obs"].shape, (48, 48, 3))
        self.assertEqual(wam_sample["target_next_obs"].shape, (48, 48, 3))
        self.assertEqual(wam_sample["current_action"].shape, (7,))

    def test_lerobot_adapter(self):
        lerobot_dir = self.test_dir / "lerobot"
        create_lerobot_mock_dir(
            target_dir=lerobot_dir,
            num_episodes=2,
            steps_per_episode=12,
            img_shape=(32, 32),
            action_dim=7,
        )

        dataset = load_lerobot_from_local_dir(
            data_dir=lerobot_dir,
            action_chunk_size=6,
            history_length=1,
            action_dim=7,
        )

        self.assertEqual(len(dataset.episodes), 2)
        self.assertEqual(len(dataset), 24)

        sample = dataset[0]
        self.assertEqual(sample["vla"]["observations"].shape, (1, 32, 32, 3))
        self.assertEqual(sample["vla"]["action_chunk"].shape, (6, 7))
        self.assertEqual(sample["wam"]["current_action"].shape, (7,))


if __name__ == "__main__":
    unittest.main()
