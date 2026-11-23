"""
Unit tests for submodule linking and model wiring.
"""

import shutil
import tempfile
import unittest
from pathlib import Path
import numpy as np

from src.models.vla.pi05_policy import Pi05Policy
from src.models.wam.gr1_wam import GR1WorldActionModel


class TestModelWiring(unittest.TestCase):

    def setUp(self):
        self.test_dir = Path(tempfile.mkdtemp(prefix="action_models_ckpt_"))

    def tearDown(self):
        shutil.rmtree(self.test_dir, ignore_errors=True)

    def test_pi05_submodule_detection(self):
        policy = Pi05Policy(action_dim=7, chunk_size=16)
        # Verify openpi submodule is detected
        self.assertTrue(policy.submodule_available)
        self.assertFalse(policy.is_live)  # No checkpoint loaded yet

    def test_gr1_submodule_detection(self):
        wam = GR1WorldActionModel(action_dim=7)
        # Verify GR-1 submodule is detected
        self.assertTrue(wam.submodule_available)
        self.assertFalse(wam.is_live)  # No checkpoint loaded yet

    def test_checkpoint_binding(self):
        fake_ckpt = self.test_dir / "test_snapshot.pt"
        fake_ckpt.write_text("dummy checkpoint data")

        wam = GR1WorldActionModel(action_dim=7, checkpoint_path=fake_ckpt)
        self.assertTrue(wam.is_live)
        self.assertEqual(wam.checkpoint_path, fake_ckpt)

        policy = Pi05Policy(action_dim=7, checkpoint_path=fake_ckpt)
        self.assertTrue(policy.is_live)
        self.assertEqual(policy.checkpoint_path, fake_ckpt)

    def test_live_inference_dispatch(self):
        # 1. Test pi0.5 dispatch when live openpi policy is attached
        class MockOpenPIPolicy:
            def infer(self, obs, noise=None):
                # Return custom synthetic actions
                return {"actions": np.full((16, 7), 0.42, dtype=np.float32)}

        policy = Pi05Policy(action_dim=7, chunk_size=16)
        policy._live_model = MockOpenPIPolicy()
        self.assertTrue(policy.is_live)

        obs = np.zeros((32, 32, 3), dtype=np.uint8)
        chunks = policy.sample_action_chunks(obs, "test instruction", num_candidates=2)
        self.assertEqual(len(chunks), 2)
        # Verify it routed through the live policy returning 0.42!
        np.testing.assert_allclose(chunks[0], 0.42)

        # 2. Test GR-1 dispatch when live model is attached
        class MockGR1Model:
            def step(self, obs_dict, instruction):
                return np.full((7,), 0.88, dtype=np.float32)

        wam = GR1WorldActionModel(action_dim=7)
        wam._live_model = MockGR1Model()
        self.assertTrue(wam.is_live)

        next_obs, action = wam.predict_step(obs, "test instruction")
        np.testing.assert_allclose(action, 0.88)


if __name__ == "__main__":
    unittest.main()
