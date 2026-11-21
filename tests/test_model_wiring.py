"""
Unit tests for submodule linking and model wiring.
"""

import shutil
import tempfile
import unittest
from pathlib import Path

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


if __name__ == "__main__":
    unittest.main()
