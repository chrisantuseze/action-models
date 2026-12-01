"""openpi-side CALVIN integration. Runs only in openpi's environment:

    uv run --project external/openpi pytest tests/test_openpi_calvin.py
"""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    import openpi  # noqa: F401
except ImportError:
    openpi = None


@unittest.skipIf(openpi is None, "openpi not installed (run inside external/openpi's environment)")
class TestOpenpiCalvin(unittest.TestCase):
    def test_configs_registered(self):
        from openpi.training import config as _config

        from openpi_calvin.config import register

        register("calvin/test_repo")
        for name in ("pi05_calvin", "pi05_calvin_lora"):
            cfg = _config.get_config(name)
            self.assertEqual(cfg.model.action_horizon, 10)
            self.assertEqual(cfg.data.repo_id, "calvin/test_repo")
        self.assertIn("lora", _config.get_config("pi05_calvin_lora").model.paligemma_variant)

    def test_client_request_passes_calvin_inputs(self):
        from openpi.models import model as _model

        from openpi_calvin.calvin_policy import CalvinInputs, CalvinOutputs
        from src.calvin.state import encode_state
        from src.policies.pi05 import calvin_obs_to_openpi

        obs = {
            "rgb_obs": {"rgb_static": np.zeros((200, 200, 3), np.uint8), "rgb_gripper": np.zeros((84, 84, 3), np.uint8)},
            "robot_obs": np.arange(15, dtype=np.float64),
        }
        out = CalvinInputs(model_type=_model.ModelType.PI05)(calvin_obs_to_openpi(obs, "open the drawer"))
        self.assertEqual(out["image"]["base_0_rgb"].shape, (200, 200, 3))
        self.assertEqual(out["image"]["left_wrist_0_rgb"].shape, (84, 84, 3))
        self.assertFalse(out["image_mask"]["right_wrist_0_rgb"])
        np.testing.assert_allclose(out["state"], encode_state(np.arange(15)), atol=1e-6)
        self.assertEqual(out["prompt"], "open the drawer")
        self.assertEqual(CalvinOutputs()({"actions": np.zeros((10, 32))})["actions"].shape, (10, 7))

    def test_candidate_policy(self):
        from openpi_calvin.candidate_policy import CandidatePolicy

        class Fake:
            metadata = {"m": 1}

            def __init__(self):
                self.calls = []

            def infer(self, obs):
                self.calls.append(obs)
                return {"actions": np.full((10, 7), len(self.calls), np.float32), "policy_timing": {"infer_ms": 2.0}}

        fake = Fake()
        pol = CandidatePolicy(fake)
        self.assertEqual(pol.infer({"prompt": "x"})["actions"].shape, (10, 7))
        out = pol.infer({"prompt": "x", "num_candidates": 3})
        self.assertEqual(out["actions"].shape, (3, 10, 7))
        self.assertEqual(sorted(set(out["actions"][:, 0, 0])), [2.0, 3.0, 4.0])  # distinct samples
        self.assertTrue(all("num_candidates" not in c for c in fake.calls))
        with self.assertRaises(ValueError):
            pol.infer({"num_candidates": 0})


if __name__ == "__main__":
    unittest.main()
