"""ACWM: causal structure (what each read-out may see), losses, imagination, checkpoints, training loop."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from src.calvin.dataset import create_mock_split
from src.calvin.state import SIN_COS_PAIRS, STATE_DIM, encode_state
from src.models.acwm import ACWM, ACWMConfig, ACWMRuntime
from src.models.acwm.runtime import ObsHistory
from src.training.train_acwm import train

TINY = dict(encoder="tiny_cnn", latent_grid=2, d_model=32, n_layers=2, n_heads=2, dropout=0.0, history_len=4, action_chunk=3)


def _inputs(cfg: ACWMConfig, B=2, T=4, D=64, seed=0):
    g = torch.Generator().manual_seed(seed)
    return (
        torch.randn(B, T, cfg.num_latent_tokens, D, generator=g),
        torch.randn(B, T, cfg.state_dim, generator=g),
        torch.randn(B, T, cfg.action_dim, generator=g),
        torch.randn(B, cfg.lang_dim, generator=g),
    )


class TestStateEncoding(unittest.TestCase):
    def test_continuous_across_wrap_and_lossless(self):
        a, b = np.arange(15, dtype=np.float64) / 10, np.arange(15, dtype=np.float64) / 10
        for i in (3, 5):
            a[i], b[i] = np.pi - 1e-3, -np.pi + 1e-3
        ea, eb = encode_state(a), encode_state(np.stack([b, b]))
        self.assertEqual(ea.shape, (STATE_DIM,))
        self.assertEqual(eb.shape, (2, STATE_DIM))
        np.testing.assert_allclose(ea, eb[0], atol=3e-3)
        kept = [i for i in range(15) if i not in (3, 5)]
        np.testing.assert_allclose(ea[:13], a[kept], rtol=1e-6)
        for (s, c), i in zip(SIN_COS_PAIRS, (3, 5)):
            self.assertAlmostEqual(float(np.arctan2(ea[s], ea[c])), a[i], places=5)

    def test_rejects_wrong_dim(self):
        with self.assertRaises(ValueError):
            encode_state(np.zeros(STATE_DIM))


class TestACWMCausality(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.cfg = ACWMConfig(**TINY)
        self.model = ACWM(self.cfg, latent_dim=64).eval()

    def test_shapes(self):
        out = self.model(*_inputs(self.cfg))
        self.assertEqual(out["action_chunk"].shape, (2, 4, 3, 7))
        self.assertEqual(out["progress_logit"].shape, (2, 4))
        self.assertEqual(out["next_latent"].shape, (2, 4, self.cfg.num_latent_tokens, 64))
        self.assertEqual(out["next_state_norm"].shape, (2, 4, STATE_DIM))

    def test_action_head_never_sees_current_or_future_actions(self):
        lat, st, act, lang = _inputs(self.cfg)
        base = self.model(lat, st, act, lang)
        act2 = act.clone()
        act2[:, 2:] = torch.randn_like(act2[:, 2:])  # change a_2, a_3
        out = self.model(lat, st, act2, lang)
        torch.testing.assert_close(out["action_chunk"][:, :3], base["action_chunk"][:, :3])
        torch.testing.assert_close(out["progress_logit"][:, :3], base["progress_logit"][:, :3])

    def test_dynamics_conditioned_on_current_action_not_future(self):
        lat, st, act, lang = _inputs(self.cfg)
        base = self.model(lat, st, act, lang)
        act2 = act.clone()
        act2[:, 1] += 1.0  # change a_1 only
        out = self.model(lat, st, act2, lang)
        torch.testing.assert_close(out["next_latent"][:, 0], base["next_latent"][:, 0])  # step 0 unaffected
        self.assertFalse(torch.allclose(out["next_latent"][:, 1], base["next_latent"][:, 1]))  # uses a_1
        self.assertFalse(torch.allclose(out["next_state_norm"][:, 1], base["next_state_norm"][:, 1]))

    def test_no_future_observation_leak(self):
        lat, st, act, lang = _inputs(self.cfg)
        base = self.model(lat, st, act, lang)
        lat2 = lat.clone()
        lat2[:, 3] = torch.randn_like(lat2[:, 3])
        out = self.model(lat2, st, act, lang)
        for k in ("next_latent", "action_chunk"):
            torch.testing.assert_close(out[k][:, :3], base[k][:, :3])

    def test_loss_backward(self):
        lat, st, act, lang = _inputs(self.cfg, T=5)
        batch = {
            "latents": lat, "states": st, "actions": act[:, :4], "lang": lang,
            "action_targets": torch.randn(2, 4, 3, 7).clamp(-1, 1), "action_mask": torch.ones(2, 4, 3),
            "progress": torch.rand(2, 4),
        }
        self.model.train()
        losses = self.model.loss(batch)
        losses["total"].backward()
        self.assertTrue(torch.isfinite(losses["total"]))
        self.assertIsNotNone(self.model.action_in[0].weight.grad)

    def test_imagine_sliding_window(self):
        lat, st, act, lang = _inputs(self.cfg, B=3, T=2)
        plan = torch.randn(3, 6, 7)  # longer than history_len: window must slide
        out = self.model.imagine(lat, st, act[:, :1], lang, plan)
        self.assertEqual(out["latents"].shape, (3, 6, self.cfg.num_latent_tokens, 64))
        self.assertEqual(out["states"].shape, (3, 6, STATE_DIM))
        for pair in SIN_COS_PAIRS:
            torch.testing.assert_close(out["states"][..., list(pair)].norm(dim=-1), torch.ones(3, 6))
        self.assertEqual(out["progress"].shape, (3, 7))
        self.assertEqual(out["own_action_chunk"].shape, (3, 3, 7))
        # Different plans must yield different imagined futures.
        self.assertFalse(torch.allclose(out["latents"][0], out["latents"][1]))
        # First imagined step equals a single forward pass with the first planned action.
        direct = self.model(lat, st, torch.cat([act[:, :1], plan[:, :1]], 1), lang)
        torch.testing.assert_close(out["latents"][:, 0], direct["next_latent"][:, -1])


class TestRuntimeAndTraining(unittest.TestCase):
    def test_train_save_load_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            split = create_mock_split(Path(tmp) / "train", num_segments=2, segment_len=12)
            cfg = {
                "data": {"train_dir": str(split), "val_dir": str(split), "num_workers": 0},
                "model": TINY,
                "train": {"batch_size": 4, "max_steps": 6, "warmup_steps": 2, "log_every": 3, "val_every": 3,
                          "val_batches": 1, "save_every": 6, "device": "cpu", "amp": "none",
                          "pretrained_encoder": False, "out_dir": str(Path(tmp) / "run")},
            }
            ckpt = train(cfg)
            self.assertTrue(ckpt.exists())
            rt = ACWMRuntime.load(ckpt)
            self.assertIn("open the drawer", rt.language.table)
            self.assertFalse(torch.allclose(rt.model.state_std, torch.ones(STATE_DIM)))  # stats were fitted
            obs = {"rgb_obs": {"rgb_static": np.zeros((200, 200, 3), np.uint8),
                               "rgb_gripper": np.zeros((84, 84, 3), np.uint8)}, "robot_obs": np.zeros(15)}
            self.assertTrue((rt.model.state_std[13:] >= 0.05 - 1e-6).all())
            hist = ObsHistory(rt)
            hist.observe(obs)
            self.assertEqual(hist.tensors()[1].shape, (1, 1, STATE_DIM))
            self.assertEqual(rt.encode_obs(obs).shape, (rt.cfg.num_latent_tokens, 64))
            lines = (Path(tmp) / "run" / "metrics.jsonl").read_text().splitlines()
            self.assertTrue(any("val/total" in l for l in lines))


if __name__ == "__main__":
    unittest.main()
