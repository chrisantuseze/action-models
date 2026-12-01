r"""Action-Conditioned World-Action Model (ACWM).

A GR-1-style causal transformer whose dynamics are explicitly conditioned on the action being taken.
Sequence for a window of T steps (one language token, then per step t)::

    [lang] | z_t^1 .. z_t^N | s_t | a_t | z_{t+1}^1 .. | s_{t+1} | a_{t+1} | ...

with a block-causal mask (a token sees its own block and all earlier blocks; blocks are ordered
obs_t < state_t < action_t < obs_{t+1}). Read-outs:

* at ``s_t``  (sees o_{<=t}, s_{<=t}, a_{<t}):        action chunk  \hat a_{t:t+k}   and task progress \hat p_t
* at ``a_t``  (sees the above **and the action a_t**):  next latent   \hat z_{t+1}    and next state    \hat s_{t+1}

So the forward model p(z_{t+1}, s_{t+1} | history, s_t, a_t) and the policy p(a_t | history, s_t) share one
network. Because predicted latents live in the same space as the inputs, ``imagine`` can roll a candidate
action sequence forward autoregressively, which is what the VLA re-ranking needs.
"""

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...calvin.state import SIN_COS_PAIRS
from .config import ACWMConfig


def _mlp(d_in: int, d_hidden: int, d_out: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(d_in, d_hidden), nn.GELU(), nn.Linear(d_hidden, d_out))


class ACWM(nn.Module):
    def __init__(self, cfg: ACWMConfig, latent_dim: int):
        super().__init__()
        self.cfg = cfg
        self.latent_dim = latent_dim
        d, n_lat = cfg.d_model, cfg.num_latent_tokens

        self.lang_in = nn.Linear(cfg.lang_dim, d)
        self.latent_in = nn.Linear(latent_dim, d)
        self.state_in = _mlp(cfg.state_dim, d, d)
        self.action_in = _mlp(cfg.action_dim, d, d)
        self.step_emb = nn.Embedding(cfg.history_len, d)
        self.slot_emb = nn.Embedding(n_lat + 2, d)  # one per latent slot, then state, then action

        layer = nn.TransformerEncoderLayer(
            d, cfg.n_heads, 4 * d, cfg.dropout, activation="gelu", batch_first=True, norm_first=True
        )
        self.transformer = nn.TransformerEncoder(layer, cfg.n_layers, enable_nested_tensor=False)
        self.final_norm = nn.LayerNorm(d)

        self.next_latent_head = _mlp(d, 2 * d, n_lat * latent_dim)
        self.next_state_head = _mlp(d, d, cfg.state_dim)
        self.action_head = _mlp(d, d, cfg.action_chunk * cfg.action_dim)
        self.progress_head = _mlp(d, d // 2, 1)

        # Proprioceptive state normalisation, filled from training data and saved with the weights.
        self.register_buffer("state_mean", torch.zeros(cfg.state_dim))
        self.register_buffer("state_std", torch.ones(cfg.state_dim))
        self._mask_cache: Dict[tuple, torch.Tensor] = {}

    # ------------------------------------------------------------------------------------------------
    def set_state_stats(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        self.state_mean.copy_(torch.as_tensor(mean, dtype=torch.float32))
        self.state_std.copy_(torch.as_tensor(std, dtype=torch.float32).clamp_min(1e-6))

    def normalize_state(self, s: torch.Tensor) -> torch.Tensor:
        return (s - self.state_mean) / self.state_std

    def denormalize_state(self, s: torch.Tensor) -> torch.Tensor:
        return s * self.state_std + self.state_mean

    @staticmethod
    def project_state(s: torch.Tensor) -> torch.Tensor:
        """Puts predicted (sin, cos) pairs back on the unit circle so rollouts feed the model valid states."""
        s = s.clone()
        for pair in SIN_COS_PAIRS:
            s[..., list(pair)] = F.normalize(s[..., list(pair)], dim=-1)
        return s

    def _attn_mask(self, T: int, device: torch.device) -> torch.Tensor:
        key = (T, device)
        if key not in self._mask_cache:
            n = self.cfg.num_latent_tokens
            per_step = torch.cat([torch.zeros(n), torch.ones(1), torch.full((1,), 2.0)])
            group = (torch.arange(T).repeat_interleave(n + 2) * 3 + per_step.repeat(T)).to(device)
            group = torch.cat([torch.full((1,), -1.0, device=device), group])  # language token: visible to all
            self._mask_cache[key] = group[None, :] > group[:, None]  # True = blocked
        return self._mask_cache[key]

    # ------------------------------------------------------------------------------------------------
    def forward(
        self,
        latents: torch.Tensor,  # (B, T, N, D_lat)
        states: torch.Tensor,  # (B, T, S) encoded states (src/calvin/state.py)
        actions: torch.Tensor,  # (B, T, A); the slot at the last step may be anything when only the
        #                          state-token read-outs of that step are used (it is causally masked)
        lang: torch.Tensor,  # (B, L)
    ) -> Dict[str, torch.Tensor]:
        B, T, N, _ = latents.shape
        if T > self.cfg.history_len:
            raise ValueError(f"Window of {T} steps exceeds history_len={self.cfg.history_len}")
        d = self.cfg.d_model
        step = self.step_emb.weight[:T][None, :, None, :]  # (1, T, 1, d)
        slot = self.slot_emb.weight  # (N + 2, d)

        z = self.latent_in(latents) + slot[:N]
        s = self.state_in(self.normalize_state(states)).unsqueeze(2) + slot[N]
        a = self.action_in(actions).unsqueeze(2) + slot[N + 1]
        tokens = torch.cat([z, s, a], dim=2) + step  # (B, T, N + 2, d)
        x = torch.cat([self.lang_in(lang).unsqueeze(1), tokens.reshape(B, T * (N + 2), d)], dim=1)

        h = self.final_norm(self.transformer(x, mask=self._attn_mask(T, x.device)))
        h = h[:, 1:].reshape(B, T, N + 2, d)
        h_state, h_action = h[:, :, N], h[:, :, N + 1]

        cfg = self.cfg
        return {
            "action_chunk": self.action_head(h_state).view(B, T, cfg.action_chunk, cfg.action_dim),
            "progress_logit": self.progress_head(h_state).squeeze(-1),
            "next_latent": self.next_latent_head(h_action).view(B, T, N, self.latent_dim),
            "next_state_norm": self.next_state_head(h_action),
        }

    # ------------------------------------------------------------------------------------------------
    def loss(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Teacher-forced losses on a window.

        batch: latents (B, T+1, N, D), states (B, T+1, S), actions (B, T, A), lang (B, L),
               action_targets (B, T, k, A), action_mask (B, T, k), progress (B, T)
        """
        lat, st = batch["latents"], batch["states"]
        out = self(lat[:, :-1], st[:, :-1], batch["actions"], batch["lang"])

        latent_loss = F.mse_loss(out["next_latent"].float(), lat[:, 1:].float())
        state_loss = F.mse_loss(out["next_state_norm"].float(), self.normalize_state(st[:, 1:]).float())

        pred, tgt, mask = out["action_chunk"].float(), batch["action_targets"].float(), batch["action_mask"].float()
        denom = mask.sum().clamp_min(1.0)
        arm = (F.smooth_l1_loss(pred[..., :-1], tgt[..., :-1], reduction="none").mean(-1) * mask).sum() / denom
        grip_tgt = (tgt[..., -1] > 0).float()
        grip = (F.binary_cross_entropy_with_logits(pred[..., -1], grip_tgt, reduction="none") * mask).sum() / denom
        progress = F.binary_cross_entropy_with_logits(out["progress_logit"].float(), batch["progress"].float())

        w = self.cfg.loss_weights
        losses = {"latent": latent_loss, "state": state_loss, "arm": arm, "gripper": grip, "progress": progress}
        losses["total"] = sum(w[k] * v for k, v in losses.items())
        with torch.no_grad():
            losses["gripper_acc"] = (((pred[..., -1] > 0).float() == grip_tgt).float() * mask).sum() / denom
        return losses

    # ------------------------------------------------------------------------------------------------
    @staticmethod
    def actions_to_env(chunk: torch.Tensor) -> torch.Tensor:
        """Maps raw action-head output to executable actions (arm clipped, gripper logit -> {-1, 1})."""
        arm = chunk[..., :-1].clamp(-1.0, 1.0)
        grip = torch.where(chunk[..., -1:] > 0, 1.0, -1.0)
        return torch.cat([arm, grip], dim=-1)

    @torch.no_grad()
    def imagine(
        self,
        latents: torch.Tensor,  # (B, Th, N, D) observed history, Th >= 1
        states: torch.Tensor,  # (B, Th, S)
        past_actions: torch.Tensor,  # (B, Th - 1, A) actions executed between the observed steps
        lang: torch.Tensor,  # (B, L)
        plan: torch.Tensor,  # (B, H, A) candidate actions to execute from the current step
    ) -> Dict[str, torch.Tensor]:
        """Rolls ``plan`` forward in latent space with a sliding window of ``history_len`` steps.

        Returns imagined latents/states for steps t+1..t+H, task progress for t..t+H, and the model's own
        action chunk at step t (useful as a reference for candidate agreement).
        """
        B, H = plan.shape[0], plan.shape[1]
        T_max = self.cfg.history_len
        lat, st = latents, states
        acts = torch.cat([past_actions, plan[:, :1]], dim=1)
        img_lat, img_state, progress = [], [], []
        own_chunk = None
        for h in range(H + 1):
            w = min(lat.shape[1], T_max)
            out = self(lat[:, -w:], st[:, -w:], acts[:, -w:], lang)
            progress.append(torch.sigmoid(out["progress_logit"][:, -1]))
            if h == 0:
                own_chunk = self.actions_to_env(out["action_chunk"][:, -1])
            if h == H:
                break
            nl = out["next_latent"][:, -1:]
            ns = self.project_state(self.denormalize_state(out["next_state_norm"][:, -1:]))
            img_lat.append(nl)
            img_state.append(ns)
            lat, st = torch.cat([lat, nl], 1), torch.cat([st, ns], 1)
            nxt = plan[:, h + 1 : h + 2] if h + 1 < H else torch.zeros_like(plan[:, :1])
            acts = torch.cat([acts, nxt], 1)
        return {
            "latents": torch.cat(img_lat, 1) if img_lat else lat[:, :0],
            "states": torch.cat(img_state, 1) if img_state else st[:, :0],
            "progress": torch.stack(progress, 1),  # (B, H + 1)
            "own_action_chunk": own_chunk,  # (B, k, A)
        }
