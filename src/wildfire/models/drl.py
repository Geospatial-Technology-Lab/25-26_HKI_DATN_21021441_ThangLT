"""Factored Multi-Scale DRL Agents (PPO, Discrete-SAC, A3C, Dueling-Double-DQN) with pure RL objectives."""

from __future__ import annotations

from collections import deque
from pathlib import Path
import random
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Categorical

from wildfire.models.backbones import CNNIntrinsicCuriosity, SpatialEncoder


class FactoredActorCriticNet(nn.Module):
    """Shared SpatialEncoder with factored Navigation (4), Fire Detection (2), and Value heads."""

    def __init__(
        self,
        in_channels: int,
        hidden_dim: int = 192,
        norm_type: str = "group",
        use_attention: bool = True,
    ) -> None:
        super().__init__()
        self.encoder = SpatialEncoder(in_channels, hidden_dim, norm_type=norm_type, use_attention=use_attention)
        self.nav_head = nn.Sequential(nn.Linear(hidden_dim, 96), nn.SiLU(), nn.Linear(96, 4))
        self.det_head = nn.Sequential(nn.Linear(hidden_dim, 96), nn.SiLU(), nn.Linear(96, 2))
        self.nav_val_head = nn.Sequential(nn.Linear(hidden_dim, 96), nn.SiLU(), nn.Linear(96, 1))
        self.det_val_head = nn.Sequential(nn.Linear(hidden_dim, 64), nn.SiLU(), nn.Linear(64, 1))

    def forward(
        self, state: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        feat = self.encoder(state)
        return (
            self.nav_head(feat),
            self.det_head(feat),
            self.nav_val_head(feat).squeeze(-1),
            self.det_val_head(feat).squeeze(-1),
        )


class FactoredDuelingQNet(nn.Module):
    """Dueling Q-Network with factored Navigation Q(s, 4) and Detection Q(s, 2) heads."""

    def __init__(
        self,
        in_channels: int,
        hidden_dim: int = 192,
        norm_type: str = "group",
        use_attention: bool = True,
    ) -> None:
        super().__init__()
        self.encoder = SpatialEncoder(in_channels, hidden_dim, norm_type=norm_type, use_attention=use_attention)
        self.nav_val = nn.Sequential(nn.Linear(hidden_dim, 96), nn.SiLU(), nn.Linear(96, 1))
        self.nav_adv = nn.Sequential(nn.Linear(hidden_dim, 96), nn.SiLU(), nn.Linear(96, 4))
        self.det_val = nn.Sequential(nn.Linear(hidden_dim, 64), nn.SiLU(), nn.Linear(64, 1))
        self.det_adv = nn.Sequential(nn.Linear(hidden_dim, 64), nn.SiLU(), nn.Linear(64, 2))

    def forward(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feat = self.encoder(state)
        nv, na = self.nav_val(feat), self.nav_adv(feat)
        dv, da = self.det_val(feat), self.det_adv(feat)
        q_nav = nv + (na - na.mean(dim=-1, keepdim=True))
        q_det = dv + (da - da.mean(dim=-1, keepdim=True))
        return q_nav, q_det


class BaseDRLAgent:
    """Common interface for factored (nav, det) DRL agents."""

    name: str = "base"

    def __init__(
        self,
        in_channels: int,
        action_size: int = 8,
        device: str = "cpu",
        gamma: float = 0.99,
        use_icm: bool = True,
        icm_beta: float = 0.2,
        intrinsic_scale: float = 0.01,
        norm_type: str = "group",
        use_attention: bool = True,
    ) -> None:
        self.in_channels = in_channels
        self.action_size = action_size
        self.device = torch.device(device)
        self.gamma = gamma
        self.use_icm = use_icm
        self.icm_beta = icm_beta
        self.intrinsic_scale = intrinsic_scale
        self.norm_type = norm_type
        self.use_attention = use_attention

        self.icm: Optional[CNNIntrinsicCuriosity] = None
        self.icm_opt: Optional[optim.Optimizer] = None
        if use_icm:
            self.icm = CNNIntrinsicCuriosity(in_channels, action_size=4, norm_type=norm_type).to(self.device)
            self.icm_opt = optim.Adam(self.icm.parameters(), lr=1e-3)

    @torch.no_grad()
    def _compute_intrinsic_batch(self, states: torch.Tensor, nav_actions: torch.Tensor, next_states: torch.Tensor) -> torch.Tensor:
        if not self.use_icm or self.icm is None:
            return torch.zeros(states.shape[0], device=self.device)
        return self.icm.intrinsic_reward(states, next_states, nav_actions) * self.intrinsic_scale

    def _update_icm(self, states: torch.Tensor, nav_actions: torch.Tensor, next_states: torch.Tensor) -> float:
        if not self.use_icm or self.icm is None or self.icm_opt is None:
            return 0.0
        pred_act, pred_phi_next, phi_next = self.icm(states, next_states, nav_actions)
        inv_loss = F.cross_entropy(pred_act, nav_actions.long())
        fwd_loss = 0.5 * F.mse_loss(pred_phi_next, phi_next.detach())
        loss = (1.0 - self.icm_beta) * inv_loss + self.icm_beta * fwd_loss
        self.icm_opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.icm.parameters(), 1.0)
        self.icm_opt.step()
        return float(loss.item())

    def select_action(
        self, state: np.ndarray, deterministic: bool = False, nav_mask: Optional[np.ndarray] = None
    ) -> Tuple[Tuple[int, int], np.ndarray, np.ndarray]:
        """Single-step action selection returning ((nav, det), nav_probs[4], det_probs[2])."""
        navs, dets, _, _, _, _, nav_p, det_p = self.select_action_batch(
            state[None, ...],
            nav_masks=nav_mask[None, ...] if nav_mask is not None else None,
            deterministic=deterministic,
        )
        return (int(navs[0]), int(dets[0])), nav_p[0], det_p[0]

    def select_action_batch(
        self,
        states: np.ndarray,
        nav_masks: Optional[np.ndarray] = None,
        deterministic: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        raise NotImplementedError

    @torch.no_grad()
    def predict_fire_prob(self, states: torch.Tensor) -> torch.Tensor:
        """Return calibrated fire probability P(det=1 | s) in [0, 1] of shape [B]."""
        raise NotImplementedError

    def save(self, path: Path) -> None:
        raise NotImplementedError

    def load(self, path: Path) -> None:
        raise NotImplementedError


class PPOAgent(BaseDRLAgent):
    name = "ppo"

    def __init__(
        self,
        in_channels: int,
        device: str = "cpu",
        lr: float = 5e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_range: float = 0.2,
        entropy_coeff: float = 0.015,
        value_coeff: float = 0.5,
        epochs: int = 4,
        batch_size: int = 256,
        **kwargs,
    ) -> None:
        super().__init__(in_channels, device=device, gamma=gamma, **kwargs)
        self.gae_lambda = gae_lambda
        self.clip_range = clip_range
        self.entropy_coeff = entropy_coeff
        self.value_coeff = value_coeff
        self.epochs = epochs
        self.batch_size = batch_size

        self.net = FactoredActorCriticNet(
            in_channels, norm_type=self.norm_type, use_attention=self.use_attention
        ).to(self.device)
        self.opt = optim.AdamW(self.net.parameters(), lr=lr, weight_decay=1e-5)

    @torch.no_grad()
    def select_action_batch(
        self,
        states: np.ndarray,
        nav_masks: Optional[np.ndarray] = None,
        deterministic: bool = False,
    ):
        self.net.eval()
        s_t = torch.as_tensor(states, dtype=torch.float32, device=self.device)
        nav_logits, det_logits, nav_v, det_v = self.net(s_t)
        if nav_masks is not None:
            m = torch.as_tensor(nav_masks, dtype=torch.bool, device=self.device)
            nav_logits = nav_logits.masked_fill(~m, -1e9)

        nav_probs = F.softmax(nav_logits, dim=-1)
        det_probs = F.softmax(det_logits, dim=-1)

        if deterministic:
            nav_act = nav_probs.argmax(dim=-1)
            det_act = det_probs.argmax(dim=-1)
            nav_lp = torch.log(nav_probs.gather(1, nav_act.unsqueeze(1)).squeeze(1) + 1e-8)
            det_lp = torch.log(det_probs.gather(1, det_act.unsqueeze(1)).squeeze(1) + 1e-8)
        else:
            nav_dist = Categorical(nav_probs)
            det_dist = Categorical(det_probs)
            nav_act = nav_dist.sample()
            det_act = det_dist.sample()
            nav_lp = nav_dist.log_prob(nav_act)
            det_lp = det_dist.log_prob(det_act)

        return (
            nav_act.cpu().numpy(),
            det_act.cpu().numpy(),
            nav_lp.cpu().numpy(),
            det_lp.cpu().numpy(),
            nav_v.cpu().numpy(),
            det_v.cpu().numpy(),
            nav_probs.cpu().numpy(),
            det_probs.cpu().numpy(),
        )

    def update_rollout(self, rollout: dict) -> Dict[str, float]:
        """Update PPO on vectorized rollout tensor [T, N, ...]."""
        self.net.train()
        states = torch.as_tensor(rollout["states"], dtype=torch.float32, device=self.device)       # [T, N, C, H, W]
        next_states = torch.as_tensor(rollout["next_states"], dtype=torch.float32, device=self.device)
        nav_acts = torch.as_tensor(rollout["nav_acts"], dtype=torch.long, device=self.device)     # [T, N]
        det_acts = torch.as_tensor(rollout["det_acts"], dtype=torch.long, device=self.device)
        old_nav_lp = torch.as_tensor(rollout["nav_lps"], dtype=torch.float32, device=self.device)
        old_det_lp = torch.as_tensor(rollout["det_lps"], dtype=torch.float32, device=self.device)
        rewards = torch.as_tensor(rollout["rewards"], dtype=torch.float32, device=self.device)    # [T, N]
        det_rewards = torch.as_tensor(rollout["det_rewards"], dtype=torch.float32, device=self.device)
        dones = torch.as_tensor(rollout["dones"], dtype=torch.float32, device=self.device)
        nav_vals = torch.as_tensor(rollout["nav_vals"], dtype=torch.float32, device=self.device)
        det_vals = torch.as_tensor(rollout["det_vals"], dtype=torch.float32, device=self.device)

        T, N = rewards.shape
        with torch.no_grad():
            intr = self._compute_intrinsic_batch(
                states.reshape(T * N, *states.shape[2:]),
                nav_acts.reshape(T * N),
                next_states.reshape(T * N, *next_states.shape[2:]),
            ).reshape(T, N)
            rewards_tot = rewards + intr
            _, _, last_nv, _ = self.net(next_states[-1])

        # GAE for navigation
        advs = torch.zeros_like(rewards)
        gae = torch.zeros(N, device=self.device)
        for t in reversed(range(T)):
            nxt_v = last_nv if t == T - 1 else nav_vals[t + 1]
            non_term = 1.0 - dones[t]
            delta = rewards_tot[t] + self.gamma * nxt_v * non_term - nav_vals[t]
            gae = delta + self.gamma * self.gae_lambda * non_term * gae
            advs[t] = gae
        nav_rets = advs + nav_vals
        nav_advs = (advs - advs.mean()) / (advs.std() + 1e-8)

        # Contextual advantage for detection head (immediate det_reward - learned baseline)
        det_advs = det_rewards - det_vals
        det_advs = (det_advs - det_advs.mean()) / (det_advs.std() + 1e-8)

        # Flatten [T*N, ...]
        b_s = states.reshape(T * N, *states.shape[2:])
        b_ns = next_states.reshape(T * N, *next_states.shape[2:])
        b_na = nav_acts.reshape(T * N)
        b_da = det_acts.reshape(T * N)
        b_olp_n = old_nav_lp.reshape(T * N)
        b_olp_d = old_det_lp.reshape(T * N)
        b_nret = nav_rets.reshape(T * N)
        b_nadv = nav_advs.reshape(T * N)
        b_dret = det_rewards.reshape(T * N)
        b_dadv = det_advs.reshape(T * N)

        total = T * N
        total_loss = 0.0
        steps = 0
        for _ in range(self.epochs):
            perm = torch.randperm(total, device=self.device)
            for i in range(0, total, self.batch_size):
                idx = perm[i : i + self.batch_size]
                nl, dl, nv, dv = self.net(b_s[idx])

                n_dist = Categorical(logits=nl)
                d_dist = Categorical(logits=dl)
                n_ratio = torch.exp(n_dist.log_prob(b_na[idx]) - b_olp_n[idx])
                d_ratio = torch.exp(d_dist.log_prob(b_da[idx]) - b_olp_d[idx])

                n_pi = -torch.min(n_ratio * b_nadv[idx], torch.clamp(n_ratio, 1 - self.clip_range, 1 + self.clip_range) * b_nadv[idx]).mean()
                d_pi = -torch.min(d_ratio * b_dadv[idx], torch.clamp(d_ratio, 1 - self.clip_range, 1 + self.clip_range) * b_dadv[idx]).mean()

                v_loss = F.mse_loss(nv, b_nret[idx]) + F.mse_loss(dv, b_dret[idx])
                ent = n_dist.entropy().mean() + d_dist.entropy().mean()
                loss = n_pi + 2.0 * d_pi + self.value_coeff * v_loss - self.entropy_coeff * ent

                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 0.5)
                self.opt.step()
                total_loss += float(loss.item())
                steps += 1

        icm_loss = self._update_icm(b_s[:512], b_na[:512], b_ns[:512])
        return {"loss": total_loss / max(steps, 1), "icm_loss": icm_loss}

    @torch.no_grad()
    def predict_fire_prob(self, states: torch.Tensor) -> torch.Tensor:
        self.net.eval()
        _, det_logits, _, _ = self.net(states)
        return F.softmax(det_logits, dim=-1)[:, 1]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"net": self.net.state_dict(), "icm": self.icm.state_dict() if self.icm else None}, path)

    def load(self, path: Path) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        self.net.load_state_dict(ckpt["net"])
        if self.icm is not None and ckpt.get("icm"):
            self.icm.load_state_dict(ckpt["icm"])


class A3CAgent(PPOAgent):
    """Synchronized Multi-Worker Advantage Actor-Critic sharing the factored architecture."""

    name = "a3c"

    def __init__(self, in_channels: int, device: str = "cpu", lr: float = 5e-4, **kwargs) -> None:
        super().__init__(in_channels, device=device, lr=lr, epochs=1, **kwargs)

    def update_rollout(self, rollout: dict) -> Dict[str, float]:
        self.net.train()
        states = torch.as_tensor(rollout["states"], dtype=torch.float32, device=self.device)
        next_states = torch.as_tensor(rollout["next_states"], dtype=torch.float32, device=self.device)
        nav_acts = torch.as_tensor(rollout["nav_acts"], dtype=torch.long, device=self.device)
        det_acts = torch.as_tensor(rollout["det_acts"], dtype=torch.long, device=self.device)
        rewards = torch.as_tensor(rollout["rewards"], dtype=torch.float32, device=self.device)
        det_rewards = torch.as_tensor(rollout["det_rewards"], dtype=torch.float32, device=self.device)
        dones = torch.as_tensor(rollout["dones"], dtype=torch.float32, device=self.device)
        nav_vals = torch.as_tensor(rollout["nav_vals"], dtype=torch.float32, device=self.device)
        det_vals = torch.as_tensor(rollout["det_vals"], dtype=torch.float32, device=self.device)

        T, N = rewards.shape
        with torch.no_grad():
            intr = self._compute_intrinsic_batch(
                states.reshape(T * N, *states.shape[2:]),
                nav_acts.reshape(T * N),
                next_states.reshape(T * N, *next_states.shape[2:]),
            ).reshape(T, N)
            rewards_tot = rewards + intr
            _, _, last_nv, _ = self.net(next_states[-1])

        advs = torch.zeros_like(rewards)
        gae = torch.zeros(N, device=self.device)
        for t in reversed(range(T)):
            nxt_v = last_nv if t == T - 1 else nav_vals[t + 1]
            non_term = 1.0 - dones[t]
            delta = rewards_tot[t] + self.gamma * nxt_v * non_term - nav_vals[t]
            gae = delta + self.gamma * self.gae_lambda * non_term * gae
            advs[t] = gae
        nav_rets = advs + nav_vals
        nav_advs = (advs - advs.mean()) / (advs.std() + 1e-8)
        det_advs = (det_rewards - det_vals)
        det_advs = (det_advs - det_advs.mean()) / (det_advs.std() + 1e-8)

        b_s = states.reshape(T * N, *states.shape[2:])
        b_ns = next_states.reshape(T * N, *next_states.shape[2:])
        b_na = nav_acts.reshape(T * N)
        b_da = det_acts.reshape(T * N)
        b_nret = nav_rets.reshape(T * N)
        b_nadv = nav_advs.reshape(T * N)
        b_dret = det_rewards.reshape(T * N)
        b_dadv = det_advs.reshape(T * N)

        perm = torch.randperm(T * N, device=self.device)
        total_loss = 0.0
        steps = 0
        for i in range(0, T * N, self.batch_size):
            idx = perm[i : i + self.batch_size]
            nl, dl, nv, dv = self.net(b_s[idx])
            n_dist = Categorical(logits=nl)
            d_dist = Categorical(logits=dl)
            n_pi = -(n_dist.log_prob(b_na[idx]) * b_nadv[idx]).mean()
            d_pi = -(d_dist.log_prob(b_da[idx]) * b_dadv[idx]).mean()
            v_loss = F.mse_loss(nv, b_nret[idx]) + F.mse_loss(dv, b_dret[idx])
            ent = n_dist.entropy().mean() + d_dist.entropy().mean()
            loss = n_pi + 2.0 * d_pi + self.value_coeff * v_loss - self.entropy_coeff * ent

            self.opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.net.parameters(), 0.5)
            self.opt.step()
            total_loss += float(loss.item())
            steps += 1

        icm_loss = self._update_icm(b_s[:512], b_na[:512], b_ns[:512])
        return {"loss": total_loss / max(steps, 1), "icm_loss": icm_loss}


class DiscreteSACAgent(BaseDRLAgent):
    """Factored Discrete Soft Actor-Critic with Twin Dueling Q-Nets and Auto-Entropy Tuning."""

    name = "sac"

    def __init__(
        self,
        in_channels: int,
        device: str = "cpu",
        lr: float = 4e-4,
        gamma: float = 0.99,
        tau: float = 0.01,
        batch_size: int = 256,
        buffer_size: int = 80_000,
        **kwargs,
    ) -> None:
        super().__init__(in_channels, device=device, gamma=gamma, **kwargs)
        self.tau = tau
        self.batch_size = batch_size

        self.policy = FactoredActorCriticNet(
            in_channels, norm_type=self.norm_type, use_attention=self.use_attention
        ).to(self.device)
        self.q1 = FactoredDuelingQNet(in_channels, norm_type=self.norm_type, use_attention=self.use_attention).to(self.device)
        self.q2 = FactoredDuelingQNet(in_channels, norm_type=self.norm_type, use_attention=self.use_attention).to(self.device)
        self.q1_tgt = FactoredDuelingQNet(in_channels, norm_type=self.norm_type, use_attention=self.use_attention).to(self.device)
        self.q2_tgt = FactoredDuelingQNet(in_channels, norm_type=self.norm_type, use_attention=self.use_attention).to(self.device)
        self.q1_tgt.load_state_dict(self.q1.state_dict())
        self.q2_tgt.load_state_dict(self.q2.state_dict())

        self.policy_opt = optim.AdamW(self.policy.parameters(), lr=lr)
        self.q_opt = optim.AdamW(list(self.q1.parameters()) + list(self.q2.parameters()), lr=lr)

        self.target_ent_nav = 0.5 * float(np.log(4))
        self.target_ent_det = 0.35 * float(np.log(2))
        self.log_alpha_nav = torch.tensor([-1.5], requires_grad=True, device=self.device)
        self.log_alpha_det = torch.tensor([-2.0], requires_grad=True, device=self.device)
        self.alpha_opt = optim.Adam([self.log_alpha_nav, self.log_alpha_det], lr=lr)

        self.replay = deque(maxlen=buffer_size)

    @torch.no_grad()
    def select_action_batch(
        self,
        states: np.ndarray,
        nav_masks: Optional[np.ndarray] = None,
        deterministic: bool = False,
    ):
        self.policy.eval()
        s_t = torch.as_tensor(states, dtype=torch.float32, device=self.device)
        nl, dl, nv, dv = self.policy(s_t)
        if nav_masks is not None:
            m = torch.as_tensor(nav_masks, dtype=torch.bool, device=self.device)
            nl = nl.masked_fill(~m, -1e9)
        nav_probs = F.softmax(nl, dim=-1)
        det_probs = F.softmax(dl, dim=-1)
        if deterministic:
            nav_act = nav_probs.argmax(dim=-1)
            det_act = det_probs.argmax(dim=-1)
        else:
            nav_act = Categorical(nav_probs).sample()
            det_act = Categorical(det_probs).sample()
        zeros = np.zeros(len(states), dtype=np.float32)
        return (
            nav_act.cpu().numpy(),
            det_act.cpu().numpy(),
            zeros,
            zeros,
            nv.cpu().numpy(),
            dv.cpu().numpy(),
            nav_probs.cpu().numpy(),
            det_probs.cpu().numpy(),
        )

    def store_batch(self, states, navs, dets, rewards, det_rewards, next_states, dones) -> None:
        for i in range(len(states)):
            self.replay.append((
                states[i], int(navs[i]), int(dets[i]), float(rewards[i]), float(det_rewards[i]), next_states[i], bool(dones[i])
            ))

    def update(self, updates: int = 4) -> Dict[str, float]:
        if len(self.replay) < self.batch_size:
            return {}
        q_loss_val, pi_loss_val = 0.0, 0.0
        for _ in range(updates):
            batch = random.sample(self.replay, self.batch_size)
            states, navs, dets, rewards, det_rewards, next_states, dones = zip(*batch)

            s_t = torch.as_tensor(np.array(states), dtype=torch.float32, device=self.device)
            ns_t = torch.as_tensor(np.array(next_states), dtype=torch.float32, device=self.device)
            na_t = torch.as_tensor(navs, dtype=torch.long, device=self.device)
            da_t = torch.as_tensor(dets, dtype=torch.long, device=self.device)
            r_t = torch.as_tensor(rewards, dtype=torch.float32, device=self.device)
            dr_t = torch.as_tensor(det_rewards, dtype=torch.float32, device=self.device)
            d_t = torch.as_tensor(dones, dtype=torch.float32, device=self.device)

            intr = self._compute_intrinsic_batch(s_t, na_t, ns_t)
            r_tot = r_t + intr

            alpha_n = self.log_alpha_nav.exp().detach()
            alpha_d = self.log_alpha_det.exp().detach()

            with torch.no_grad():
                nl_nxt, _, _, _ = self.policy(ns_t)
                np_nxt = F.softmax(nl_nxt, dim=-1)
                nlp_nxt = torch.log(np_nxt + 1e-8)
                qn1, _ = self.q1_tgt(ns_t)
                qn2, _ = self.q2_tgt(ns_t)
                vn_next = (np_nxt * (torch.min(qn1, qn2) - alpha_n * nlp_nxt)).sum(dim=-1)
                tgt_qn = r_tot + self.gamma * (1.0 - d_t) * vn_next

            qn1_p, qd1_p = self.q1(s_t)
            qn2_p, qd2_p = self.q2(s_t)
            q_loss = (
                F.smooth_l1_loss(qn1_p.gather(1, na_t.unsqueeze(1)).squeeze(1), tgt_qn)
                + F.smooth_l1_loss(qn2_p.gather(1, na_t.unsqueeze(1)).squeeze(1), tgt_qn)
                + 2.0 * F.smooth_l1_loss(qd1_p.gather(1, da_t.unsqueeze(1)).squeeze(1), dr_t)
                + 2.0 * F.smooth_l1_loss(qd2_p.gather(1, da_t.unsqueeze(1)).squeeze(1), dr_t)
            )
            self.q_opt.zero_grad()
            q_loss.backward()
            nn.utils.clip_grad_norm_(list(self.q1.parameters()) + list(self.q2.parameters()), 1.0)
            self.q_opt.step()

            nl, dl, _, _ = self.policy(s_t)
            n_probs = F.softmax(nl, dim=-1)
            d_probs = F.softmax(dl, dim=-1)
            n_lp = torch.log(n_probs + 1e-8)
            d_lp = torch.log(d_probs + 1e-8)
            with torch.no_grad():
                qn1_c, qd1_c = self.q1(s_t)
                qn2_c, qd2_c = self.q2(s_t)
                qn_min = torch.min(qn1_c, qn2_c)
                qd_min = torch.min(qd1_c, qd2_c)

            pi_n = (n_probs * (alpha_n * n_lp - qn_min)).sum(dim=-1).mean()
            pi_d = (d_probs * (alpha_d * d_lp - qd_min)).sum(dim=-1).mean()
            pi_loss = pi_n + 2.0 * pi_d

            self.policy_opt.zero_grad()
            pi_loss.backward()
            nn.utils.clip_grad_norm_(self.policy.parameters(), 1.0)
            self.policy_opt.step()

            ent_n = -(n_probs.detach() * n_lp.detach()).sum(dim=-1)
            ent_d = -(d_probs.detach() * d_lp.detach()).sum(dim=-1)
            alpha_loss = -(
                self.log_alpha_nav * (self.target_ent_nav - ent_n).detach()
                + self.log_alpha_det * (self.target_ent_det - ent_d).detach()
            ).mean()
            self.alpha_opt.zero_grad()
            alpha_loss.backward()
            self.alpha_opt.step()

            for tgt, src in zip(self.q1_tgt.parameters(), self.q1.parameters()):
                tgt.data.copy_(self.tau * src.data + (1.0 - self.tau) * tgt.data)
            for tgt, src in zip(self.q2_tgt.parameters(), self.q2.parameters()):
                tgt.data.copy_(self.tau * src.data + (1.0 - self.tau) * tgt.data)

            q_loss_val += float(q_loss.item())
            pi_loss_val += float(pi_loss.item())

        icm_loss = self._update_icm(s_t, na_t, ns_t)
        return {"loss": (q_loss_val + pi_loss_val) / max(updates, 1), "icm_loss": icm_loss}

    @torch.no_grad()
    def predict_fire_prob(self, states: torch.Tensor) -> torch.Tensor:
        self.policy.eval()
        _, dl, _, _ = self.policy(states)
        return F.softmax(dl, dim=-1)[:, 1]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "policy": self.policy.state_dict(),
                "q1": self.q1.state_dict(),
                "q2": self.q2.state_dict(),
                "icm": self.icm.state_dict() if self.icm else None,
            },
            path,
        )

    def load(self, path: Path) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        self.policy.load_state_dict(ckpt["policy"])
        self.q1.load_state_dict(ckpt["q1"])
        self.q2.load_state_dict(ckpt["q2"])
        self.q1_tgt.load_state_dict(ckpt["q1"])
        self.q2_tgt.load_state_dict(ckpt["q2"])
        if self.icm is not None and ckpt.get("icm"):
            self.icm.load_state_dict(ckpt["icm"])


class DuelingDoubleDQNAgent(BaseDRLAgent):
    """Factored Dueling Double DQN optimizing Navigation Q(s, 4) and Detection Q(s, 2)."""

    name = "dqn"

    def __init__(
        self,
        in_channels: int,
        device: str = "cpu",
        lr: float = 4e-4,
        gamma: float = 0.99,
        tau: float = 0.015,
        batch_size: int = 256,
        buffer_size: int = 80_000,
        epsilon_start: float = 0.8,
        epsilon_end: float = 0.05,
        epsilon_decay: float = 0.996,
        **kwargs,
    ) -> None:
        super().__init__(in_channels, device=device, gamma=gamma, **kwargs)
        self.tau = tau
        self.batch_size = batch_size
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay

        self.q_net = FactoredDuelingQNet(in_channels, norm_type=self.norm_type, use_attention=self.use_attention).to(self.device)
        self.tgt_net = FactoredDuelingQNet(in_channels, norm_type=self.norm_type, use_attention=self.use_attention).to(self.device)
        self.tgt_net.load_state_dict(self.q_net.state_dict())
        self.opt = optim.AdamW(self.q_net.parameters(), lr=lr)
        self.replay = deque(maxlen=buffer_size)

    @torch.no_grad()
    def select_action_batch(
        self,
        states: np.ndarray,
        nav_masks: Optional[np.ndarray] = None,
        deterministic: bool = False,
    ):
        self.q_net.eval()
        s_t = torch.as_tensor(states, dtype=torch.float32, device=self.device)
        qn, qd = self.q_net(s_t)
        if nav_masks is not None:
            m = torch.as_tensor(nav_masks, dtype=torch.bool, device=self.device)
            qn = qn.masked_fill(~m, -1e9)
        nav_probs = F.softmax(qn, dim=-1)
        det_probs = F.softmax(qd, dim=-1)

        nav_act = qn.argmax(dim=-1).cpu().numpy()
        det_act = qd.argmax(dim=-1).cpu().numpy()
        if not deterministic:
            for i in range(len(states)):
                if np.random.random() < self.epsilon:
                    if nav_masks is not None and nav_masks[i].any():
                        nav_act[i] = int(np.random.choice(np.where(nav_masks[i])[0]))
                    else:
                        nav_act[i] = int(np.random.randint(4))
                    det_act[i] = int(np.random.randint(2))

        zeros = np.zeros(len(states), dtype=np.float32)
        return (
            nav_act,
            det_act,
            zeros,
            zeros,
            qn.max(dim=-1).values.cpu().numpy(),
            qd.max(dim=-1).values.cpu().numpy(),
            nav_probs.cpu().numpy(),
            det_probs.cpu().numpy(),
        )

    def store_batch(self, states, navs, dets, rewards, det_rewards, next_states, dones) -> None:
        for i in range(len(states)):
            self.replay.append((
                states[i], int(navs[i]), int(dets[i]), float(rewards[i]), float(det_rewards[i]), next_states[i], bool(dones[i])
            ))
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

    def update(self, updates: int = 4) -> Dict[str, float]:
        if len(self.replay) < self.batch_size:
            return {}
        total_loss = 0.0
        for _ in range(updates):
            batch = random.sample(self.replay, self.batch_size)
            states, navs, dets, rewards, det_rewards, next_states, dones = zip(*batch)

            s_t = torch.as_tensor(np.array(states), dtype=torch.float32, device=self.device)
            ns_t = torch.as_tensor(np.array(next_states), dtype=torch.float32, device=self.device)
            na_t = torch.as_tensor(navs, dtype=torch.long, device=self.device)
            da_t = torch.as_tensor(dets, dtype=torch.long, device=self.device)
            r_t = torch.as_tensor(rewards, dtype=torch.float32, device=self.device)
            dr_t = torch.as_tensor(det_rewards, dtype=torch.float32, device=self.device)
            d_t = torch.as_tensor(dones, dtype=torch.float32, device=self.device)

            intr = self._compute_intrinsic_batch(s_t, na_t, ns_t)
            r_tot = r_t + intr

            qn_pred, qd_pred = self.q_net(s_t)
            qn_sel = qn_pred.gather(1, na_t.unsqueeze(1)).squeeze(1)
            qd_sel = qd_pred.gather(1, da_t.unsqueeze(1)).squeeze(1)

            with torch.no_grad():
                qn_next_online, _ = self.q_net(ns_t)
                next_nav = qn_next_online.argmax(dim=1, keepdim=True)
                qn_next_tgt, _ = self.tgt_net(ns_t)
                next_q = qn_next_tgt.gather(1, next_nav).squeeze(1)
                tgt_qn = r_tot + self.gamma * (1.0 - d_t) * next_q

            loss = F.smooth_l1_loss(qn_sel, tgt_qn) + 2.0 * F.smooth_l1_loss(qd_sel, dr_t)
            self.opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.q_net.parameters(), 1.0)
            self.opt.step()

            for tgt, src in zip(self.tgt_net.parameters(), self.q_net.parameters()):
                tgt.data.copy_(self.tau * src.data + (1.0 - self.tau) * tgt.data)
            total_loss += float(loss.item())

        icm_loss = self._update_icm(s_t, na_t, ns_t)
        return {"loss": total_loss / max(updates, 1), "epsilon": self.epsilon, "icm_loss": icm_loss}

    @torch.no_grad()
    def predict_fire_prob(self, states: torch.Tensor) -> torch.Tensor:
        self.q_net.eval()
        _, qd = self.q_net(states)
        return F.softmax(qd, dim=-1)[:, 1]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"q_net": self.q_net.state_dict(), "icm": self.icm.state_dict() if self.icm else None}, path)

    def load(self, path: Path) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        self.q_net.load_state_dict(ckpt["q_net"])
        self.tgt_net.load_state_dict(ckpt["q_net"])
        if self.icm is not None and ckpt.get("icm"):
            self.icm.load_state_dict(ckpt["icm"])


def build_drl_agent(algorithm: str, in_channels: int, device: str = "cpu", **kwargs) -> BaseDRLAgent:
    algo = algorithm.lower()
    registry = {
        "ppo": PPOAgent,
        "sac": DiscreteSACAgent,
        "a3c": A3CAgent,
        "dqn": DuelingDoubleDQNAgent,
    }
    if algo not in registry:
        raise ValueError(f"Unsupported algorithm '{algorithm}'. Expected one of {list(registry.keys())}.")
    return registry[algo](in_channels=in_channels, device=device, **kwargs)
