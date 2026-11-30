"""Multi-Scale Active UAV Wildfire Patrol Environment + Vectorized Rollout Pool."""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple, Union

import gymnasium as gym
from gymnasium import spaces
import numpy as np
from scipy.ndimage import distance_transform_edt, uniform_filter


DEFAULT_COARSE_KERNELS: Tuple[int, ...] = (5, 15)


def build_multiscale_feature_map(
    feature_stack: np.ndarray,
    coarse_kernels: Sequence[int] = DEFAULT_COARSE_KERNELS,
    coarse_kernel: Optional[int] = None,
) -> np.ndarray:
    """
    Precompute [(1 + len(coarse_kernels)) * C, H, W] stack combining fine pixel-level features
    with 5x5 local and 15x15 wide-area regional context (3-scale terrain/weather pyramid).
    """
    kernels = (coarse_kernel,) if coarse_kernel is not None else tuple(coarse_kernels)
    base = feature_stack.astype(np.float32, copy=False)
    scales = [base]
    for k in kernels:
        scales.append(uniform_filter(base, size=(1, int(k), int(k)), mode="nearest").astype(np.float32))
    return np.concatenate(scales, axis=0)


class ActiveWildfirePatrolEnv(gym.Env):
    """
    Multi-scale sequential UAV patrol environment with factored Navigation + Fire Detection:
        Action (Discrete 8):
            nav = action % 4  -> 0: Up, 1: Down, 2: Left, 3: Right (no stationary Hover)
            det = action // 4 -> 0: Safe, 1: Flag Hotspot (Predict Fire)
        Also accepts (nav, det) tuple in step().

    Observation [2 * C + 3, P, P]:
        - 0..C-1       : fine local features
        - C..2C-1      : regional smoothed context features
        - 2C + 0       : local visited mask
        - 2C + 1       : local flagged-fire mask
        - 2C + 2       : remaining step budget ratio
    """

    metadata = {"render_modes": ["rgb_array"]}

    NAV_DELTAS = {
        0: (-1, 0),  # Up
        1: (1, 0),   # Down
        2: (0, -1),  # Left
        3: (0, 1),   # Right
    }
    NAV_NAMES = ["Up", "Down", "Left", "Right"]

    def __init__(
        self,
        feature_stack: np.ndarray,
        ground_truth: np.ndarray,
        valid_mask: Optional[np.ndarray] = None,
        start_pos: Optional[Tuple[int, int]] = None,
        obs_patch_size: int = 11,
        max_steps: int = 160,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__()
        if feature_stack.ndim != 3:
            raise ValueError(f"Expected [C, H, W] feature_stack, got shape {feature_stack.shape}")

        self.raw_stack = feature_stack.astype(np.float32, copy=False)
        self.base_channels, self.height, self.width = self.raw_stack.shape
        self.ms_stack = build_multiscale_feature_map(self.raw_stack)
        self.ms_channels = self.ms_stack.shape[0]
        self.num_channels = self.ms_channels + 3  # + visited, predicted, budget_ratio

        self.valid_mask = (
            valid_mask.astype(bool)
            if valid_mask is not None
            else np.ones((self.height, self.width), dtype=bool)
        )
        self.ground_truth = (ground_truth > 0.5) & self.valid_mask
        self.obs_patch_size = obs_patch_size
        self.half_patch = obs_patch_size // 2
        self.max_steps = max_steps
        self.rng = np.random.default_rng(seed)

        self.padded_ms = np.pad(
            self.ms_stack,
            ((0, 0), (self.half_patch, self.half_patch), (self.half_patch, self.half_patch)),
            mode="edge",
        )

        self.start_pos = start_pos
        self.action_space = spaces.Discrete(8)
        self.observation_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(self.num_channels, obs_patch_size, obs_patch_size),
            dtype=np.float32,
        )

        self.current_pos: Tuple[int, int] = (self.height // 2, self.width // 2)
        self.step_count = 0
        self.visited = np.zeros((self.height, self.width), dtype=bool)
        self.predictions = np.zeros((self.height, self.width), dtype=bool)
        self.evaluated = np.zeros((self.height, self.width), dtype=bool)
        # Trajectory entries: (y, x, nav, det, reward, is_fire)
        self.trajectory: List[Tuple[int, int, int, int, float, bool]] = []
        self.tp = 0
        self.fp = 0
        self.fn = 0
        self.tn = 0
        self._dist_map = np.ones((self.height, self.width), dtype=np.float32)
        self._fire_hits_since_edt = 0

    def _update_unflagged_distance_map(self) -> None:
        remaining = self.ground_truth & (~self.evaluated)
        if remaining.any():
            dist = distance_transform_edt(~remaining).astype(np.float32)
            max_d = max(float(dist.max()), 1.0)
            self._dist_map = dist / max_d
        else:
            self._dist_map.fill(1.0)

    def valid_nav_mask(self, prefer_unvisited: bool = True) -> np.ndarray:
        """
        Boolean mask [4] preventing the UAV from exiting valid_mask shapefile bounds
        and avoiding 2-cell oscillation loops by preferring unvisited neighbors when available.
        """
        y, x = self.current_pos
        in_bounds = np.zeros(4, dtype=bool)
        unvisited = np.zeros(4, dtype=bool)
        for nav in range(4):
            dy, dx = self.NAV_DELTAS[nav]
            ny, nx = y + dy, x + dx
            if 0 <= ny < self.height and 0 <= nx < self.width and self.valid_mask[ny, nx]:
                in_bounds[nav] = True
                if not self.visited[ny, nx]:
                    unvisited[nav] = True

        if prefer_unvisited and unvisited.any():
            return unvisited
        if in_bounds.any():
            # Prevent immediate backtracking to previous position if other valid moves exist
            if len(self.trajectory) > 0 and int(in_bounds.sum()) > 1:
                prev_y, prev_x = self.trajectory[-1][0], self.trajectory[-1][1]
                no_backtrack = in_bounds.copy()
                for nav in range(4):
                    dy, dx = self.NAV_DELTAS[nav]
                    if (y + dy, x + dx) == (prev_y, prev_x):
                        no_backtrack[nav] = False
                if no_backtrack.any():
                    return no_backtrack
            return in_bounds
        return np.ones(4, dtype=bool)

    def _get_obs(self, pos: Tuple[int, int]) -> np.ndarray:
        y, x = pos
        h = self.half_patch
        py, px = y + h, x + h

        obs = np.empty((self.num_channels, self.obs_patch_size, self.obs_patch_size), dtype=np.float32)
        obs[: self.ms_channels] = self.padded_ms[:, py - h : py + h + 1, px - h : px + h + 1]

        vis_pad = np.pad(self.visited.astype(np.float32), h, mode="constant", constant_values=0.0)
        pred_pad = np.pad(self.predictions.astype(np.float32), h, mode="constant", constant_values=0.0)
        obs[self.ms_channels] = vis_pad[py - h : py + h + 1, px - h : px + h + 1]
        obs[self.ms_channels + 1] = pred_pad[py - h : py + h + 1, px - h : px + h + 1]
        obs[self.ms_channels + 2].fill(max(0.0, 1.0 - self.step_count / max(self.max_steps, 1)))
        return obs

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[dict] = None,
    ) -> Tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        self.step_count = 0
        self.visited.fill(False)
        self.predictions.fill(False)
        self.evaluated.fill(False)
        self.trajectory.clear()
        self.tp = 0
        self.fp = 0
        self.fn = 0
        self.tn = 0
        self._fire_hits_since_edt = 0
        self._update_unflagged_distance_map()

        valid_coords = np.argwhere(self.valid_mask)
        if self.start_pos is not None and self.valid_mask[self.start_pos]:
            self.current_pos = self.start_pos
        else:
            fire_coords = np.argwhere(self.ground_truth)
            if len(fire_coords) > 0 and self.rng.random() < 0.65:
                idx = int(self.rng.integers(0, len(fire_coords)))
                fy, fx = fire_coords[idx]
                oy = int(np.clip(fy + self.rng.integers(-5, 6), 0, self.height - 1))
                ox = int(np.clip(fx + self.rng.integers(-5, 6), 0, self.width - 1))
                self.current_pos = (oy, ox) if self.valid_mask[oy, ox] else (int(fy), int(fx))
            elif len(valid_coords) > 0:
                idx = int(self.rng.integers(0, len(valid_coords)))
                self.current_pos = (int(valid_coords[idx][0]), int(valid_coords[idx][1]))
            else:
                self.current_pos = (self.height // 2, self.width // 2)

        self.visited[self.current_pos] = True
        return self._get_obs(self.current_pos), {
            "position": self.current_pos,
            "nav_mask": self.valid_nav_mask(),
        }

    def step(
        self, action: Union[int, Tuple[int, int], Sequence[int]]
    ) -> Tuple[np.ndarray, float, bool, bool, dict]:
        if isinstance(action, (tuple, list, np.ndarray)):
            nav = int(action[0]) % 4
            det = int(action[1]) % 2
        else:
            act_int = int(action)
            nav = act_int % 4
            det = (act_int // 4) % 2

        y, x = self.current_pos
        is_fire = bool(self.ground_truth[y, x])
        det_reward = 0.0
        nav_reward = -0.02

        # 1. Pure RL Detection Reward on current cell (evaluated once per cell, well-conditioned scale)
        if not self.evaluated[y, x]:
            self.evaluated[y, x] = True
            if det == 1:
                self.predictions[y, x] = True
                if is_fire:
                    self.tp += 1
                    det_reward = 1.6
                    self._fire_hits_since_edt += 1
                else:
                    self.fp += 1
                    det_reward = -0.5
            else:
                if is_fire:
                    self.fn += 1
                    det_reward = -1.4
                    self._fire_hits_since_edt += 1
                else:
                    self.tn += 1
                    det_reward = 0.1

            if self._fire_hits_since_edt >= 4:
                self._fire_hits_since_edt = 0
                self._update_unflagged_distance_map()

        # 2. Navigation Reward (active fire-front pursuit + exploration)
        dy, dx = self.NAV_DELTAS[nav]
        ny, nx = y + dy, x + dx
        if 0 <= ny < self.height and 0 <= nx < self.width and self.valid_mask[ny, nx]:
            new_pos = (ny, nx)
            prev_d = self._dist_map[y, x]
            next_d = self._dist_map[ny, nx]
            nav_reward += 1.2 * float(prev_d - next_d)
            if not self.visited[ny, nx]:
                nav_reward += 0.25
                self.visited[ny, nx] = True
            else:
                nav_reward -= 0.12  # Discourage oscillation loops
        else:
            new_pos = (y, x)
            nav_reward -= 0.4

        total_reward = float(det_reward + nav_reward)
        self.current_pos = new_pos
        self.step_count += 1
        self.trajectory.append((y, x, nav, det, total_reward, is_fire))

        truncated = self.step_count >= self.max_steps
        terminated = False

        info = {
            "position": self.current_pos,
            "tp": self.tp,
            "fp": self.fp,
            "fn": self.fn,
            "tn": self.tn,
            "det_reward": float(det_reward),
            "nav_reward": float(nav_reward),
            "step": self.step_count,
            "is_fire": bool(self.ground_truth[new_pos[0], new_pos[1]]),
            "nav_mask": self.valid_nav_mask(),
        }
        return self._get_obs(self.current_pos), total_reward, terminated, truncated, info


class VectorizedPatrolEnv:
    """Synchronous batched pool of N ActiveWildfirePatrolEnv instances for fast GPU RL rollouts."""

    def __init__(
        self,
        patches,
        num_envs: int = 32,
        obs_patch_size: int = 11,
        max_steps: int = 160,
        seed: int = 42,
    ) -> None:
        self.patches = patches
        self.num_envs = num_envs
        self.obs_patch_size = obs_patch_size
        self.max_steps = max_steps
        self.rng = np.random.default_rng(seed)

        weights = np.array([max(p.fire_ratio, 0.02) for p in patches], dtype=np.float64)
        self.weights = weights / weights.sum()

        self.envs: List[ActiveWildfirePatrolEnv] = []
        for i in range(num_envs):
            p = self._pick_patch()
            self.envs.append(
                ActiveWildfirePatrolEnv(
                    feature_stack=p.features,
                    ground_truth=p.target,
                    valid_mask=p.valid_mask,
                    obs_patch_size=obs_patch_size,
                    max_steps=max_steps,
                    seed=seed + i,
                )
            )
        self.num_channels = self.envs[0].num_channels

    def _pick_patch(self):
        idx = int(self.rng.choice(len(self.patches), p=self.weights))
        return self.patches[idx]

    def reset(self) -> Tuple[np.ndarray, np.ndarray]:
        obs_list, mask_list = [], []
        for i, env in enumerate(self.envs):
            obs, info = env.reset(seed=int(self.rng.integers(0, 1_000_000)))
            obs_list.append(obs)
            mask_list.append(info["nav_mask"])
        return np.stack(obs_list, axis=0), np.stack(mask_list, axis=0)

    def step(
        self, nav_actions: np.ndarray, det_actions: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        obs_list, rew_list, det_rew_list, done_list, mask_list = [], [], [], [], []
        ep_rewards = []
        for i, env in enumerate(self.envs):
            obs, rew, term, trunc, info = env.step((int(nav_actions[i]), int(det_actions[i])))
            done = term or trunc
            det_rew_list.append(info["det_reward"])
            rew_list.append(rew)
            done_list.append(done)
            if done:
                ep_rewards.append(sum(t[4] for t in env.trajectory))
                p = self._pick_patch()
                new_env = ActiveWildfirePatrolEnv(
                    feature_stack=p.features,
                    ground_truth=p.target,
                    valid_mask=p.valid_mask,
                    obs_patch_size=self.obs_patch_size,
                    max_steps=self.max_steps,
                    seed=int(self.rng.integers(0, 1_000_000)),
                )
                obs, info = new_env.reset()
                self.envs[i] = new_env
            obs_list.append(obs)
            mask_list.append(info["nav_mask"])

        return (
            np.stack(obs_list, axis=0),
            np.asarray(rew_list, dtype=np.float32),
            np.asarray(det_rew_list, dtype=np.float32),
            np.asarray(done_list, dtype=bool),
            np.stack(mask_list, axis=0),
            np.asarray(ep_rewards, dtype=np.float32),
        )
