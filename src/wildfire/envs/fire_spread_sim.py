"""Physics-informed Cellular Automata Wildfire Spread Simulator with shapefile clipping & ember spotting."""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np


class FireSpreadSimulator:
    """
    Simulates anisotropic wildfire spread on a 2D patch using wind vector,
    terrain slope/aspect, fuel index (landcover), moisture (NDMI / soil moisture),
    shapefile boundary mask, fuel-dependent burn duration, and wind-driven spotting.

    Cell states:
        0 = unburned fuel
        1 = actively burning
        2 = burned out / ash
    """

    NEIGHBORS = [
        (-1, -1), (-1, 0), (-1, 1),
        (0, -1),           (0, 1),
        (1, -1),  (1, 0),  (1, 1),
    ]

    def __init__(
        self,
        fuel_index: np.ndarray,
        moisture_index: Optional[np.ndarray] = None,
        wind_speed: Optional[np.ndarray] = None,
        slope_deg: Optional[np.ndarray] = None,
        aspect_sin: Optional[np.ndarray] = None,
        aspect_cos: Optional[np.ndarray] = None,
        valid_mask: Optional[np.ndarray] = None,
        wind_direction_deg: float = 45.0,
        base_spread_prob: float = 0.24,
        wind_weight: float = 0.45,
        slope_weight: float = 0.30,
        moisture_weight: float = 0.35,
        burn_duration: int = 4,
        seed: int = 42,
    ) -> None:
        self.height, self.width = fuel_index.shape
        self.valid_mask = (
            valid_mask.astype(bool)
            if valid_mask is not None
            else np.ones((self.height, self.width), dtype=bool)
        )
        self.fuel = np.where(self.valid_mask, np.clip(fuel_index.astype(np.float32), 0.0, 1.0), 0.0)
        self.moisture = (
            np.clip(moisture_index.astype(np.float32), 0.0, 1.0)
            if moisture_index is not None
            else np.full((self.height, self.width), 0.3, dtype=np.float32)
        )
        self.wind_speed = (
            np.clip(wind_speed.astype(np.float32), 0.0, 1.0)
            if wind_speed is not None
            else np.full((self.height, self.width), 0.4, dtype=np.float32)
        )
        self.slope = (
            np.clip(slope_deg.astype(np.float32) / 45.0, 0.0, 1.0)
            if slope_deg is not None
            else np.zeros((self.height, self.width), dtype=np.float32)
        )
        self.aspect_sin = aspect_sin if aspect_sin is not None else np.zeros((self.height, self.width), dtype=np.float32)
        self.aspect_cos = aspect_cos if aspect_cos is not None else np.ones((self.height, self.width), dtype=np.float32)

        rad = np.radians((wind_direction_deg + 180.0) % 360.0)
        self.wind_vec = np.array([-np.cos(rad), np.sin(rad)], dtype=np.float32)

        self.base_spread_prob = base_spread_prob
        self.wind_weight = wind_weight
        self.slope_weight = slope_weight
        self.moisture_weight = moisture_weight
        self.burn_duration = burn_duration
        self.rng = np.random.default_rng(seed)

    def _cell_burn_duration(self, y: int, x: int) -> int:
        # Denser & drier fuel burns longer
        factor = 0.75 + 0.8 * float(self.fuel[y, x]) - 0.3 * float(self.moisture[y, x])
        return max(2, int(round(self.burn_duration * factor)))

    def simulate(
        self,
        ignition_points: List[Tuple[int, int]],
        steps: int = 80,
        suppression_mask: Optional[np.ndarray] = None,
    ) -> List[np.ndarray]:
        """Run spread simulation within valid_mask and return state grids [steps + 1, H, W]."""
        state = np.zeros((self.height, self.width), dtype=np.uint8)
        burn_timer = np.zeros((self.height, self.width), dtype=np.int16)

        for y, x in ignition_points:
            if 0 <= y < self.height and 0 <= x < self.width and self.valid_mask[y, x] and self.fuel[y, x] > 0.05:
                state[y, x] = 1
                burn_timer[y, x] = self._cell_burn_duration(y, x)

        history: List[np.ndarray] = [state.copy()]

        for _ in range(steps):
            burning = np.argwhere(state == 1)
            if len(burning) == 0:
                history.append(state.copy())
                continue

            next_state = state.copy()
            next_timer = burn_timer.copy()

            for y, x in burning:
                for dy, dx in self.NEIGHBORS:
                    ny, nx = y + dy, x + dx
                    if not (0 <= ny < self.height and 0 <= nx < self.width):
                        continue
                    if not self.valid_mask[ny, nx] or state[ny, nx] != 0:
                        continue
                    if suppression_mask is not None and suppression_mask[ny, nx]:
                        continue
                    if self.fuel[ny, nx] <= 0.05:
                        continue

                    step_vec = np.array([dy, dx], dtype=np.float32)
                    norm = float(np.linalg.norm(step_vec))
                    unit_dir = step_vec / norm

                    wind_align = float(np.dot(unit_dir, self.wind_vec))
                    wind_factor = 1.0 + self.wind_weight * self.wind_speed[ny, nx] * wind_align

                    upslope_vec = np.array([-self.aspect_cos[ny, nx], self.aspect_sin[ny, nx]], dtype=np.float32)
                    slope_align = float(np.dot(unit_dir, upslope_vec))
                    slope_factor = 1.0 + self.slope_weight * self.slope[ny, nx] * slope_align

                    moisture_damp = max(0.15, 1.0 - self.moisture_weight * float(self.moisture[ny, nx]))
                    dist_scale = 1.0 if norm <= 1.05 else 0.72

                    prob = (
                        self.base_spread_prob
                        * float(self.fuel[ny, nx])
                        * wind_factor
                        * slope_factor
                        * moisture_damp
                        * dist_scale
                    )
                    prob = float(np.clip(prob, 0.01, 0.95))

                    if self.rng.random() < prob:
                        next_state[ny, nx] = 1
                        next_timer[ny, nx] = self._cell_burn_duration(ny, nx)

                # Long-range ember spotting under high wind
                if self.wind_speed[y, x] > 0.65 and self.rng.random() < 0.06 * float(self.wind_speed[y, x]):
                    jump = int(self.rng.integers(2, 4))
                    sy = int(round(y + jump * self.wind_vec[0]))
                    sx = int(round(x + jump * self.wind_vec[1]))
                    if (
                        0 <= sy < self.height
                        and 0 <= sx < self.width
                        and self.valid_mask[sy, sx]
                        and next_state[sy, sx] == 0
                        and self.fuel[sy, sx] > 0.25
                        and self.moisture[sy, sx] < 0.6
                    ):
                        next_state[sy, sx] = 1
                        next_timer[sy, sx] = self._cell_burn_duration(sy, sx)

                next_timer[y, x] -= 1
                if next_timer[y, x] <= 0:
                    next_state[y, x] = 2

            state = next_state
            burn_timer = next_timer
            history.append(state.copy())

        return history
