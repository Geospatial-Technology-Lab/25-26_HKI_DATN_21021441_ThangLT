"""Unified robust channel-wise normalization shared across train, eval, and tiled inference."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class ChannelStats:
    low: float
    high: float
    median: float

    def transform(self, arr: np.ndarray, valid_mask: Optional[np.ndarray] = None) -> np.ndarray:
        out = arr.astype(np.float32, copy=True)
        invalid = ~np.isfinite(out)
        if invalid.any():
            out[invalid] = self.median
        span = self.high - self.low
        if span < 1e-8:
            res = np.zeros_like(out, dtype=np.float32)
        else:
            clipped = np.clip(out, self.low, self.high)
            res = (2.0 * (clipped - self.low) / span - 1.0).astype(np.float32)
        if valid_mask is not None:
            res[~valid_mask] = 0.0
        return res


@dataclass
class RobustChannelScaler:
    """Fits percentile bounds on training pixels only and maps every channel into [-1, 1]."""

    quantiles: Tuple[float, float] = (0.01, 0.99)
    channel_names: List[str] = field(default_factory=list)
    stats: Dict[str, ChannelStats] = field(default_factory=dict)

    def fit(
        self,
        channels: Dict[str, np.ndarray],
        valid_mask: Optional[np.ndarray] = None,
        clip_bounds: Optional[Dict[str, Tuple[float, float]]] = None,
    ) -> "RobustChannelScaler":
        clip_bounds = clip_bounds or {}
        q_lo, q_hi = self.quantiles
        self.channel_names = list(channels.keys())
        self.stats = {}

        for name, arr in channels.items():
            vals = arr.astype(np.float32, copy=False)
            mask = np.isfinite(vals)
            if valid_mask is not None:
                mask = mask & valid_mask
            if name in clip_bounds:
                lo_b, hi_b = clip_bounds[name]
                mask = mask & (vals >= lo_b) & (vals <= hi_b)

            valid_vals = vals[mask]
            if valid_vals.size == 0:
                self.stats[name] = ChannelStats(low=0.0, high=1.0, median=0.0)
                continue

            # Subsample large rasters for fast deterministic quantile fitting
            if valid_vals.size > 1_000_000:
                step = valid_vals.size // 1_000_000
                valid_vals = valid_vals[::step]

            lo = float(np.quantile(valid_vals, q_lo))
            hi = float(np.quantile(valid_vals, q_hi))
            med = float(np.median(valid_vals))
            if hi - lo < 1e-8:
                lo = float(np.min(valid_vals))
                hi = float(np.max(valid_vals))
            self.stats[name] = ChannelStats(low=lo, high=hi, median=med)

        return self

    def transform_dict(self, channels: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        return {name: self.stats[name].transform(arr) for name, arr in channels.items() if name in self.stats}

    def transform_stack(
        self,
        stack: np.ndarray,
        names: Sequence[str],
        valid_mask: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Transform [C, H, W] stack; zero-centers outside-shapefile pixels when valid_mask is provided."""
        out = np.empty_like(stack, dtype=np.float32)
        for idx, name in enumerate(names):
            if name in self.stats:
                out[idx] = self.stats[name].transform(stack[idx], valid_mask=valid_mask)
            else:
                ch = np.nan_to_num(stack[idx], nan=0.0).astype(np.float32)
                if valid_mask is not None:
                    ch[~valid_mask] = 0.0
                out[idx] = ch
        return out

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "quantiles": list(self.quantiles),
            "channel_names": self.channel_names,
            "stats": {
                k: {"low": v.low, "high": v.high, "median": v.median}
                for k, v in self.stats.items()
            },
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    @classmethod
    def load(cls, path: Path) -> "RobustChannelScaler":
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        stats = {
            k: ChannelStats(low=v["low"], high=v["high"], median=v["median"])
            for k, v in payload["stats"].items()
        }
        q = tuple(payload["quantiles"])
        return cls(quantiles=(float(q[0]), float(q[1])), channel_names=payload["channel_names"], stats=stats)
