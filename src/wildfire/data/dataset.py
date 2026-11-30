"""Spatial dataset loading, boundary masking, target generation, and PyTorch patch datasets."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import rasterio
from rasterio.transform import Affine
from rasterio.windows import Window

from wildfire.data.boundary import load_boundary_mask
from wildfire.data.features import build_feature_stack
from wildfire.data.scaler import RobustChannelScaler
from wildfire.data.splits import SpatialBlock, assign_block_splits


@dataclass
class PatchSample:
    features: np.ndarray    # [C, H, W], float32
    target: np.ndarray      # [H, W], float32 (0 or 1)
    valid_mask: np.ndarray  # [H, W], bool (inside study shapefile)
    y0: int
    x0: int
    split: str
    fire_ratio: float


def compute_target_mask(
    thermal: np.ndarray,
    valid_mask: np.ndarray,
    mode: str = "thermal_anomaly",
    thermal_quantile: float = 0.92,
    thermal_z_threshold: float = 1.5,
    firms_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Build binary fire/anomaly ground truth mask strictly within valid_mask."""
    t = thermal.astype(np.float32, copy=False)
    valid_vals = t[valid_mask]
    if valid_vals.size == 0:
        return np.zeros_like(t, dtype=np.float32)

    q_thresh = float(np.quantile(valid_vals, thermal_quantile))
    mean_v = float(np.mean(valid_vals))
    std_v = max(float(np.std(valid_vals)), 1e-6)
    z_thresh = mean_v + thermal_z_threshold * std_v
    thresh = max(q_thresh, z_thresh)
    thermal_target = ((t >= thresh) & valid_mask).astype(np.float32)

    if mode == "firms" and firms_mask is not None and firms_mask.any():
        return ((firms_mask > 0) & valid_mask).astype(np.float32)
    if mode == "hybrid" and firms_mask is not None and firms_mask.any():
        return (((thermal_target > 0) | (firms_mask > 0)) & valid_mask).astype(np.float32)
    return thermal_target


def generate_synthetic_scene(
    height: int = 384,
    width: int = 384,
    seed: int = 42,
) -> Tuple[np.ndarray, Dict[str, np.ndarray], np.ndarray]:
    """Generate a physically plausible synthetic multi-layer scene (including irregular boundary mask)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)

    dem = 300.0 + 180.0 * np.sin(xx / 45.0) * np.cos(yy / 55.0) + rng.normal(0, 5.0, (height, width))
    ndmi = 0.35 - 0.3 * np.sin(xx / 60.0 + 0.5) + rng.normal(0, 0.04, (height, width))
    humidity = 0.55 - 0.2 * np.cos(yy / 50.0) + rng.normal(0, 0.03, (height, width))
    wind_speed = 6.0 + 4.0 * np.sin((xx + yy) / 70.0) + rng.normal(0, 0.4, (height, width))
    soil_moisture = np.clip(0.35 + 0.2 * ndmi + rng.normal(0, 0.02, (height, width)), 0.02, 0.95)
    rainfall = np.clip(2.0 - 2.0 * soil_moisture + rng.normal(0, 0.2, (height, width)), 0.0, 20.0)
    soil_temp = 298.0 + 6.0 * (1.0 - soil_moisture) - 0.01 * dem + rng.normal(0, 0.6, (height, width))

    landcover = np.where(ndmi > 0.25, 1, np.where(ndmi > 0.05, 4, 6)).astype(np.uint8)

    risk_score = (
        0.4 * (soil_temp - soil_temp.mean()) / (soil_temp.std() + 1e-6)
        - 0.35 * (ndmi - ndmi.mean()) / (ndmi.std() + 1e-6)
        + 0.25 * (wind_speed - wind_speed.mean()) / (wind_speed.std() + 1e-6)
        + rng.normal(0, 0.25, (height, width))
    )
    thermal = (302.0 + 6.0 * risk_score).astype(np.float32)

    weather = {
        "humidity": np.clip(humidity * 0.015, 0.001, 0.03).astype(np.float32),
        "wind_speed": np.clip(wind_speed, 0.1, 30.0).astype(np.float32),
        "soil_temp": soil_temp.astype(np.float32),
        "soil_moisture": (soil_moisture * 8.0).astype(np.float32),
        "rainfall": rainfall.astype(np.float32),
        "ndmi": np.clip(ndmi, -1.0, 1.0).astype(np.float32),
        "dem": dem.astype(np.float32),
    }
    return thermal, weather, landcover


def read_windowed_rasters(
    thermal_path: Path,
    weather_paths: Dict[str, Path],
    landcover_path: Optional[Path] = None,
    boundary_vector: Optional[Path] = None,
    window: Optional[Window] = None,
    stride_downsample: int = 1,
) -> Tuple[np.ndarray, Dict[str, np.ndarray], Optional[np.ndarray], np.ndarray]:
    """
    Read thermal, weather, and landcover rasters clipped strictly to the study boundary mask.
    Pixels outside the study shapefile polygon are masked to NaN (never 0.0) to prevent DEM cliffs.
    """
    def _read_one(path: Path, is_lc: bool = False):
        with rasterio.open(path) as src:
            if window is not None:
                h = max(1, int(window.height) // stride_downsample)
                w = max(1, int(window.width) // stride_downsample)
                arr = src.read(1, window=window, out_shape=(h, w))
                win_tf = src.window_transform(window)
                sx = window.width / float(w)
                sy = window.height / float(h)
            else:
                h = max(1, src.height // stride_downsample)
                w = max(1, src.width // stride_downsample)
                arr = src.read(1, out_shape=(h, w))
                win_tf = src.transform
                sx = src.width / float(w)
                sy = src.height / float(h)
            ds_tf = win_tf @ Affine.scale(sx, sy)
            return arr.astype(np.uint8 if is_lc else np.float32), src.nodata, ds_tf, src.crs

    thermal, th_nodata, ds_tf, crs = _read_one(thermal_path)
    valid_mask = np.isfinite(thermal) & (thermal > 0)
    if th_nodata is not None and np.isfinite(th_nodata):
        valid_mask &= ~np.isclose(thermal, float(th_nodata))

    if boundary_vector is not None and boundary_vector.exists():
        vec_mask = load_boundary_mask(boundary_vector, thermal.shape, ds_tf, crs)
        if vec_mask is not None:
            valid_mask &= vec_mask

    weather: Dict[str, np.ndarray] = {}
    for name, p in weather_paths.items():
        if not p.exists():
            continue
        arr, nd, _, _ = _read_one(p)
        arr[~np.isfinite(arr)] = np.nan
        if nd is not None and np.isfinite(nd):
            arr[np.isclose(arr, float(nd))] = np.nan
        arr[np.abs(arr) > 1e10] = np.nan
        # Enforce strict shapefile polygon clipping on all weather & DEM layers
        arr[~valid_mask] = np.nan
        weather[name] = arr

    if "dem" in weather:
        # Exclude pixels with missing DEM (<= 0m nodata artifact)
        dem_valid = np.isfinite(weather["dem"]) & (weather["dem"] > 0)
        valid_mask &= dem_valid
        for name in weather:
            weather[name][~valid_mask] = np.nan

    landcover: Optional[np.ndarray] = None
    if landcover_path is not None and landcover_path.exists():
        landcover, lc_nd, _, _ = _read_one(landcover_path, is_lc=True)
        landcover[~valid_mask] = 0
        if lc_nd is not None:
            valid_mask &= landcover != int(lc_nd)

    return thermal, weather, landcover, valid_mask


def prepare_spatial_datasets(
    thermal: np.ndarray,
    weather: Dict[str, np.ndarray],
    landcover: Optional[np.ndarray],
    valid_mask: np.ndarray,
    cfg: dict,
    firms_mask: Optional[np.ndarray] = None,
    pixel_size_m: float = 30.0,
) -> Tuple[Dict[str, List[PatchSample]], RobustChannelScaler, List[str], List[SpatialBlock], np.ndarray]:
    """
    Build leak-free feature stack, fit scaler strictly on valid Train shapefile pixels,
    compute targets, and extract non-overlapping train/val/test patches.
    """
    data_cfg = cfg["data"]
    feat_cfg = cfg["features"]
    split_cfg = data_cfg["spatial_split"]
    tgt_cfg = data_cfg["target"]

    include_thermal = bool(data_cfg.get("include_thermal_input", False))
    include_terrain = bool(feat_cfg.get("include_terrain_derivatives", True))
    include_lc = bool(feat_cfg.get("include_landcover_features", True))

    stack, feature_names = build_feature_stack(
        weather=weather,
        landcover=landcover,
        thermal=thermal if include_thermal else None,
        include_thermal=include_thermal,
        include_terrain=include_terrain,
        include_landcover=include_lc,
        pixel_size_m=pixel_size_m,
    )

    h, w = thermal.shape
    split_masks, blocks = assign_block_splits(
        height=h,
        width=w,
        block_rows=int(split_cfg["block_rows"]),
        block_cols=int(split_cfg["block_cols"]),
        val_ratio=float(split_cfg["val_ratio"]),
        test_ratio=float(split_cfg["test_ratio"]),
        seed=int(cfg["project"]["seed"]),
    )

    train_valid_mask = valid_mask & split_masks["train"]
    if not train_valid_mask.any():
        train_valid_mask = valid_mask

    raw_dict = {name: stack[idx] for idx, name in enumerate(feature_names)}
    clip_bounds = {k: tuple(v) for k, v in (data_cfg.get("clip_bounds") or {}).items()}
    q = tuple(data_cfg.get("robust_quantiles", [0.01, 0.99]))
    scaler = RobustChannelScaler(quantiles=(float(q[0]), float(q[1])))
    scaler.fit(raw_dict, valid_mask=train_valid_mask, clip_bounds=clip_bounds)
    scaled_stack = scaler.transform_stack(stack, feature_names, valid_mask=valid_mask)

    target_map = compute_target_mask(
        thermal=thermal,
        valid_mask=valid_mask,
        mode=str(tgt_cfg.get("mode", "thermal_anomaly")),
        thermal_quantile=float(tgt_cfg.get("thermal_quantile", 0.92)),
        thermal_z_threshold=float(tgt_cfg.get("thermal_z_threshold", 1.5)),
        firms_mask=firms_mask,
    )

    patch_size = int(data_cfg.get("patch_size", 64))
    stride = int(data_cfg.get("stride", 32))
    splits: Dict[str, List[PatchSample]] = {"train": [], "val": [], "test": []}

    for y0 in range(0, h - patch_size + 1, stride):
        for x0 in range(0, w - patch_size + 1, stride):
            y1, x1 = y0 + patch_size, x0 + patch_size
            v_patch = valid_mask[y0:y1, x0:x1]
            if np.mean(v_patch) < 0.5:
                continue

            assigned_split = None
            for sp_name in ("train", "val", "test"):
                if np.mean(split_masks[sp_name][y0:y1, x0:x1]) >= 0.9:
                    assigned_split = sp_name
                    break
            if assigned_split is None:
                continue

            t_patch = target_map[y0:y1, x0:x1].astype(np.float32)
            fire_ratio = float(np.sum(t_patch[v_patch]) / max(int(np.sum(v_patch)), 1))
            splits[assigned_split].append(
                PatchSample(
                    features=scaled_stack[:, y0:y1, x0:x1].copy(),
                    target=t_patch,
                    valid_mask=v_patch.copy(),
                    y0=y0,
                    x0=x0,
                    split=assigned_split,
                    fire_ratio=fire_ratio,
                )
            )

    return splits, scaler, feature_names, blocks, target_map
