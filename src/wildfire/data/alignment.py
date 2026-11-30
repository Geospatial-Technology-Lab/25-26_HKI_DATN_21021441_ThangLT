"""Memory-safe, physically sound GeoTIFF alignment with proper resampling and NoData masking."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import rasterio
from rasterio.warp import Resampling, reproject


NODATA_FLOAT = -9999.0
NODATA_UINT8 = 255


def _mask_invalid(arr: np.ndarray, nodata: Optional[float], clip_range: Optional[Tuple[float, float]] = None) -> np.ndarray:
    """Convert nodata, non-finite, and physically impossible sentinel values to NaN."""
    out = arr.astype(np.float32, copy=True)
    out[~np.isfinite(out)] = np.nan
    if nodata is not None and np.isfinite(nodata):
        out[np.isclose(out, float(nodata), rtol=1e-5, atol=1e-6)] = np.nan
    # Filter common GIS sentinel values like -9999, -3.4e38, 3.4e38
    out[np.abs(out) > 1e10] = np.nan
    if clip_range is not None:
        lo, hi = clip_range
        out[(out < lo) | (out > hi)] = np.nan
    return out


def align_raster_to_reference(
    src_path: Path,
    dst_path: Path,
    ref_profile: dict,
    is_categorical: bool = False,
    clip_range: Optional[Tuple[float, float]] = None,
) -> dict:
    """Reproject a single raster onto the reference grid with appropriate resampling."""
    resampling = Resampling.nearest if is_categorical else Resampling.bilinear
    dst_nodata = NODATA_UINT8 if is_categorical else NODATA_FLOAT
    dst_dtype = np.uint8 if is_categorical else np.float32

    with rasterio.open(src_path) as src:
        src_data = src.read(1)
        src_shape = src_data.shape
        src_nodata = src.nodata

        if is_categorical:
            src_clean = src_data.astype(np.int32, copy=False)
            src_arr = np.where((src_clean < 0) | (src_clean > 250), NODATA_UINT8, src_clean).astype(np.uint8)
            src_nodata_val = NODATA_UINT8 if src_nodata is None else int(src_nodata)
            dst_arr = np.full((ref_profile["height"], ref_profile["width"]), NODATA_UINT8, dtype=np.uint8)
        else:
            src_arr = _mask_invalid(src_data, src_nodata, clip_range=None)
            src_nodata_val = np.nan
            dst_arr = np.full((ref_profile["height"], ref_profile["width"]), np.nan, dtype=np.float32)

        reproject(
            source=src_arr,
            destination=dst_arr,
            src_transform=src.transform,
            src_crs=src.crs,
            src_nodata=src_nodata_val,
            dst_transform=ref_profile["transform"],
            dst_crs=ref_profile["crs"],
            dst_nodata=dst_nodata if is_categorical else np.nan,
            resampling=resampling,
        )

    if not is_categorical:
        if clip_range is not None:
            lo, hi = clip_range
            dst_arr = np.where(np.isfinite(dst_arr), np.clip(dst_arr, lo, hi), np.nan)
        valid = dst_arr[np.isfinite(dst_arr)]
        stats = {
            "min": float(np.min(valid)) if valid.size else 0.0,
            "max": float(np.max(valid)) if valid.size else 0.0,
            "mean": float(np.mean(valid)) if valid.size else 0.0,
            "valid_ratio": float(valid.size / dst_arr.size),
        }
        out_to_write = np.where(np.isfinite(dst_arr), dst_arr, NODATA_FLOAT).astype(np.float32)
    else:
        valid = dst_arr[dst_arr != NODATA_UINT8]
        stats = {
            "unique_classes": [int(v) for v in np.unique(valid)[:30]],
            "valid_ratio": float(valid.size / dst_arr.size),
        }
        out_to_write = dst_arr

    out_profile = ref_profile.copy()
    out_profile.update(
        driver="GTiff",
        dtype="uint8" if is_categorical else "float32",
        nodata=dst_nodata,
        count=1,
        compress="lzw",
        tiled=True,
        blockxsize=256,
        blockysize=256,
    )

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(dst_path, "w", **out_profile) as dst:
        dst.write(out_to_write, 1)

    return {
        "src_path": str(src_path),
        "dst_path": str(dst_path),
        "src_shape": list(src_shape),
        "dst_shape": [ref_profile["height"], ref_profile["width"]],
        "resampling": "nearest" if is_categorical else "bilinear",
        **stats,
    }


def align_all_rasters(
    thermal_ref_path: Path,
    landcover_raw_path: Path,
    weather_raw_paths: Dict[str, Path],
    landcover_aligned_path: Path,
    weather_aligned_paths: Dict[str, Path],
    clip_bounds: Optional[Dict[str, Tuple[float, float]]] = None,
    report_path: Optional[Path] = None,
) -> Dict[str, dict]:
    """Align landcover and all weather rasters to the thermal reference grid."""
    clip_bounds = clip_bounds or {}
    with rasterio.open(thermal_ref_path) as ref:
        ref_profile = {
            "crs": ref.crs,
            "transform": ref.transform,
            "width": ref.width,
            "height": ref.height,
        }

    report: Dict[str, dict] = {
        "reference": {
            "path": str(thermal_ref_path),
            "crs": str(ref_profile["crs"]),
            "shape": [ref_profile["height"], ref_profile["width"]],
        },
        "layers": {},
    }

    if landcover_raw_path.exists():
        report["layers"]["landcover"] = align_raster_to_reference(
            landcover_raw_path,
            landcover_aligned_path,
            ref_profile,
            is_categorical=True,
        )

    for name, src_path in weather_raw_paths.items():
        if not src_path.exists():
            continue
        dst_path = weather_aligned_paths[name]
        bounds = tuple(clip_bounds[name]) if name in clip_bounds else None
        report["layers"][name] = align_raster_to_reference(
            src_path,
            dst_path,
            ref_profile,
            is_categorical=False,
            clip_range=bounds,  # type: ignore[arg-type]
        )

    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

    return report
