"""Geospatial exporters: Cloud Optimized GeoTIFFs (Risk, Binary, Confusion with colormaps) and WGS84 GeoJSON."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import rasterio
from rasterio.enums import Resampling as OverviewResampling
from rasterio.transform import Affine
from rasterio.warp import transform
from scipy.ndimage import label


def _resolve_geo_metadata(
    shape: Tuple[int, int],
    ref_raster_path: Optional[Path],
    crs: Optional[object],
    geo_transform: Optional[Affine],
) -> Tuple[object, Affine]:
    h, w = shape
    if ref_raster_path is not None and ref_raster_path.exists():
        with rasterio.open(ref_raster_path) as ref:
            out_crs = ref.crs
            out_transform = ref.transform
            if (ref.height, ref.width) != (h, w):
                sx = ref.width / float(w)
                sy = ref.height / float(h)
                out_transform = ref.transform @ Affine.scale(sx, sy)
            return out_crs, out_transform
    out_crs = crs or "EPSG:32649"
    out_transform = geo_transform or (Affine.translation(0, h) @ Affine.scale(30.0, -30.0))
    return out_crs, out_transform


def export_cog_raster(
    array: np.ndarray,
    ref_raster_path: Optional[Path],
    output_path: Path,
    crs: Optional[object] = None,
    geo_transform: Optional[Affine] = None,
    nodata: float = -9999.0,
    dtype: str = "float32",
    colormap: Optional[Dict[int, Tuple[int, int, int, int]]] = None,
) -> Path:
    """Write a tiled Cloud Optimized GeoTIFF with overviews and optional GIS colormap."""
    h, w = array.shape
    out_crs, out_transform = _resolve_geo_metadata((h, w), ref_raster_path, crs, geo_transform)

    is_uint8 = dtype == "uint8"
    nodata_val = int(nodata) if is_uint8 else float(nodata)

    profile = {
        "driver": "GTiff",
        "dtype": "uint8" if is_uint8 else "float32",
        "nodata": nodata_val,
        "width": w,
        "height": h,
        "count": 1,
        "crs": out_crs,
        "transform": out_transform,
        "compress": "lzw",
        "tiled": True,
        "blockxsize": 256,
        "blockysize": 256,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(output_path, "w", **profile) as dst:
        if is_uint8:
            dst.write(array.astype(np.uint8), 1)
            if colormap:
                dst.write_colormap(1, colormap)
        else:
            dst.write(np.nan_to_num(array, nan=nodata_val).astype(np.float32), 1)
        factors = [f for f in (2, 4, 8, 16) if min(h, w) // f >= 32]
        if factors:
            resamp = OverviewResampling.nearest if is_uint8 else OverviewResampling.average
            dst.build_overviews(factors, resamp)
            dst.update_tags(ns="rio_overview", resampling="nearest" if is_uint8 else "average")

    return output_path


def export_classification_cogs(
    risk_map: np.ndarray,
    ground_truth: np.ndarray,
    valid_mask: np.ndarray,
    threshold: float,
    ref_raster_path: Optional[Path],
    products_dir: Path,
) -> Dict[str, Path]:
    """
    Export all 3 GIS-ready COGs strictly masked to valid_mask:
      - wildfire_risk_cog.tif      (float32 probability [0..1], nodata=-9999)
      - wildfire_binary_cog.tif    (uint8 0=Safe, 1=Fire, nodata=255, with RGBA colormap)
      - wildfire_confusion_cog.tif (uint8 0=TN, 1=TP, 2=FP, 3=FN, nodata=255, with RGBA colormap)
    """
    products_dir.mkdir(parents=True, exist_ok=True)

    prob_arr = np.where(valid_mask, np.clip(risk_map, 0.0, 1.0), np.nan).astype(np.float32)
    risk_path = export_cog_raster(
        prob_arr, ref_raster_path, products_dir / "wildfire_risk_cog.tif", nodata=-9999.0, dtype="float32"
    )

    pred = (risk_map >= threshold) & valid_mask
    gt = (ground_truth > 0.5) & valid_mask

    binary_arr = np.full(risk_map.shape, 255, dtype=np.uint8)
    binary_arr[valid_mask] = 0
    binary_arr[pred] = 1
    binary_cmap = {
        0: (30, 41, 59, 140),     # Safe (slate)
        1: (239, 68, 68, 235),    # Fire risk (bright red)
    }
    binary_path = export_cog_raster(
        binary_arr,
        ref_raster_path,
        products_dir / "wildfire_binary_cog.tif",
        nodata=255,
        dtype="uint8",
        colormap=binary_cmap,
    )

    conf_arr = np.full(risk_map.shape, 255, dtype=np.uint8)
    conf_arr[valid_mask & (~pred) & (~gt)] = 0   # TN
    conf_arr[valid_mask & pred & gt] = 1         # TP
    conf_arr[valid_mask & pred & (~gt)] = 2      # FP
    conf_arr[valid_mask & (~pred) & gt] = 3      # FN
    conf_cmap = {
        0: (30, 41, 59, 120),     # TN: Slate
        1: (34, 197, 94, 240),    # TP: Emerald Green
        2: (245, 158, 11, 230),   # FP: Amber
        3: (239, 68, 68, 240),    # FN: Crimson Red
    }
    conf_path = export_cog_raster(
        conf_arr,
        ref_raster_path,
        products_dir / "wildfire_confusion_cog.tif",
        nodata=255,
        dtype="uint8",
        colormap=conf_cmap,
    )

    return {
        "risk_cog": risk_path,
        "binary_cog": binary_path,
        "confusion_cog": conf_path,
    }


def extract_hotspots_geojson(
    prob_map: np.ndarray,
    threshold: float,
    output_path: Path,
    ref_raster_path: Optional[Path] = None,
    min_pixels: int = 16,
    pixel_area_ha: float = 0.09,
) -> Path:
    """Cluster high-risk fire pixels into connected hotspots and export EPSG:4326 GeoJSON."""
    binary = prob_map >= threshold
    labeled, num_clusters = label(binary)

    out_crs = "EPSG:32649"
    out_transform = Affine.translation(0, prob_map.shape[0]) @ Affine.scale(30.0, -30.0)
    if ref_raster_path is not None and ref_raster_path.exists():
        with rasterio.open(ref_raster_path) as ref:
            out_crs = ref.crs
            sx = ref.width / float(prob_map.shape[1])
            sy = ref.height / float(prob_map.shape[0])
            out_transform = ref.transform @ Affine.scale(sx, sy)
            pixel_area_ha = abs(out_transform.a * out_transform.e) / 10_000.0

    features = []
    centroids_x, centroids_y, meta_list = [], [], []

    for cid in range(1, num_clusters + 1):
        ys, xs = np.where(labeled == cid)
        if len(ys) < min_pixels:
            continue
        cy, cx = float(np.mean(ys)), float(np.mean(xs))
        gx, gy = out_transform @ (cx, cy)
        centroids_x.append(gx)
        centroids_y.append(gy)
        probs = prob_map[ys, xs]
        meta_list.append(
            {
                "hotspot_id": int(cid),
                "pixel_count": int(len(ys)),
                "area_ha": round(float(len(ys) * pixel_area_ha), 3),
                "max_risk": round(float(np.max(probs)), 4),
                "mean_risk": round(float(np.mean(probs)), 4),
                "severity": "HIGH" if float(np.max(probs)) >= 0.85 else "MODERATE",
            }
        )

    if centroids_x:
        lons, lats = transform(out_crs, "EPSG:4326", centroids_x, centroids_y)
        for lon, lat, props in zip(lons, lats, meta_list):
            features.append(
                {
                    "type": "Feature",
                    "geometry": {"type": "Point", "coordinates": [float(lon), float(lat)]},
                    "properties": {**props, "lat": float(lat), "lon": float(lon)},
                }
            )

    geojson = {"type": "FeatureCollection", "features": features}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(geojson, f, indent=2)
    return output_path
