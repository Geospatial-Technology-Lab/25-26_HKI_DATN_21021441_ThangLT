"""External geospatial wildfire & weather data connectors (NASA FIRMS + Open-Meteo)."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import transform_bounds
import requests


def get_raster_wgs84_bbox(raster_path: Path) -> Tuple[float, float, float, float]:
    """Return (west, south, east, north) in EPSG:4326 for a GeoTIFF."""
    with rasterio.open(raster_path) as src:
        west, south, east, north = transform_bounds(src.crs, "EPSG:4326", *src.bounds)
    return float(west), float(south), float(east), float(north)


def fetch_open_meteo_wind_direction(
    raster_path: Path,
    start_date: str = "2024-03-01",
    end_date: str = "2024-03-07",
    timeout: int = 20,
) -> Dict[str, float]:
    """Fetch prevailing wind direction (deg) and speed (m/s) for the raster centroid via Open-Meteo."""
    west, south, east, north = get_raster_wgs84_bbox(raster_path)
    lat = 0.5 * (south + north)
    lon = 0.5 * (west + east)

    url = (
        "https://archive-api.open-meteo.com/v1/archive"
        f"?latitude={lat:.4f}&longitude={lon:.4f}"
        f"&start_date={start_date}&end_date={end_date}"
        "&daily=wind_speed_10m_max,wind_direction_10m_dominant"
        "&timezone=UTC"
    )
    resp = requests.get(url, timeout=timeout)
    resp.raise_for_status()
    data = resp.json().get("daily", {})
    dirs = [d for d in (data.get("wind_direction_10m_dominant") or []) if d is not None]
    speeds = [s for s in (data.get("wind_speed_10m_max") or []) if s is not None]

    # Circular mean for wind direction
    if dirs:
        rad = np.radians(dirs)
        mean_deg = float((np.degrees(np.arctan2(np.mean(np.sin(rad)), np.mean(np.cos(rad)))) + 360.0) % 360.0)
    else:
        mean_deg = 45.0

    return {
        "centroid_lat": lat,
        "centroid_lon": lon,
        "wind_direction_deg": mean_deg,
        "wind_speed_max_mean": float(np.mean(speeds)) if speeds else 5.0,
        "source": "open-meteo-archive",
    }


def fetch_nasa_firms_public_se_asia(
    raster_path: Path,
    save_path: Optional[Path] = None,
    timeout: int = 30,
) -> pd.DataFrame:
    """
    Keyless fallback fetching the public 7-day NASA FIRMS VIIRS SouthEast Asia feed
    and filtering detections strictly to the study raster's WGS84 bounding box.
    """
    west, south, east, north = get_raster_wgs84_bbox(raster_path)
    url = "https://firms.modaps.eosdis.nasa.gov/data/active_fire/suomi-npp-viirs-c2/csv/SUOMI_VIIRS_C2_SouthEast_Asia_7d.csv"
    resp = requests.get(url, timeout=timeout)
    resp.raise_for_status()
    df = pd.read_csv(io.StringIO(resp.text))
    if not df.empty and {"latitude", "longitude"}.issubset(df.columns):
        df = df[
            (df["longitude"] >= west)
            & (df["longitude"] <= east)
            & (df["latitude"] >= south)
            & (df["latitude"] <= north)
        ].reset_index(drop=True)
    if save_path is not None and not df.empty:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(save_path, index=False)
    return df


def fetch_nasa_firms_csv(
    raster_path: Path,
    map_key: Optional[str] = None,
    source: str = "VIIRS_SNPP_SP",
    day_range: int = 10,
    date: Optional[str] = None,
    save_path: Optional[Path] = None,
    timeout: int = 30,
) -> pd.DataFrame:
    """
    Download active fire hotspots from NASA FIRMS API for the raster bounding box.
    Uses MAP_KEY area API when provided, or falls back to the keyless 7-day SE Asia feed.
    """
    if not map_key:
        return fetch_nasa_firms_public_se_asia(raster_path, save_path=save_path, timeout=timeout)
    west, south, east, north = get_raster_wgs84_bbox(raster_path)
    area = f"{west:.4f},{south:.4f},{east:.4f},{north:.4f}"
    date_part = f"/{date}" if date else ""
    url = f"https://firms.modaps.eosdis.nasa.gov/api/area/csv/{map_key}/{source}/{area}/{day_range}{date_part}"

    resp = requests.get(url, timeout=timeout)
    resp.raise_for_status()
    df = pd.read_csv(io.StringIO(resp.text))
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(save_path, index=False)
    return df


def rasterize_firms_hotspots(
    firms_df: pd.DataFrame,
    raster_path: Path,
    buffer_pixels: int = 2,
    out_shape: Optional[Tuple[int, int]] = None,
) -> np.ndarray:
    """Project FIRMS lat/lon points onto the reference (or downsampled) GeoTIFF grid as a binary mask."""
    from rasterio.transform import Affine
    from rasterio.warp import transform
    from scipy.ndimage import binary_dilation

    with rasterio.open(raster_path) as src:
        height, width = out_shape if out_shape is not None else (src.height, src.width)
        dst_crs = src.crs
        sx = src.width / float(width)
        sy = src.height / float(height)
        ds_transform = src.transform @ Affine.scale(sx, sy)
        inv_transform = ~ds_transform

    mask = np.zeros((height, width), dtype=np.float32)
    if firms_df.empty or "latitude" not in firms_df.columns or "longitude" not in firms_df.columns:
        return mask

    xs, ys = transform("EPSG:4326", dst_crs, firms_df["longitude"].tolist(), firms_df["latitude"].tolist())
    for x_geo, y_geo in zip(xs, ys):
        col, row = inv_transform @ (x_geo, y_geo)
        r_idx, c_idx = int(round(row)), int(round(col))
        if 0 <= r_idx < height and 0 <= c_idx < width:
            mask[r_idx, c_idx] = 1.0

    if buffer_pixels > 0 and mask.any():
        mask = binary_dilation(mask > 0, iterations=buffer_pixels).astype(np.float32)
    return mask
