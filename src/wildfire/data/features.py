"""Physical terrain & fuel feature engineering for wildfire modeling."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np


BASE_WEATHER_CHANNELS = [
    "humidity",
    "wind_speed",
    "soil_temp",
    "soil_moisture",
    "rainfall",
    "ndmi",
    "dem",
]

TERRAIN_DERIVATIVE_CHANNELS = [
    "slope",
    "aspect_sin",
    "aspect_cos",
    "twi_proxy",
]

# Heuristic flammability prior by common ESA/MODIS LULC code ranges (scaled 0..1)
# Acts as a continuous fuel susceptibility channel alongside categorical encoding
DEFAULT_FUEL_PRIOR = {
    0: 0.0,   # Water / NoData
    1: 0.85,  # Evergreen Needleleaf / Dense Forest
    2: 0.75,  # Broadleaf Forest
    3: 0.80,  # Mixed Forest
    4: 0.90,  # Shrubland / Savanna
    5: 0.85,  # Grassland
    6: 0.45,  # Cropland
    7: 0.15,  # Urban / Built-up
    8: 0.05,  # Barren / Bare rock
    9: 0.10,  # Wetland
}


def compute_terrain_derivatives(
    dem: np.ndarray,
    pixel_size_m: float = 30.0,
) -> Dict[str, np.ndarray]:
    """
    Compute slope, aspect_sin, aspect_cos, and TWI proxy from DEM.
    Fills outside-shapefile NaNs using nearest valid interior elevation before np.gradient
    so polygon borders never produce artificial vertical cliffs.
    """
    from scipy.ndimage import distance_transform_edt

    dem_clean = dem.astype(np.float32, copy=True)
    invalid = ~np.isfinite(dem_clean)
    if invalid.all():
        zeros = np.zeros_like(dem_clean, dtype=np.float32)
        return {"slope": zeros, "aspect_sin": zeros, "aspect_cos": zeros, "twi_proxy": zeros}

    if invalid.any():
        indices = distance_transform_edt(invalid, return_distances=False, return_indices=True)
        dem_filled = dem_clean[tuple(indices)]
    else:
        dem_filled = dem_clean

    dy, dx = np.gradient(dem_filled, pixel_size_m)
    slope_rad = np.arctan(np.sqrt(dx * dx + dy * dy))
    slope_deg = np.degrees(slope_rad).astype(np.float32)

    aspect = np.arctan2(-dy, dx)
    aspect_sin = np.sin(aspect).astype(np.float32)
    aspect_cos = np.cos(aspect).astype(np.float32)

    valid_vals = dem_clean[~invalid]
    mean_dem = float(np.mean(valid_vals))
    std_dem = max(float(np.std(valid_vals)), 1.0)
    rel_elev = (dem_filled - mean_dem) / std_dem
    twi_proxy = (-np.log1p(np.tan(slope_rad)) - 0.5 * rel_elev).astype(np.float32)

    for arr in (slope_deg, aspect_sin, aspect_cos, twi_proxy):
        if invalid.any():
            arr[invalid] = np.nan

    return {
        "slope": slope_deg,
        "aspect_sin": aspect_sin,
        "aspect_cos": aspect_cos,
        "twi_proxy": twi_proxy,
    }


def encode_landcover_fuel(landcover: np.ndarray) -> np.ndarray:
    """Map categorical landcover codes to a continuous fuel flammability index in [0, 1]."""
    lc = np.nan_to_num(landcover, nan=0.0).astype(np.int32)
    fuel = np.full(lc.shape, 0.5, dtype=np.float32)
    for cls_id, weight in DEFAULT_FUEL_PRIOR.items():
        fuel[lc == cls_id] = weight
    # Handle 10-step ESA WorldCover codes (10=Tree, 20=Shrub, 30=Grass, 40=Crop, 50=Built, 60=Bare, 80=Water)
    esa_map = {10: 0.85, 20: 0.90, 30: 0.85, 40: 0.45, 50: 0.15, 60: 0.05, 80: 0.0, 90: 0.10, 95: 0.25}
    for cls_id, weight in esa_map.items():
        fuel[lc == cls_id] = weight
    return fuel


def get_feature_names(
    include_thermal: bool = False,
    include_terrain: bool = True,
    include_landcover: bool = True,
) -> List[str]:
    """Return ordered list of feature channel names."""
    names: List[str] = []
    if include_thermal:
        names.append("thermal")
    names.extend(BASE_WEATHER_CHANNELS)
    if include_terrain:
        names.extend(TERRAIN_DERIVATIVE_CHANNELS)
    if include_landcover:
        names.append("fuel_index")
    return names


def build_feature_stack(
    weather: Dict[str, np.ndarray],
    landcover: Optional[np.ndarray] = None,
    thermal: Optional[np.ndarray] = None,
    include_thermal: bool = False,
    include_terrain: bool = True,
    include_landcover: bool = True,
    pixel_size_m: float = 30.0,
) -> Tuple[np.ndarray, List[str]]:
    """Build a [C, H, W] float32 feature stack without target leakage by default."""
    ref_arr = next(iter(weather.values()))
    h, w = ref_arr.shape

    channels: Dict[str, np.ndarray] = {}
    if include_thermal:
        channels["thermal"] = thermal.astype(np.float32) if thermal is not None else np.zeros((h, w), dtype=np.float32)

    for name in BASE_WEATHER_CHANNELS:
        arr = weather.get(name)
        channels[name] = arr.astype(np.float32) if arr is not None else np.zeros((h, w), dtype=np.float32)

    if include_terrain:
        dem = channels["dem"]
        channels.update(compute_terrain_derivatives(dem, pixel_size_m=pixel_size_m))

    if include_landcover:
        if landcover is not None:
            channels["fuel_index"] = encode_landcover_fuel(landcover)
        else:
            channels["fuel_index"] = np.full((h, w), 0.5, dtype=np.float32)

    names = get_feature_names(
        include_thermal=include_thermal,
        include_terrain=include_terrain,
        include_landcover=include_landcover,
    )
    stack = np.stack([channels[n] for n in names], axis=0).astype(np.float32)
    return stack, names
