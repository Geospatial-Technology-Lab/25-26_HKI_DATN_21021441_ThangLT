"""Study boundary polygon extraction and GeoJSON/raster mask utilities."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np
import rasterio
from rasterio.features import geometry_mask, shapes
from rasterio.transform import Affine
from rasterio.warp import transform_geom


def extract_boundary_geojson(
    ref_raster_path: Path,
    output_geojson: Path,
    downsample: int = 16,
    min_vertices: int = 4,
) -> Path:
    """
    Extract the valid study-area boundary polygon from a reference raster (values > 0)
    and save as an EPSG:4326 GeoJSON polygon file.
    """
    with rasterio.open(ref_raster_path) as src:
        h = max(1, src.height // downsample)
        w = max(1, src.width // downsample)
        arr = src.read(1, out_shape=(h, w)).astype(np.float32)
        sx = src.width / float(w)
        sy = src.height / float(h)
        ds_transform = src.transform @ Affine.scale(sx, sy)
        src_crs = src.crs

        mask = (np.isfinite(arr) & (arr > 0)).astype(np.uint8)
        if src.nodata is not None and np.isfinite(src.nodata):
            mask &= (~np.isclose(arr, float(src.nodata))).astype(np.uint8)

        features = []
        for geom, val in shapes(mask, mask=(mask == 1), transform=ds_transform):
            if int(val) != 1:
                continue
            coords = geom.get("coordinates", [[]])
            if not coords or len(coords[0]) < min_vertices:
                continue
            wgs_geom = transform_geom(src_crs, "EPSG:4326", geom)
            features.append(
                {
                    "type": "Feature",
                    "geometry": wgs_geom,
                    "properties": {"source": ref_raster_path.name},
                }
            )

    # Keep largest polygons (filter tiny noise islands)
    features.sort(key=lambda ft: len(ft["geometry"]["coordinates"][0]), reverse=True)
    features = features[:10]

    output_geojson.parent.mkdir(parents=True, exist_ok=True)
    with open(output_geojson, "w", encoding="utf-8") as f:
        json.dump({"type": "FeatureCollection", "features": features}, f, indent=2)
    return output_geojson


def load_boundary_mask(
    vector_path: Path,
    out_shape: tuple[int, int],
    out_transform: Affine,
    out_crs: object,
) -> Optional[np.ndarray]:
    """Rasterize a GeoJSON boundary polygon onto a target raster grid as a boolean mask."""
    if not vector_path.exists():
        return None
    if vector_path.suffix.lower() not in {".geojson", ".json"}:
        return None

    with open(vector_path, "r", encoding="utf-8") as f:
        fc = json.load(f)
    geoms = [
        transform_geom("EPSG:4326", out_crs, ft["geometry"])
        for ft in fc.get("features", [])
        if ft.get("geometry")
    ]
    if not geoms:
        return None

    # geometry_mask returns True OUTSIDE geometries when invert=False -> invert=True gives True INSIDE
    inside = geometry_mask(geoms, out_shape=out_shape, transform=out_transform, invert=True)
    return inside.astype(bool)
