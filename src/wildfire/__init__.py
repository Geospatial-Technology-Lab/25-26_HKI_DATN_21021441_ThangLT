"""Wildfire Geospatial AI Platform."""

from __future__ import annotations

import os
from pathlib import Path

__version__ = "2.0.0"


def _configure_gis_env() -> None:
    """Ensure rasterio uses its bundled PROJ/GDAL data instead of conflicting system PostGIS paths."""
    try:
        import rasterio

        rio_dir = Path(rasterio.__file__).resolve().parent
        proj_dir = rio_dir / "proj_data"
        gdal_dir = rio_dir / "gdal_data"
        if proj_dir.exists():
            os.environ["PROJ_DATA"] = str(proj_dir)
            os.environ["PROJ_LIB"] = str(proj_dir)
        if gdal_dir.exists():
            os.environ["GDAL_DATA"] = str(gdal_dir)
    except Exception:
        pass


_configure_gis_env()
