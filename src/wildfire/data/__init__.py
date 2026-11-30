"""Geospatial data alignment, scaling, feature engineering, and spatial splitting."""

from wildfire.data.alignment import align_all_rasters
from wildfire.data.boundary import extract_boundary_geojson, load_boundary_mask
from wildfire.data.features import compute_terrain_derivatives, build_feature_stack, get_feature_names
from wildfire.data.scaler import RobustChannelScaler
from wildfire.data.splits import build_spatial_blocks, assign_block_splits

__all__ = [
    "align_all_rasters",
    "extract_boundary_geojson",
    "load_boundary_mask",
    "compute_terrain_derivatives",
    "build_feature_stack",
    "get_feature_names",
    "RobustChannelScaler",
    "build_spatial_blocks",
    "assign_block_splits",
]
