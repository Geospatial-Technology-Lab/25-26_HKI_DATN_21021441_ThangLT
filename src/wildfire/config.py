"""Centralized configuration loader and reproducibility helpers."""

from __future__ import annotations

import os
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import yaml


def get_project_root() -> Path:
    """Return repository root directory."""
    return Path(__file__).resolve().parents[2]


def seed_everything(seed: int = 42) -> None:
    """Seed Python, NumPy, and PyTorch (when installed) deterministically."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def load_yaml_config(config_path: Optional[str | Path] = None) -> Dict[str, Any]:
    """Load YAML configuration dictionary merged with defaults."""
    default_path = get_project_root() / "configs" / "default.yaml"
    with open(default_path, "r", encoding="utf-8") as f:
        cfg: Dict[str, Any] = yaml.safe_load(f) or {}

    if config_path is not None:
        override_path = Path(config_path)
        if override_path.exists():
            with open(override_path, "r", encoding="utf-8") as f:
                override = yaml.safe_load(f) or {}
            cfg = _deep_merge(cfg, override)
    return cfg


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    merged = dict(base)
    for key, val in override.items():
        if isinstance(val, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], val)
        else:
            merged[key] = val
    return merged


def resolve_path(path_str: str | Path, root: Optional[Path] = None) -> Path:
    """Resolve a relative project path against the repository root."""
    p = Path(path_str)
    if p.is_absolute():
        return p
    base = root if root is not None else get_project_root()
    return base / p


@dataclass
class PlatformPaths:
    """Resolved paths for raw, aligned, and output artifacts."""

    root: Path = field(default_factory=get_project_root)
    thermal_raw: Path = field(init=False)
    landcover_raw: Path = field(init=False)
    boundary_vector: Path = field(init=False)
    landcover_aligned: Path = field(init=False)
    weather_raw: Dict[str, Path] = field(init=False)
    weather_aligned: Dict[str, Path] = field(init=False)
    firms_csv: Path = field(init=False)
    output_dir: Path = field(init=False)

    def __post_init__(self) -> None:
        cfg = load_yaml_config()
        p = cfg["paths"]
        self.thermal_raw = resolve_path(p["thermal_raw"], self.root)
        self.landcover_raw = resolve_path(p["landcover_raw"], self.root)
        self.boundary_vector = resolve_path(p.get("boundary_vector", "data/study_boundary.geojson"), self.root)
        self.landcover_aligned = resolve_path(p["landcover_aligned"], self.root)
        self.weather_raw = {k: resolve_path(v, self.root) for k, v in p["weather_raw"].items()}
        self.weather_aligned = {k: resolve_path(v, self.root) for k, v in p["weather_aligned"].items()}
        self.firms_csv = resolve_path(p["firms_csv"], self.root)
        self.output_dir = resolve_path(cfg["project"]["output_dir"], self.root)
