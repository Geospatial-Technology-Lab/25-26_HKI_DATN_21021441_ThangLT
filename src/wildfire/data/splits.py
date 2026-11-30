"""Spatial block splitting to guarantee zero geographic data leakage between train/val/test."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


@dataclass(frozen=True)
class SpatialBlock:
    block_id: int
    row_idx: int
    col_idx: int
    y0: int
    y1: int
    x0: int
    x1: int
    split: str  # "train" | "val" | "test"


def build_spatial_blocks(
    height: int,
    width: int,
    block_rows: int = 4,
    block_cols: int = 4,
    val_ratio: float = 0.2,
    test_ratio: float = 0.2,
    seed: int = 42,
) -> List[SpatialBlock]:
    """Partition [height, width] into non-overlapping spatial blocks assigned to train/val/test."""
    y_edges = np.linspace(0, height, block_rows + 1, dtype=int)
    x_edges = np.linspace(0, width, block_cols + 1, dtype=int)

    coords: List[Tuple[int, int, int, int, int, int]] = []
    bid = 0
    for r in range(block_rows):
        for c in range(block_cols):
            coords.append((bid, r, c, int(y_edges[r]), int(y_edges[r + 1]), int(x_edges[c]), int(x_edges[c + 1])))
            bid += 1

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(coords))

    n_total = len(coords)
    n_test = max(1, int(round(n_total * test_ratio)))
    n_val = max(1, int(round(n_total * val_ratio)))
    if n_test + n_val >= n_total:
        n_test = 1
        n_val = 1

    test_ids = set(perm[:n_test].tolist())
    val_ids = set(perm[n_test : n_test + n_val].tolist())

    blocks: List[SpatialBlock] = []
    for idx, (bid_val, r, c, y0, y1, x0, x1) in enumerate(coords):
        if idx in test_ids:
            split = "test"
        elif idx in val_ids:
            split = "val"
        else:
            split = "train"
        blocks.append(SpatialBlock(bid_val, r, c, y0, y1, x0, x1, split))
    return blocks


def assign_block_splits(
    height: int,
    width: int,
    block_rows: int = 4,
    block_cols: int = 4,
    val_ratio: float = 0.2,
    test_ratio: float = 0.2,
    seed: int = 42,
) -> Tuple[Dict[str, np.ndarray], List[SpatialBlock]]:
    """Return boolean masks per split ('train', 'val', 'test') and block metadata."""
    blocks = build_spatial_blocks(height, width, block_rows, block_cols, val_ratio, test_ratio, seed)
    masks = {
        "train": np.zeros((height, width), dtype=bool),
        "val": np.zeros((height, width), dtype=bool),
        "test": np.zeros((height, width), dtype=bool),
    }
    for blk in blocks:
        masks[blk.split][blk.y0 : blk.y1, blk.x0 : blk.x1] = True
    return masks, blocks
