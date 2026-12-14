"""Tiling helpers for predicting scenes larger than the model's input (numpy only).

``predict`` cuts a scene larger than the model's native size into overlapping
``native_size`` tiles and blends them with tent weights. These two helpers — the tile
offsets and the blending weights — are pure numpy, so ``import deepcontrail.segmentation.tiling``
stays torch-free and prediction no longer needs the dataset module.
"""

from __future__ import annotations

import numpy as np


def tile_origins(size: int, tile: int, stride: int) -> list[int]:
    """Start offsets covering 0..size with windows of ``tile``.

    0, stride, ..., and a last one at ``size - tile`` so the final window ends at the edge (no
    duplicates).
    """
    origins = list(range(0, size - tile + 1, stride))
    if not origins or origins[-1] != size - tile:
        origins.append(size - tile)
    return origins


def _blend_weights(tile: int) -> np.ndarray:
    """Tent weights: tile centres count most, edges (less context) least, never zero.

    A ``(tile, tile)`` float32 array whose value at a pixel is the product of a 1-D ramp
    along each axis. Used to blend overlapping native-size tiles: a pixel shared by several
    tiles is a weighted average whose weights sum to one, so a pixel covered by a single tile
    is returned unchanged.
    """
    ramp = np.minimum(np.arange(tile) + 0.5, tile - np.arange(tile) - 0.5) / (tile / 2)
    return np.outer(ramp, ramp).astype(np.float32)
