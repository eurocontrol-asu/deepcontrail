"""Tests for deepcontrail.segmentation.tiling — the numpy-only tiling helpers."""

from __future__ import annotations

import subprocess
import sys


def test_tile_origins_cover_the_scene_and_end_at_the_edge():
    from deepcontrail.segmentation.tiling import tile_origins

    assert tile_origins(10, 4, 4) == [0, 4, 6], (
        "0, stride, ... then a last origin at size - tile so the final window ends at the edge"
    )
    assert tile_origins(8, 4, 4) == [0, 4]
    assert tile_origins(4, 4, 4) == [0]

    for size, tile in [(10, 4), (8, 4), (4, 4), (17, 5)]:
        origins = tile_origins(size, tile, tile)
        assert origins[0] == 0, "tiling must start at the scene origin"
        assert origins[-1] == size - tile, "the final tile must end exactly at the scene edge"
        assert all(o >= 0 and o + tile <= size for o in origins), "no tile may leave the scene"
        assert len(origins) == len(set(origins)), "origins must not repeat"


def test_tiling_imports_without_torch():
    """``deepcontrail.segmentation.tiling`` is numpy only: it imports with torch unavailable."""
    code = (
        "import sys\n"
        "sys.modules['torch'] = None\n"
        "from deepcontrail.segmentation.tiling import _blend_weights, tile_origins\n"
        "assert tile_origins(10, 4, 4) == [0, 4, 6]\n"
        "assert _blend_weights(4).shape == (4, 4)\n"
        "print('ok')\n"
    )

    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )

    assert result.stdout.strip() == "ok", (
        "tiling (tile offsets and tent weights) must import without torch, so prediction does "
        "not drag in the dataset module"
    )
