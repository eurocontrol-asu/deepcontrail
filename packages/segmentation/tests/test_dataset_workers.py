"""DataLoader workers draw different random crops, and a fixed seed reproduces them.

Training with ``crop_size`` reads one random crop per scene and item; ``SegmentationDataset``
reseeds its crop generator from each worker's own seed (``_reseed_augmentation_in_worker``).
Without that reseed every worker would replay the same crop sequence and the model would train
on duplicate windows. These tests pin that behaviour: with ``num_workers=2`` the workers must
draw different crops, yet a fixed global seed must reproduce the whole sequence.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

if TYPE_CHECKING:
    from pathlib import Path

    from deepcontrail.segmentation.dataset import SegmentationDataset

# Ash-style recipe over the synthetic datasets' band keys (see conftest.py).
RECIPE = {
    "channels": [
        {"bands": ["ir_123", "ir_105"], "bounds": [-4, 2]},
        {"bands": ["ir_105", "ir_87"], "bounds": [-4, 5]},
        {"bands": ["ir_105"], "bounds": [243, 303]},
    ]
}

_SCENE = 32  # scenes are larger than the crop, so a scene offers many distinct windows
_CROP = 16


def _identical_band_root(tmp_path: Path, n_scenes: int) -> Path:
    """Write ``n_scenes`` identical ``_SCENE``-square train scenes (only the crop differs per item).

    Every scene holds the *same* band array, so two items drawn from any scene are identical
    unless their crop window differs — which is exactly what per-worker reseeding controls.
    """
    from .conftest import write_mask, write_metadata

    write_metadata(tmp_path)
    (tmp_path / "spectral_bands" / "train").mkdir(parents=True, exist_ok=True)
    (tmp_path / "semantic_masks" / "train").mkdir(parents=True, exist_ok=True)
    bands = np.random.RandomState(0).uniform(230, 300, (_SCENE, _SCENE, 3)).astype(np.float32)
    for i in range(1, n_scenes + 1):
        stem = f"train_{i:06d}"
        np.save(tmp_path / "spectral_bands" / "train" / f"{stem}.npy", bands)
        write_mask(
            tmp_path / "semantic_masks" / "train" / f"{stem}.png",
            np.zeros((_SCENE, _SCENE), np.uint8),
        )
    return tmp_path


def _crops(ds: SegmentationDataset) -> list[np.ndarray]:
    """Return the image crops of ``ds`` through a 2-worker loader, seeded for reproducibility."""
    torch = pytest.importorskip("torch")
    from torch.utils.data import DataLoader

    torch.manual_seed(0)
    loader = DataLoader(
        ds,
        batch_size=1,
        num_workers=2,
        shuffle=False,
        multiprocessing_context="fork",
    )
    return [image for image, _mask in loader]


def test_dataset_workers_draw_different_crops(tmp_path: Path):
    from deepcontrail.segmentation.config import SegmentationDataConfig
    from deepcontrail.segmentation.dataset import SegmentationDataset

    root = _identical_band_root(tmp_path, n_scenes=8)
    ds = SegmentationDataset(
        SegmentationDataConfig(
            false_color=RECIPE,
            root=str(root),
            split="train",
            image_size=_CROP,
            crop_size=_CROP,
        )
    )

    crops = _crops(ds)

    # batch_size=1, shuffle=False, two workers: even indices come from worker 0, odd from worker 1.
    worker0, worker1 = crops[0::2], crops[1::2]
    assert worker0, "worker 0 must load at least one crop"
    assert worker1, "worker 1 must load at least one crop"
    assert any(not np.array_equal(a, b) for a, b in zip(worker0, worker1, strict=True)), (
        "each worker must draw its own random crops, not replay the other's sequence"
    )


def test_dataset_workers_crops_are_reproducible_under_a_fixed_seed(tmp_path: Path):
    from deepcontrail.segmentation.config import SegmentationDataConfig
    from deepcontrail.segmentation.dataset import SegmentationDataset

    root = _identical_band_root(tmp_path, n_scenes=8)
    ds = SegmentationDataset(
        SegmentationDataConfig(
            false_color=RECIPE,
            root=str(root),
            split="train",
            image_size=_CROP,
            crop_size=_CROP,
        )
    )

    first, second = _crops(ds), _crops(ds)

    assert len(first) == len(second) == len(ds), "the loader yields one crop per item"
    assert all(np.array_equal(a, b) for a, b in zip(first, second, strict=True)), (
        "a fixed global seed must reproduce the exact crop sequence, worker for worker"
    )
