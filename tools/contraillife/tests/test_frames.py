"""Tests for deepcontrail.contraillife.frames — reading ContrailLife NetCDF frames."""

from __future__ import annotations

from typing import TYPE_CHECKING

import netCDF4
import numpy as np
import pytest

from deepcontrail.contraillife.frames import read_frame

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path


def test_read_frame_returns_bands_in_band_key_order_with_nan_kept(
    tmp_path: Path, frame_writer: Callable[..., None], sample_bands: Callable[[int], np.ndarray]
) -> None:
    bands = sample_bands(0)
    path = tmp_path / "f.nc"
    frame_writer(path, bands, frame_id="f")

    result = read_frame(path)

    assert result.dtype == np.float32, "bands are float32, as the dataset format stores them"
    assert np.array_equal(result, bands, equal_nan=True), "channels must come in BAND_KEYS order"
    assert np.isnan(result[0, 0]).all(), "NaN (no data) must survive the read"


def test_read_frame_rejects_south_up_rows(
    tmp_path: Path, frame_writer: Callable[..., None], sample_bands: Callable[[int], np.ndarray]
) -> None:
    path = tmp_path / "f.nc"
    frame_writer(path, sample_bands(0), frame_id="f", y_descending=False)

    with pytest.raises(ValueError, match="north"):
        read_frame(path)


def test_read_frame_names_a_missing_channel(tmp_path: Path) -> None:
    path = tmp_path / "f.nc"
    with netCDF4.Dataset(path, "w") as ds:
        ds.createDimension("y", 2)
        ds.createDimension("x", 2)
        ds.createVariable("y", "f8", ("y",))[:] = [1.0, 0.0]
        ds.createVariable("ir_105", "f4", ("y", "x"))[:] = np.zeros((2, 2))

    with pytest.raises(ValueError, match="ir_87"):
        read_frame(path)
