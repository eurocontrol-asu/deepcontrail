"""Tiny synthetic ContrailLife records: NetCDF frames, labeller masks and ``frames.csv``."""

from __future__ import annotations

import csv
import io
import tarfile
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import TYPE_CHECKING

import netCDF4
import numpy as np
import pytest
from PIL import Image

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

SIZE = 8
ANNOTATORS = ("L1", "L2", "L3")
CSV_COLUMNS = (
    "frame_id",
    "video_id",
    "sequence",
    "frame_index",
    "time_utc",
    "utm_zone",
    "frame_band",
    "prev_frame_id",
    "next_frame_id",
    "nan_fraction",
    "n_contrails_L1",
    "n_contrails_L2",
    "n_contrails_L3",
    "reference",
)


def bands_of(seed: int) -> np.ndarray:
    """Return ``(SIZE, SIZE, 3)`` float32 bands in ``(ir_105, ir_87, ir_123_minus_ir_105)`` order.

    Values depend on ``seed`` so frames differ; pixel ``(0, 0)`` is NaN in every band (no data).
    """
    rng = np.random.default_rng(seed)
    bands = np.stack(
        [
            rng.uniform(220.0, 300.0, (SIZE, SIZE)),
            rng.uniform(220.0, 300.0, (SIZE, SIZE)),
            rng.uniform(-4.0, 2.0, (SIZE, SIZE)),
        ],
        axis=-1,
    ).astype(np.float32)
    bands[0, 0, :] = np.nan
    return bands


def write_nc(path: Path, bands: np.ndarray, *, frame_id: str, y_descending: bool = True) -> None:
    """Write ``bands`` as a ContrailLife-style NetCDF frame (variables on ``(y, x)``)."""
    size = bands.shape[0]
    with netCDF4.Dataset(path, "w", format="NETCDF4") as ds:
        ds.createDimension("y", size)
        ds.createDimension("x", size)
        y = np.arange(size, dtype=np.float64) * 1000.0
        ds.createVariable("x", "f8", ("x",))[:] = np.arange(size, dtype=np.float64) * 1000.0
        ds.createVariable("y", "f8", ("y",))[:] = y[::-1] if y_descending else y
        crs = ds.createVariable("crs", "i4", ())
        crs.grid_mapping_name = "transverse_mercator"
        ds.createVariable("time", "f8", ())[()] = 0.0
        for k, key in enumerate(("ir_105", "ir_87", "ir_123_minus_ir_105")):
            var = ds.createVariable(key, "f4", ("y", "x"), fill_value=np.float32(np.nan))
            var.grid_mapping = "crs"
            var.units = "K"
            var[:] = bands[..., k]
        ds.frame_id = frame_id


def mask_of(seed: int) -> np.ndarray:
    """Return a ``(SIZE, SIZE)`` bool mask that depends on ``seed``."""
    return np.random.default_rng(1000 + seed).random((SIZE, SIZE)) < 0.3


@dataclass(frozen=True)
class Record:
    """A synthetic ContrailLife record and the frames built from it."""

    record: Path
    frames: Path
    ids: tuple[str, ...]
    sequences: dict[str, str]
    split_path: Path


def frame_id(sequence: int, minute: int) -> str:
    return f"MTI1_ash_2025090{sequence}00{minute:02d}_zone31_frame3"


def make_record(
    tmp_path: Path,
    *,
    masks_as_tar: bool = False,
    frames_nested: bool = False,
    skip_frames: tuple[str, ...] = (),
) -> Record:
    """Write a record of 3 sequences x 3 frames (10 min apart) and its NetCDF frames.

    Sequence ``k`` is ``SEQ<k>`` on day ``2025-09-0<k>``; the split file puts SEQ1 in train,
    SEQ2 in val and SEQ3 in test. Frames listed in ``skip_frames`` have no NetCDF file.
    """
    record = tmp_path / "record"
    frames = tmp_path / "frames"
    record.mkdir()
    frames.mkdir()
    rows: list[dict[str, object]] = []
    ids: list[str] = []
    sequences: dict[str, str] = {}
    pngs: dict[str, bytes] = {}
    n = 0
    for seq in (1, 2, 3):
        start = datetime(2025, 9, seq, 0, 0)
        seq_ids = [frame_id(seq, 10 * i) for i in range(3)]
        for i, fid in enumerate(seq_ids):
            ids.append(fid)
            sequences[fid] = f"SEQ{seq}"
            rows.append(
                {
                    "frame_id": fid,
                    "video_id": seq,
                    "sequence": f"SEQ{seq}",
                    "frame_index": i,
                    "time_utc": (start + timedelta(minutes=10 * i)).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "utm_zone": 31,
                    "frame_band": 3,
                    "prev_frame_id": seq_ids[i - 1] if i > 0 else "",
                    "next_frame_id": seq_ids[i + 1] if i < 2 else "",
                    "nan_fraction": 0.0,
                    "n_contrails_L1": 1,
                    "n_contrails_L2": 1,
                    "n_contrails_L3": 1,
                    "reference": 0,
                }
            )
            for a, who in enumerate(ANNOTATORS):
                buf = io.BytesIO()
                mask = (mask_of(3 * n + a) * 255).astype(np.uint8)
                Image.fromarray(mask, mode="L").save(buf, format="PNG")
                pngs[f"annotator_masks/{fid}_{who}.png"] = buf.getvalue()
            if fid not in skip_frames:
                target = frames / fid / f"{fid}.nc" if frames_nested else frames / f"{fid}.nc"
                target.parent.mkdir(parents=True, exist_ok=True)
                write_nc(target, bands_of(n), frame_id=fid)
            n += 1
    with (record / "frames.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    if masks_as_tar:
        with tarfile.open(record / "annotator_masks.tar", "w") as tar:
            for name, data in pngs.items():
                info = tarfile.TarInfo(name)
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
    else:
        for name, data in pngs.items():
            (record / name).parent.mkdir(parents=True, exist_ok=True)
            (record / name).write_bytes(data)
    split_path = tmp_path / "split.json"
    split_path.write_text(
        '{"dataset": "ContrailLife", "version": "1.0.0", "sequences": {'
        '"SEQ1": {"split": "train", "group": "2025-09-01"}, '
        '"SEQ2": {"split": "val", "group": "2025-09-02"}, '
        '"SEQ3": {"split": "test", "group": "2025-09-03"}}}',
        encoding="utf-8",
    )
    return Record(record, frames, tuple(ids), sequences, split_path)


@pytest.fixture
def record(tmp_path: Path) -> Record:
    return make_record(tmp_path)


@pytest.fixture
def record_factory(tmp_path: Path) -> Callable[..., Record]:
    """Build a record under ``tmp_path`` with :func:`make_record`'s options."""
    return lambda **options: make_record(tmp_path, **options)


@pytest.fixture
def frame_writer() -> Callable[..., None]:
    """Return :func:`write_nc`, to write one NetCDF frame."""
    return write_nc


@pytest.fixture
def sample_bands() -> Callable[[int], np.ndarray]:
    """Return :func:`bands_of`, seeded synthetic bands."""
    return bands_of
