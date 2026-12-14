"""Convert ContrailLife (MTG-I1 FCI contrail sequences) to the DeepContrail dataset format v1.

Reads a ContrailLife record (``frames.csv`` and the labeller masks, ``annotator_masks.tar`` or
its extracted ``annotator_masks/`` folder) and the frames built with ContrailLife's code
(``frames/<frame_id>.nc``, or ``reference_frames/<frame_id>/<frame_id>.nc``), and writes::

    <output>/spectral_bands/bands.json
    <output>/spectral_bands/{train,test}/<frame_id>.npy        float32 (H, W, 3), NaN = no data
    <output>/annotator_masks/{train,test}/<frame_id>.npy       uint8 (H, W, 3), L1 L2 L3, {0, 1}
    <output>/probability_masks/{train,test}/<frame_id>.npy     float32 (H, W), mean of the labellers
    <output>/semantic_masks/{train,test}/<frame_id>.png        {0, 255}, drawn by at least 2 of 3
    <output>/metadata/{dataset_info,scenes,neighbours}.json
    <output>/splits_{train,val,test}.txt

The split is by whole days (:mod:`deepcontrail.contraillife.split`): validation frames stay in
``train/`` and are listed in ``splits_val.txt``. Bands and labels are copied as published: no
resampling, no shift (``recommended_pixel_shift`` 0).
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
import tarfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any

import numpy as np
from PIL import Image

from deepcontrail.contraillife.bands import band_manifest
from deepcontrail.contraillife.frames import read_frame
from deepcontrail.contraillife.split import SplitEntry, load_split
from deepcontrail.core.contract import NEIGHBOURS_PATH

if TYPE_CHECKING:
    from collections.abc import Callable

ANNOTATORS = ("L1", "L2", "L3")
"""Labeller order of the ``annotator_masks`` channels."""

SOURCE = "ContrailLife v1.0.0, doi:10.5281/zenodo.25023635 (labels CC BY 4.0)"


@dataclass(frozen=True)
class FrameRow:
    """One row of ContrailLife's ``frames.csv``: the columns the converter uses."""

    frame_id: str
    sequence: str
    time: str


def read_frames_csv(path: str | Path) -> list[FrameRow]:
    """Read ``frames.csv`` (columns ``frame_id``, ``sequence``, ``time_utc``)."""
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return [
            FrameRow(frame_id=row["frame_id"], sequence=row["sequence"], time=row["time_utc"])
            for row in csv.DictReader(handle)
        ]


class _LabelSource:
    """The labeller masks of a record, from ``annotator_masks/`` or ``annotator_masks.tar``."""

    def __init__(self, record: Path) -> None:
        self._folder = record / "annotator_masks"
        self._tar: tarfile.TarFile | None = None
        if not self._folder.is_dir():
            tar_path = record / "annotator_masks.tar"
            if not tar_path.is_file():
                msg = f"{record}: no annotator_masks/ folder or annotator_masks.tar"
                raise ValueError(msg)
            self._tar = tarfile.open(tar_path)  # noqa: SIM115 (closed by close())

    def masks(self, frame_id: str) -> np.ndarray:
        """Return the frame's labeller masks as ``uint8`` ``(H, W, 3)`` in ``{0, 1}``."""
        layers = []
        for who in ANNOTATORS:
            name = f"{frame_id}_{who}.png"
            if self._tar is None:
                image = Image.open(self._folder / name)
            else:
                member = self._tar.extractfile(f"annotator_masks/{name}")
                if member is None:
                    msg = f"annotator_masks.tar: {name} is not a file"
                    raise ValueError(msg)
                image = Image.open(io.BytesIO(member.read()))
            layers.append(np.asarray(image) > 0)
        return np.stack(layers, axis=-1).astype(np.uint8)

    def close(self) -> None:
        if self._tar is not None:
            self._tar.close()


def _frame_path(frames_dir: Path, frame_id: str) -> Path | None:
    """Return the frame's NetCDF file, ``<id>.nc`` or ``<id>/<id>.nc``, or ``None`` if not built."""
    for path in (frames_dir / f"{frame_id}.nc", frames_dir / frame_id / f"{frame_id}.nc"):
        if path.is_file():
            return path
    return None


def _save_atomic(path: Path, write: Callable[[IO[bytes]], object]) -> None:
    """Write through a temporary file then rename, so an interrupted run leaves no partial file."""
    tmp = path.with_name(f".{path.name}.tmp")
    with tmp.open("wb") as handle:
        write(handle)
    tmp.replace(path)


def _convert_frame(
    nc_path: Path,
    labels: _LabelSource,
    out: Path,
    disk_split: str,
    frame_id: str,
    *,
    overwrite: bool,
) -> tuple[float, bool]:
    """Write one frame's bands and label masks; return its no-data fraction and whether it wrote."""
    paths = {
        "bands": out / "spectral_bands" / disk_split / f"{frame_id}.npy",
        "annotator": out / "annotator_masks" / disk_split / f"{frame_id}.npy",
        "probability": out / "probability_masks" / disk_split / f"{frame_id}.npy",
        "semantic": out / "semantic_masks" / disk_split / f"{frame_id}.png",
    }
    if not overwrite and all(path.is_file() for path in paths.values()):
        bands = np.load(paths["bands"], mmap_mode="r")
        return float(np.isnan(bands).any(axis=-1).mean()), False
    bands = read_frame(nc_path)
    stack = labels.masks(frame_id)
    if stack.shape[:2] != bands.shape[:2]:
        msg = f"{frame_id}: masks {stack.shape[:2]} and frame {bands.shape[:2]} differ in size"
        raise ValueError(msg)
    majority = ((stack.sum(axis=-1) * 2 > len(ANNOTATORS)) * 255).astype(np.uint8)
    _save_atomic(paths["bands"], lambda h: np.save(h, bands))
    _save_atomic(paths["annotator"], lambda h: np.save(h, stack))
    _save_atomic(paths["probability"], lambda h: np.save(h, stack.mean(axis=-1, dtype=np.float32)))
    _save_atomic(paths["semantic"], lambda h: Image.fromarray(majority, mode="L").save(h, "PNG"))
    return float(np.isnan(bands).any(axis=-1).mean()), True


def _neighbours(scenes: dict[str, dict[str, Any]]) -> dict[str, dict[str, str | None]]:
    """Link consecutive converted frames of each sequence, in time order."""
    by_sequence: dict[str, list[str]] = defaultdict(list)
    for frame_id, scene in scenes.items():
        by_sequence[scene["sequence"]].append(frame_id)
    links: dict[str, dict[str, str | None]] = {}
    for ids in by_sequence.values():
        ordered = sorted(ids, key=lambda frame_id: scenes[frame_id]["time"])
        for k, frame_id in enumerate(ordered):
            prev_id = ordered[k - 1] if k > 0 else None
            next_id = ordered[k + 1] if k < len(ordered) - 1 else None
            if prev_id is not None or next_id is not None:
                links[frame_id] = {"prev": prev_id, "next": next_id}
    return links


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def convert(
    record: str | Path,
    frames: str | Path,
    output_dir: str | Path,
    *,
    split_path: str | Path | None = None,
    overwrite: bool = False,
) -> dict[str, int]:
    """Convert the built frames of a ContrailLife record to a dataset root.

    Parameters
    ----------
    record
        The ContrailLife record folder: ``frames.csv`` and ``annotator_masks.tar`` (or the
        extracted ``annotator_masks/``).
    frames
        The folder of built NetCDF frames. Frames listed in ``frames.csv`` but not built are
        skipped and counted.
    output_dir
        The dataset root to write (created if needed).
    split_path
        A split file (see :func:`~deepcontrail.contraillife.split.load_split`); ``None`` uses the
        shipped ContrailLife v1.0.0 split.
    overwrite
        Rewrite frames whose files already exist (by default a run completes what is missing).

    Returns
    -------
    dict
        ``converted`` (frames in the root), ``written`` (frames written by this run) and
        ``missing_frames`` (listed, not built).

    Raises
    ------
    ValueError
        If a sequence is not in the split, the record has no labeller masks, or no frame is built.
    """
    record, frames, out = Path(record), Path(frames), Path(output_dir)
    rows = read_frames_csv(record / "frames.csv")
    split = load_split(split_path)
    unknown = sorted({row.sequence for row in rows} - set(split))
    if unknown:
        msg = f"sequences not in the split: {', '.join(unknown[:5])}" + (
            " ..." if len(unknown) > 5 else ""
        )
        raise ValueError(msg)
    found = [(row, _frame_path(frames, row.frame_id)) for row in rows]
    built = [(row, path) for row, path in found if path is not None]
    if not built:
        msg = f"{frames}: no frame of {record / 'frames.csv'} is built there"
        raise ValueError(msg)
    labels = _LabelSource(record)
    for kind in ("spectral_bands", "annotator_masks", "probability_masks", "semantic_masks"):
        for disk_split in ("train", "test"):
            (out / kind / disk_split).mkdir(parents=True, exist_ok=True)
    (out / "metadata").mkdir(exist_ok=True)
    scenes: dict[str, dict[str, Any]] = {}
    written = 0
    try:
        for row, path in built:
            entry: SplitEntry = split[row.sequence]
            disk_split = "test" if entry.split == "test" else "train"
            nan_fraction, wrote = _convert_frame(
                path, labels, out, disk_split, row.frame_id, overwrite=overwrite
            )
            written += wrote
            scenes[row.frame_id] = {
                "split": entry.split,
                "sequence": row.sequence,
                "group": entry.group,
                "time": row.time,
                "nan_fraction": nan_fraction,
            }
    finally:
        labels.close()
    ids = {
        name: sorted(f for f, s in scenes.items() if s["split"] == name)
        for name in ("train", "val", "test")
    }
    _write_json(out / "spectral_bands" / "bands.json", band_manifest())
    _write_json(
        out / "metadata" / "dataset_info.json",
        {
            "format_version": 1,
            "source": SOURCE,
            "records": {"train": len(ids["train"]) + len(ids["val"]), "test": len(ids["test"])},
            "labels": ["semantic", "probability", "annotator"],
            "recommended_pixel_shift": 0.0,
            "temporal": False,
            "naming": "ContrailLife frame_id",
        },
    )
    _write_json(out / "metadata" / "scenes.json", {f: scenes[f] for f in sorted(scenes)})
    _write_json(out / NEIGHBOURS_PATH, _neighbours(scenes))
    for name, listed in (
        ("train", ids["train"] + ids["val"]),
        ("val", ids["val"]),
        ("test", ids["test"]),
    ):
        (out / f"splits_{name}.txt").write_text(
            "".join(f"{f}\n" for f in sorted(listed)), encoding="utf-8"
        )
    return {"converted": len(scenes), "written": written, "missing_frames": len(found) - len(built)}


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="deepcontrail-convert-contraillife",
        description="Convert ContrailLife to the DeepContrail dataset format.",
    )
    parser.add_argument(
        "--record",
        required=True,
        type=Path,
        help="ContrailLife record folder (frames.csv, annotator masks)",
    )
    parser.add_argument(
        "--frames",
        required=True,
        type=Path,
        help="folder of the frames built with ContrailLife's code",
    )
    parser.add_argument("--output-dir", required=True, type=Path, help="dataset root to write")
    parser.add_argument(
        "--split", type=Path, default=None, help="split file (default: the shipped v1.0.0 split)"
    )
    parser.add_argument("--overwrite", action="store_true", help="rewrite frames already converted")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point (``deepcontrail-convert-contraillife``)."""
    args = _parse_args(argv)
    try:
        summary = convert(
            args.record,
            args.frames,
            args.output_dir,
            split_path=args.split,
            overwrite=args.overwrite,
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(
        f"{summary['converted']} frames in {args.output_dir} ({summary['written']} written); "
        f"{summary['missing_frames']} listed in frames.csv but not built"
    )
    return 0
