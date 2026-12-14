"""End-to-end tests for deepcontrail.contraillife.convert — a record to a valid dataset root."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import numpy as np
import pytest
from PIL import Image

from deepcontrail.contraillife.convert import convert, main
from deepcontrail.core.contract import read_neighbours
from deepcontrail.core.validate import validate_dataset

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path


def _annotators(record_dir: Path, fid: str) -> np.ndarray:
    """Return the three labeller masks of one frame as a ``(H, W, 3)`` {0, 1} array."""
    return np.stack(
        [
            np.asarray(Image.open(record_dir / "annotator_masks" / f"{fid}_{who}.png")) > 0
            for who in ("L1", "L2", "L3")
        ],
        axis=-1,
    ).astype(np.uint8)


def test_convert_writes_a_root_that_passes_deep_validation(record, tmp_path: Path) -> None:
    out = tmp_path / "out"

    convert(record.record, record.frames, out, split_path=record.split_path)

    report = validate_dataset(out, deep=True)
    assert report.ok, f"the converted root must be valid DeepContrail format v1: {report.issues}"


def test_convert_puts_train_and_val_in_train_and_lists_val(record, tmp_path: Path) -> None:
    out = tmp_path / "out"

    convert(record.record, record.frames, out, split_path=record.split_path)

    train = {p.stem for p in (out / "spectral_bands" / "train").glob("*.npy")}
    test = {p.stem for p in (out / "spectral_bands" / "test").glob("*.npy")}
    val = set((out / "splits_val.txt").read_text(encoding="utf-8").split())
    by_seq = record.sequences
    assert train == {f for f in record.ids if by_seq[f] in {"SEQ1", "SEQ2"}}, "train/ = train + val"
    assert test == {f for f in record.ids if by_seq[f] == "SEQ3"}
    assert val == {f for f in record.ids if by_seq[f] == "SEQ2"}, "val is listed, never moved"


def test_convert_copies_the_bands_bit_for_bit(
    record, tmp_path: Path, sample_bands: Callable[[int], np.ndarray]
) -> None:
    out = tmp_path / "out"

    convert(record.record, record.frames, out, split_path=record.split_path)

    first = record.ids[0]
    written = np.load(out / "spectral_bands" / "train" / f"{first}.npy")
    assert np.array_equal(written, sample_bands(0), equal_nan=True), "no resampling, no rescaling"


def test_convert_derives_majority_and_probability_from_the_labellers(
    record, tmp_path: Path
) -> None:
    out = tmp_path / "out"

    convert(record.record, record.frames, out, split_path=record.split_path)

    fid = record.ids[0]
    stack = _annotators(record.record, fid)
    annot = np.load(out / "annotator_masks" / "train" / f"{fid}.npy")
    prob = np.load(out / "probability_masks" / "train" / f"{fid}.npy")
    semantic = np.asarray(Image.open(out / "semantic_masks" / "train" / f"{fid}.png"))
    assert np.array_equal(annot, stack), "labeller order L1, L2, L3, values {0, 1}"
    assert np.allclose(prob, stack.mean(axis=-1)), "probability = mean of the labellers"
    assert np.array_equal(semantic, (stack.sum(axis=-1) >= 2) * 255), "majority = at least 2 of 3"


def test_convert_links_neighbours_within_each_sequence_only(record, tmp_path: Path) -> None:
    out = tmp_path / "out"

    convert(record.record, record.frames, out, split_path=record.split_path)

    neighbours = read_neighbours(out)
    assert neighbours is not None
    first, middle, last = record.ids[:3]
    assert neighbours[middle] == (first, last)
    assert neighbours[first] == (None, middle), "a sequence start has no previous frame"
    assert neighbours[last][1] is None, "no link into the next sequence"


def test_convert_records_each_scene_split_group_and_time(record, tmp_path: Path) -> None:
    out = tmp_path / "out"

    convert(record.record, record.frames, out, split_path=record.split_path)

    scenes = json.loads((out / "metadata" / "scenes.json").read_text(encoding="utf-8"))
    entry = scenes[record.ids[3]]
    assert entry["split"] == "val"
    assert entry["group"] == "2025-09-02"
    assert entry["sequence"] == "SEQ2"
    assert entry["time"] == "2025-09-02T00:00:00Z"
    assert entry["nan_fraction"] == pytest.approx(1 / 64), "pixel (0, 0) has no data"


def test_convert_reads_masks_from_the_published_tar(
    record_factory: Callable[..., object], tmp_path: Path
) -> None:
    rec = record_factory(masks_as_tar=True)
    out = tmp_path / "out"

    summary = convert(rec.record, rec.frames, out, split_path=rec.split_path)

    assert summary["converted"] == 9


def test_convert_finds_frames_in_per_frame_folders(
    record_factory: Callable[..., object], tmp_path: Path
) -> None:
    rec = record_factory(frames_nested=True)
    out = tmp_path / "out"

    summary = convert(rec.record, rec.frames, out, split_path=rec.split_path)

    assert summary["converted"] == 9, "reference_frames.zip keeps each frame in its own folder"


def test_convert_skips_frames_without_a_netcdf_file_and_counts_them(
    record_factory: Callable[..., object], tmp_path: Path
) -> None:
    missing = "MTI1_ash_202509010010_zone31_frame3"  # the middle frame of SEQ1
    rec = record_factory(skip_frames=(missing,))
    out = tmp_path / "out"

    summary = convert(rec.record, rec.frames, out, split_path=rec.split_path)

    assert summary["converted"] == 8
    assert summary["missing_frames"] == 1, "frames listed but not built are reported, not fatal"
    assert not (out / "spectral_bands" / "train" / f"{missing}.npy").exists()


def test_convert_refuses_a_sequence_the_split_does_not_know(record, tmp_path: Path) -> None:
    record.split_path.write_text('{"sequences": {"SEQ1": {"split": "train", "group": "d"}}}')

    with pytest.raises(ValueError, match="SEQ2"):
        convert(record.record, record.frames, tmp_path / "out", split_path=record.split_path)


def test_convert_refuses_a_record_without_labeller_masks(record, tmp_path: Path) -> None:
    for png in (record.record / "annotator_masks").iterdir():
        png.unlink()
    (record.record / "annotator_masks").rmdir()

    with pytest.raises(ValueError, match="annotator_masks"):
        convert(record.record, record.frames, tmp_path / "out", split_path=record.split_path)


def test_convert_refuses_when_no_frame_is_built(record, tmp_path: Path) -> None:
    for nc in record.frames.iterdir():
        nc.unlink()

    with pytest.raises(ValueError, match="no frame"):
        convert(record.record, record.frames, tmp_path / "out", split_path=record.split_path)


def test_convert_resumes_without_rewriting_existing_files(record, tmp_path: Path) -> None:
    out = tmp_path / "out"
    convert(record.record, record.frames, out, split_path=record.split_path)

    summary = convert(record.record, record.frames, out, split_path=record.split_path)

    assert summary["written"] == 0, "a second run only completes what is missing"
    assert validate_dataset(out, deep=True).ok


def test_main_converts_from_the_command_line(record, tmp_path: Path) -> None:
    out = tmp_path / "out"

    code = main(
        [
            "--record",
            str(record.record),
            "--frames",
            str(record.frames),
            "--output-dir",
            str(out),
            "--split",
            str(record.split_path),
        ]
    )

    assert code == 0
    assert validate_dataset(out, deep=True).ok
