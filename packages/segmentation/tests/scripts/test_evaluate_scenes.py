"""Tests for scripts/evaluate_scenes.py — probability maps + labels -> pooled scores."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pytest
from PIL import Image

if TYPE_CHECKING:
    from types import ModuleType

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "evaluate_scenes.py"
SIZE = 4


def _load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("evaluate_scenes", SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_metadata(root: Path) -> None:
    """Minimal dataset metadata (band manifest + dataset info) so the masks can be read."""
    bands = {
        "format_version": 1,
        "sensor": "synthetic",
        "dtype": "float32",
        "channels": [
            {"index": i, "key": key, "units": "K"}
            for i, key in enumerate(("ir_87", "ir_105", "ir_123"))
        ],
    }
    (root / "spectral_bands").mkdir(parents=True, exist_ok=True)
    (root / "spectral_bands" / "bands.json").write_text(json.dumps(bands))
    info = {
        "format_version": 1,
        "source": "synthetic",
        "records": {"train": 0, "test": 0},
        "labels": ["semantic"],
        "recommended_pixel_shift": 0.0,
    }
    (root / "metadata").mkdir(parents=True, exist_ok=True)
    (root / "metadata" / "dataset_info.json").write_text(json.dumps(info))


def _write_semantic(root: Path, scene_id: str, split: str, mask: np.ndarray) -> None:
    """Write a {0,255} consensus mask PNG at ``semantic_masks/<split>/<id>.png``."""
    path = root / "semantic_masks" / split / f"{scene_id}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((mask > 0).astype(np.uint8) * 255, mode="L").save(path)


def _write_pred(pred_dir: Path, scene_id: str, pred: np.ndarray) -> None:
    """Write a float probability map at ``pred_dir/<id>.npy``."""
    path = pred_dir / f"{scene_id}.npy"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, pred)


def _box(rows: range, cols: range) -> np.ndarray:
    """Build a boolean mask True on ``rows x cols`` of an empty ``SIZE x SIZE`` grid."""
    mask = np.zeros((SIZE, SIZE), bool)
    for r in rows:
        for c in cols:
            mask[r, c] = True
    return mask


def _two_scene_dataset(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Build a dataset of two test scenes (A, B) on two days, with their maps."""
    root = tmp_path / "data"
    pred_dir = tmp_path / "preds"
    root.mkdir()
    pred_dir.mkdir()
    _write_metadata(root)

    gt_a = _box(range(2), range(2))  # top-left 2x2
    gt_b = _box(range(2), range(2, 4))  # top-right 2x2

    pred_a = np.full((SIZE, SIZE), 0.1, np.float32)
    pred_a[gt_a] = 0.9
    pred_a[2, 0] = 0.9  # a spurious prediction on the background
    pred_b = np.full((SIZE, SIZE), 0.1, np.float32)
    pred_b[0, 2] = pred_b[0, 3] = pred_b[1, 2] = 0.9
    pred_b[1, 3] = 0.3  # a missed pixel (in gt, below the threshold)

    for scene_id, gt in (("A", gt_a), ("B", gt_b)):
        _write_semantic(root, scene_id, "test", gt)
    _write_pred(pred_dir, "A", pred_a)
    _write_pred(pred_dir, "B", pred_b)

    scenes = {"A": {"split": "test", "group": "day1"}, "B": {"split": "test", "group": "day2"}}
    (root / "metadata" / "scenes.json").write_text(json.dumps(scenes))
    return root, pred_dir, tmp_path / "scores.json"


def test_pooled_dice_matches_a_hand_computation(tmp_path: Path):
    """Pooled Dice at 0.5 over the two scenes is 2*7 / (8 + 8) = 0.875."""
    root, pred_dir, out = _two_scene_dataset(tmp_path)

    code = _load_script().main(
        ["--root", str(root), "--pred-dir", str(pred_dir), "--out", str(out), "--threshold", "0.5"]
    )

    assert code == 0
    pooled = json.loads(out.read_text())["pooled"]
    assert pooled["dice_at_0.5"] == pytest.approx(0.875)
    assert pooled["dice_at_threshold"] == pytest.approx(0.875)


def test_best_threshold_of_a_map_perfect_above_0_7_is_at_least_0_7(tmp_path: Path):
    """A map whose best mask sits at 0.72/0.95 is scored best at a threshold >= 0.7."""
    root = tmp_path / "data"
    pred_dir = tmp_path / "preds"
    root.mkdir()
    pred_dir.mkdir()
    _write_metadata(root)
    gt = _box(range(1), range(2))  # two pixels
    pred = np.zeros((SIZE, SIZE), np.float32)
    pred[gt] = 0.95
    pred[0, 2] = pred[0, 3] = pred[1, 0] = 0.72  # background, just above 0.70
    _write_semantic(root, "S", "test", gt)
    _write_pred(pred_dir, "S", pred)
    out = tmp_path / "scores.json"
    (root / "metadata" / "scenes.json").write_text(
        json.dumps({"S": {"split": "test", "group": "g1"}})
    )

    _load_script().main(["--root", str(root), "--pred-dir", str(pred_dir), "--out", str(out)])

    pooled = json.loads(out.read_text())["pooled"]
    assert pooled["best_threshold"] >= 0.7, "the best mask is only reachable at high thresholds"
    assert pooled["best_dice"] == pytest.approx(1.0)


def test_bootstrap_interval_contains_the_point_estimate(tmp_path: Path):
    """The day-bootstrap Dice interval brackets the pooled point estimate."""
    root, pred_dir, out = _two_scene_dataset(tmp_path)

    _load_script().main(
        [
            "--root",
            str(root),
            "--pred-dir",
            str(pred_dir),
            "--out",
            str(out),
            "--threshold",
            "0.5",
            "--bootstrap",
            "300",
            "--seed",
            "0",
        ]
    )

    result = json.loads(out.read_text())
    point = result["pooled"]["dice_at_threshold"]
    lo, hi = result["bootstrap"]["dice"]
    assert lo <= point <= hi, f"{point} must lie inside the bootstrap interval [{lo}, {hi}]"


def test_split_dir_is_found_in_train_without_scenes_meta(tmp_path: Path):
    """Without scenes.json, a mask is found under train/ and the scene is still scored."""
    root = tmp_path / "data"
    pred_dir = tmp_path / "preds"
    root.mkdir()
    pred_dir.mkdir()
    _write_metadata(root)
    gt = _box(range(1), range(2))
    pred = np.full((SIZE, SIZE), 0.1, np.float32)
    pred[gt] = 0.9
    _write_semantic(root, "T", "train", gt)
    _write_pred(pred_dir, "T", pred)
    out = tmp_path / "scores.json"

    code = _load_script().main(
        ["--root", str(root), "--pred-dir", str(pred_dir), "--out", str(out), "--threshold", "0.5"]
    )

    assert code == 0
    result = json.loads(out.read_text())
    assert result["config"]["n_scenes"] == 1
    assert result["pooled"]["dice_at_threshold"] == pytest.approx(1.0)


def test_a_prediction_absent_from_scenes_meta_is_still_scored(tmp_path: Path):
    """A map whose scene is not in scenes.json is found by fallback and scored on its own."""
    root, pred_dir, out = _two_scene_dataset(tmp_path)
    gt = _box(range(1), range(1))
    pred = np.full((SIZE, SIZE), 0.1, np.float32)
    pred[gt] = 0.9
    _write_semantic(root, "Z", "test", gt)  # a mask under test/, but no scenes.json entry
    _write_pred(pred_dir, "Z", pred)

    code = _load_script().main(
        ["--root", str(root), "--pred-dir", str(pred_dir), "--out", str(out), "--threshold", "0.5"]
    )

    assert code == 0, "an unknown scene must not crash the run"
    result = json.loads(out.read_text())
    assert result["config"]["n_scenes"] == 3
    # pooled overlap 8, predicted 9, target 9 -> 2*8 / (9 + 9) = 8/9
    assert result["pooled"]["dice_at_threshold"] == pytest.approx(8 / 9)


def test_scores_a_test_split_without_threshold_warns_on_stderr(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    """A test split scored without --threshold warns the best-threshold line is optimistic."""
    root, pred_dir, out = _two_scene_dataset(tmp_path)

    _load_script().main(["--root", str(root), "--pred-dir", str(pred_dir), "--out", str(out)])

    assert "best-threshold" in capsys.readouterr().err


def test_scores_a_test_split_with_threshold_does_not_warn(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    """With --threshold given, a test split is scored without the optimistic-threshold warning."""
    root, pred_dir, out = _two_scene_dataset(tmp_path)

    code = _load_script().main(
        ["--root", str(root), "--pred-dir", str(pred_dir), "--out", str(out), "--threshold", "0.5"]
    )

    assert code == 0
    assert "best-threshold" not in capsys.readouterr().err
