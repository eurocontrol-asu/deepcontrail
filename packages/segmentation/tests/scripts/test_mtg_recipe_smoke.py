"""One CPU smoke test of the whole MTG recipe: train -> export bundle -> export predictions.

A recipe option that is never run end to end is how the fed-memory evaluation crash shipped: with
``memory_validation: feed`` the validation loader yields four-tuple batches, which the
post-training ``evaluate_global`` used to unpack as two, so ``scripts/train.py`` crashed and MLflow
never got the metrics, config, split lists or checkpoint. This runs the real ``main`` of that script
(overriding only its hardcoded GPU accelerator to keep the test on CPU), then the two export scripts,
so the recipe is exercised the way it is used.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pytest
import yaml

pytest.importorskip("mlflow")
pytest.importorskip("dotenv")

if TYPE_CHECKING:
    from types import ModuleType

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
MTG_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "mtg.yaml"

# Ash RGB over the three synthetic bands (the mtg recipe's R names a derived band the 3-band
# synthetic set does not declare, so the recipe's false colour is swapped for one over these keys).
RECIPE = {
    "channels": [
        {"bands": ["ir_123", "ir_105"], "bounds": [-4, 2]},
        {"bands": ["ir_105", "ir_87"], "bounds": [-4, 5]},
        {"bands": ["ir_105"], "bounds": [243, 303]},
    ]
}
BAND_KEYS = ("ir_87", "ir_105", "ir_123")


def _load_script(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _synthetic_mtg_root(tmp_path: Path) -> Path:
    """Write the synthetic MTG-shaped dataset the smoke test trains and predicts over.

    Two sequences of three 64 px frames in ``train/`` and one in ``test/``, linked within each
    sequence by ``neighbours.json``; the validation split is one whole sequence (``a``). Every frame
    has bands, a soft label and a consensus mask, plus the format metadata and the val id list.
    """
    from PIL import Image

    root = tmp_path / "mtg"
    meta = root / "metadata"
    meta.mkdir(parents=True)
    rng = np.random.RandomState(0)
    splits = {"train": ["a0", "a1", "a2", "b0", "b1", "b2"], "test": ["c0", "c1", "c2"]}
    for split, stems in splits.items():
        bands = root / "spectral_bands" / split
        prob = root / "probability_masks" / split
        sem = root / "semantic_masks" / split
        for directory in (bands, prob, sem):
            directory.mkdir(parents=True)
        for stem in stems:
            np.save(bands / f"{stem}.npy", rng.uniform(230, 300, (64, 64, 3)).astype(np.float32))
            np.save(prob / f"{stem}.npy", np.zeros((64, 64), np.float32))
            # PIL writes the consensus mask PNG (values {0, 255}); all zero here (no contrail).
            Image.fromarray(np.zeros((64, 64), np.uint8), mode="L").save(sem / f"{stem}.png")

    (root / "spectral_bands" / "bands.json").write_text(
        json.dumps(
            {
                "format_version": 1,
                "sensor": "synthetic",
                "dtype": "float32",
                "channels": [{"index": i, "key": k, "units": "K"} for i, k in enumerate(BAND_KEYS)],
            }
        )
    )
    (meta / "dataset_info.json").write_text(
        json.dumps(
            {
                "format_version": 1,
                "source": "synthetic",
                "records": {"train": 0, "test": 0},
                "labels": ["semantic", "probability"],
                "recommended_pixel_shift": 0.0,
            }
        )
    )
    (meta / "neighbours.json").write_text(
        json.dumps(
            {
                "a0": {"prev": None, "next": "a1"},
                "a1": {"prev": "a0", "next": "a2"},
                "a2": {"prev": "a1", "next": None},
                "b0": {"prev": None, "next": "b1"},
                "b1": {"prev": "b0", "next": "b2"},
                "b2": {"prev": "b1", "next": None},
                "c0": {"prev": None, "next": "c1"},
                "c1": {"prev": "c0", "next": "c2"},
                "c2": {"prev": "c1", "next": None},
            }
        )
    )
    (root / "splits_val.txt").write_text("a0\na1\na2\n")  # validation is the whole ``a`` sequence
    return root


def _smoke_config(tmp_path: Path, root: Path) -> Path:
    """``mtg.yaml`` with only the tiny-CPU overrides applied; every other recipe option kept on."""
    raw = yaml.safe_load(MTG_CONFIG.read_text())
    raw["data"]["root"] = str(root)
    raw["data"]["crop_size"] = 32
    raw["data"]["image_size"] = 32
    raw["data"]["batch_size"] = 2
    raw["data"]["num_workers"] = 0
    raw["data"]["prefetch_factor"] = None  # prefetch_factor needs num_workers > 0
    raw["data"]["false_color"] = RECIPE
    raw["model"]["encoder_name"] = "tu-convnext_atto"  # tiny timm encoder, empty 1/2 scale
    raw["model"]["encoder_weights"] = None
    raw["training"]["epochs"] = 1
    raw["training"]["warmup_epochs"] = 0  # warmup_epochs must be smaller than epochs
    raw["training"]["init_from"] = None
    raw["training"]["init_revision"] = None
    raw["training"]["precision"] = "32-true"
    path = tmp_path / "mtg_smoke.yaml"
    path.write_text(yaml.safe_dump(raw))
    return path


def test_mtg_recipe_trains_exports_and_predicts_in_sequence(tmp_path, monkeypatch, capsys) -> None:
    """Train the MTG recipe (fed validation), export a bundle, export the val maps in time order."""
    import torch

    # MLflow on a sqlite store puts run artifacts under ./mlruns: keep them out of the checkout.
    monkeypatch.chdir(tmp_path)
    train_script = _load_script("mtg_train_script", SCRIPTS / "train.py")
    export_pretrained = _load_script("mtg_export_pretrained", SCRIPTS / "export_pretrained.py")
    export_predictions = _load_script("mtg_export_predictions", SCRIPTS / "export_predictions.py")

    root = _synthetic_mtg_root(tmp_path)
    config = _smoke_config(tmp_path, root)
    ckpt_root = tmp_path / "ckpts"
    bundle = tmp_path / "bundle"
    preds = tmp_path / "preds"
    mlflow_db = tmp_path / "mlflow.db"

    # scripts/train.py main hardcodes accelerator="gpu"; force CPU for the test. The training and
    # post-training evaluation it drives (the code under test) are unchanged.
    real_prepare = train_script.prepare_training
    monkeypatch.setattr(
        train_script,
        "prepare_training",
        lambda *a, **k: real_prepare(*a, **{**k, "accelerator": "cpu"}),
    )

    previous_precision = torch.get_float32_matmul_precision()
    monkeypatch.setattr(
        "sys.argv",
        [
            "mtg-smoke",  # sys.argv[0] is the program name; the flags follow
            "--config",
            str(config),
            "--checkpoint-root",
            str(ckpt_root),
            "--mlflow-uri",
            f"sqlite:////{mlflow_db}",
        ],
    )
    # The whole point: before the fix this crashed in the post-training evaluate_global (C1).
    torch.set_float32_matmul_precision("highest")
    try:
        train_script.main(train_script.parse_args())
    finally:
        torch.set_float32_matmul_precision(previous_precision)

    # Training wrote a best checkpoint (and MLflow the run): the crash is gone.
    checkpoints = sorted(ckpt_root.rglob("best-*.ckpt"))
    assert checkpoints, "training must write a best checkpoint"
    # ... and the post-training evaluation reached MLflow: these are the metrics C1 lost.
    import mlflow

    client = mlflow.MlflowClient(tracking_uri=f"sqlite:////{mlflow_db}")
    experiments = [e.experiment_id for e in client.search_experiments()]
    runs = client.search_runs(experiments)
    assert len(runs) == 1, "train.py logs exactly one MLflow run"
    logged = runs[0].data.metrics
    for key in ("final/val_dice_global", "final/val_threshold", "final/test_dice_global"):
        assert key in logged, f"the post-training metric {key} must be logged"
        assert 0.0 <= logged[key] <= 1.0, f"{key} is a score in [0, 1]"
    printed = capsys.readouterr().out
    assert "test: tiles, memory fed in time order" in printed, (
        "test is scored like validation, with the model's own previous maps, and says so"
    )

    # Export the checkpoint as a bundle (checks the bundle reproduces the checkpoint exactly).
    assert (
        export_pretrained.main(
            [
                "--checkpoint",
                str(checkpoints[0]),
                "--config",
                str(config),
                "--output-dir",
                str(bundle),
                "--metric",
                "val_dice=0.0",
                "--no-tta",
            ]
        )
        == 0
    )
    assert (bundle / "model.safetensors").is_file()
    assert (bundle / "config.json").is_file()

    # Export the val maps, fed sequentially in time order (track memory), one per val frame.
    assert (
        export_predictions.main(
            [
                "--bundle",
                str(bundle),
                "--config",
                str(config),
                "--split",
                "val",
                "--out",
                str(preds),
                "--no-tta",
                "--device",
                "cpu",
            ]
        )
        == 0
    )

    maps = sorted(p.name for p in preds.glob("*.npy"))
    assert maps == ["a0.npy", "a1.npy", "a2.npy"], "one map per validation frame"
    for path in preds.glob("*.npy"):
        array = np.load(path)
        assert array.shape == (64, 64), "the whole 64 px frame, tiled from the 32 px native size"
        assert array.dtype == np.float32
        assert np.isfinite(array).all(), "probabilities are finite"
        assert array.min() >= 0.0, "sigmoid probabilities stay >= 0"
        assert array.max() <= 1.0, "sigmoid probabilities stay <= 1"

    manifest = json.loads((preds / "manifest.json").read_text())
    assert manifest["track_memory"] is True, "the recipe's bundle is a track-memory one"
    assert manifest["n_scenes"] == 3
