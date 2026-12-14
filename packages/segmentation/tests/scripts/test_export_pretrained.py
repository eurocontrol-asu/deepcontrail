"""Tests for scripts/export_pretrained.py — Lightning checkpoint -> pretrained bundle."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
import torch
import yaml

if TYPE_CHECKING:
    from types import ModuleType

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "export_pretrained.py"
RECIPE = {
    "channels": [
        {"bands": ["ir_123", "ir_105"], "bounds": [-4, 2]},
        {"bands": ["ir_105", "ir_87"], "bounds": [-4, 5]},
        {"bands": ["ir_105"], "bounds": [243, 303]},
    ]
}


def _load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("export_pretrained", SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _checkpoint(
    tmp_path: Path,
    root: Path,
    *,
    model_extra: dict[str, object] | None = None,
    data_extra: dict[str, object] | None = None,
) -> tuple[Path, Path, torch.nn.Module]:
    """Save a tiny trained-model checkpoint, as Lightning does, and its experiment YAML.

    ``model_extra`` and ``data_extra`` are added to the model and data sections (e.g. a temporal model).
    """
    from deepcontrail.segmentation.losses import LossConfig, build_loss
    from deepcontrail.segmentation.models import ModelConfig, build_model
    from deepcontrail.segmentation.training import SegmentationModule

    model_cfg = {
        "architecture": "Unet",
        "encoder_name": "resnet18",
        "encoder_weights": None,
        **(model_extra or {}),
    }
    torch.manual_seed(0)
    module = SegmentationModule(
        model=build_model(ModelConfig(**model_cfg)),
        loss_fn=build_loss(LossConfig(name="bce")),
        lr=1e-4,
        weight_decay=0.0,
        scheduler="CosineAnnealingLR",
        epochs=1,
        native_size=16,
    )
    ckpt = tmp_path / "best-val_dice=0.5000.ckpt"
    torch.save({"state_dict": module.state_dict(), "hyper_parameters": dict(module.hparams)}, ckpt)
    config = tmp_path / "experiment.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "data": {
                    "root": str(root),
                    "false_color": RECIPE,
                    "image_size": 32,
                    **(data_extra or {}),
                },
                "model": model_cfg,
            }
        )
    )
    return ckpt, config, module.model.eval()


def test_export_writes_a_bundle_with_the_checkpoint_weights(tmp_path: Path, synthetic_root: Path):
    from deepcontrail.segmentation.pretrained import load_pretrained

    ckpt, config, model = _checkpoint(tmp_path, synthetic_root)
    out = tmp_path / "bundle"

    code = _load_script().main(
        ["--checkpoint", str(ckpt), "--config", str(config), "--output-dir", str(out)]
    )

    assert code == 0
    loaded = load_pretrained(out)
    x = torch.randn(1, 3, 32, 32)
    with torch.no_grad():
        assert torch.equal(loaded.model(x), model(x)), (
            "the bundle must hold the checkpoint's weights"
        )
    assert loaded.config.native_size == 16, "native size comes from the checkpoint"
    assert loaded.config.image_size == 32
    assert loaded.config.false_color.channels[2].bands == ("ir_105",)


def _exported_version(out: Path) -> int:
    import json

    return json.loads((out / "config.json").read_text())["format_version"]


def test_export_writes_format_1_for_a_goes_bundle(tmp_path: Path, synthetic_root: Path):
    """A plain GOES checkpoint exports at format 1, still readable by the released 0.3.x."""
    ckpt, config, _ = _checkpoint(tmp_path, synthetic_root)
    out = tmp_path / "bundle"

    code = _load_script().main(
        ["--checkpoint", str(ckpt), "--config", str(config), "--output-dir", str(out)]
    )

    assert code == 0
    assert _exported_version(out) == 1, "a GOES bundle stays at format 1"


def test_export_writes_format_2_for_a_temporal_bundle(tmp_path: Path, synthetic_root: Path):
    """A temporal checkpoint exports at format 2, not mislabelled as 0.3.x-readable."""
    ckpt, config, _ = _checkpoint(
        tmp_path,
        synthetic_root,
        model_extra={"in_channels": 9, "temporal_fusion": "features"},
        data_extra={"neighbour_frames": 1},
    )
    out = tmp_path / "bundle"

    code = _load_script().main(
        ["--checkpoint", str(ckpt), "--config", str(config), "--output-dir", str(out)]
    )

    assert code == 0
    assert _exported_version(out) == 2, "a temporal bundle goes to format 2"


@pytest.mark.parametrize("fusion", ["input", "features"])
def test_export_checks_a_temporal_model_on_its_own_input_channels(
    tmp_path: Path, synthetic_root: Path, fusion: str
):
    from deepcontrail.segmentation.pretrained import load_pretrained

    ckpt, config, model = _checkpoint(
        tmp_path,
        synthetic_root,
        model_extra={"in_channels": 9, "temporal_fusion": fusion},
        data_extra={"neighbour_frames": 1},
    )
    out = tmp_path / "bundle"

    code = _load_script().main(
        ["--checkpoint", str(ckpt), "--config", str(config), "--output-dir", str(out)]
    )

    assert code == 0, "a temporal (3-frame, 9-channel) model must export"
    assert (out / "README.md").exists(), "the export must run to the end and write the model card"
    loaded = load_pretrained(out)
    assert loaded.config.neighbour_frames == 1, "the bundle records the temporal context"
    x = torch.randn(1, 9, 32, 32, generator=torch.manual_seed(1))
    with torch.no_grad():
        assert torch.equal(loaded.model(x), model(x)), (
            "the bundle must hold the checkpoint's weights"
        )


def test_export_checks_a_track_memory_model_with_its_memory_channel(
    tmp_path: Path, synthetic_root: Path
):
    from deepcontrail.segmentation.pretrained import load_pretrained

    ckpt, config, model = _checkpoint(tmp_path, synthetic_root, model_extra={"track_memory": True})
    out = tmp_path / "bundle"

    code = _load_script().main(
        ["--checkpoint", str(ckpt), "--config", str(config), "--output-dir", str(out)]
    )

    assert code == 0, "a track-memory model (image channels + 1 memory channel) must export"
    assert (out / "README.md").exists(), "the export must run to the end and write the model card"
    loaded = load_pretrained(out)
    x = torch.randn(1, 4, 32, 32, generator=torch.manual_seed(1))
    with torch.no_grad():
        assert torch.equal(loaded.model(x), model(x)), (
            "the bundle must hold the checkpoint's weights, memory layers included"
        )


def test_export_requires_a_config(tmp_path: Path, synthetic_root: Path):
    """A config is required: exporting without it silently used a reference recipe."""
    ckpt, _, _ = _checkpoint(tmp_path, synthetic_root)

    with pytest.raises(SystemExit):
        _load_script().main(["--checkpoint", str(ckpt), "--output-dir", str(tmp_path / "bundle")])


def test_export_records_no_tta_when_asked(tmp_path: Path, synthetic_root: Path):
    """The `--no-tta` flag is recorded in the bundle's config.json."""
    import json

    ckpt, config, _ = _checkpoint(tmp_path, synthetic_root)
    out = tmp_path / "bundle"

    _load_script().main(
        ["--checkpoint", str(ckpt), "--config", str(config), "--output-dir", str(out), "--no-tta"]
    )  # fmt: skip

    tta = json.loads((out / "config.json").read_text())["tta"]
    assert tta is False, "--no-tta must record tta=false in the bundle config"


def test_export_records_metrics_and_provenance(tmp_path: Path, synthetic_root: Path):
    from deepcontrail.segmentation.pretrained import load_pretrained

    ckpt, config, _ = _checkpoint(tmp_path, synthetic_root)
    out = tmp_path / "bundle"

    _load_script().main(
        [
            "--checkpoint", str(ckpt), "--config", str(config), "--output-dir", str(out),
            "--metric", "test_dice_tta_at_0.5=0.696", "--run-name", "my-run",
        ]
    )  # fmt: skip

    loaded = load_pretrained(out)
    assert loaded.config.metrics == {"test_dice_tta_at_0.5": 0.696}
    assert loaded.config.provenance["run_name"] == "my-run"
    assert loaded.config.provenance["checkpoint"] == ckpt.name
    assert "deepcontrail_version" in loaded.config.provenance


def test_export_records_no_data_export_when_the_dataset_has_none(
    tmp_path: Path, synthetic_root: Path
):
    from deepcontrail.segmentation.pretrained import load_pretrained

    ckpt, config, _ = _checkpoint(tmp_path, synthetic_root)  # dataset_info has no "export"
    out = tmp_path / "bundle"

    _load_script().main(
        ["--checkpoint", str(ckpt), "--config", str(config), "--output-dir", str(out)]
    )

    provenance = load_pretrained(out).config.provenance
    assert provenance["data_source"] == "synthetic"
    assert "data_export" not in provenance, "no export recorded, not the string 'None'"


def test_export_records_the_data_export_when_the_dataset_has_one(
    tmp_path: Path, synthetic_root: Path
):
    import json

    from deepcontrail.segmentation.pretrained import load_pretrained

    info_path = synthetic_root / "metadata" / "dataset_info.json"
    info_path.write_text(json.dumps({**json.loads(info_path.read_text()), "export": "20250305"}))
    ckpt, config, _ = _checkpoint(tmp_path, synthetic_root)
    out = tmp_path / "bundle"

    _load_script().main(
        ["--checkpoint", str(ckpt), "--config", str(config), "--output-dir", str(out)]
    )

    assert load_pretrained(out).config.provenance["data_export"] == "20250305"


def test_export_writes_a_draft_model_card(tmp_path: Path, synthetic_root: Path):
    ckpt, config, _ = _checkpoint(tmp_path, synthetic_root)
    out = tmp_path / "bundle"

    _load_script().main(
        [
            "--checkpoint", str(ckpt), "--config", str(config), "--output-dir", str(out),
            "--metric", "test_dice_tta_at_0.5=0.696",
        ]
    )  # fmt: skip

    card = (out / "README.md").read_text()
    assert "load_pretrained" in card, "the card shows how to use the weights"
    assert "test_dice_tta_at_0.5" in card
    assert "ir_123 - ir_105" in card, "the card states the composite recipe"
    assert "TO FILL IN" in card, "licence and attribution are decided by a person"


def _card(tmp_path: Path, synthetic_root: Path, **extra: dict) -> str:
    """Export a bundle built with ``extra`` checkpoint options; return its model card."""
    ckpt, config, _ = _checkpoint(tmp_path, synthetic_root, **extra)
    out = tmp_path / "bundle"
    _load_script().main(
        ["--checkpoint", str(ckpt), "--config", str(config), "--output-dir", str(out)]
    )
    return (out / "README.md").read_text()


def test_model_card_of_a_single_frame_bundle_uses_predict(tmp_path: Path, synthetic_root: Path):
    card = _card(tmp_path, synthetic_root)

    assert "predict(model, composite" in card, "one composite, one call, as before"
    assert "predict_sequence" not in card, "a single-frame model needs no sequence"


def test_model_card_states_the_windows_and_the_resize_of_an_upscaling_bundle(
    tmp_path: Path, synthetic_root: Path
):
    card = _card(tmp_path, synthetic_root)  # native_size 16, image_size 32

    assert "windows of 16 px" in card, "predict cuts a scene into native_size windows"
    assert "overlapping by half" in card, "a larger scene is tiled, not resized as a whole"
    assert "resized to 32 px" in card, "each window goes to the network at image_size"


def test_model_card_of_a_bundle_at_its_native_size_claims_no_resize(
    tmp_path: Path, synthetic_root: Path
):
    card = _card(tmp_path, synthetic_root, data_extra={"image_size": 16})

    assert "windows of 16 px" in card
    assert "resized to" not in card, "a window already at the network's size is not resized"


def test_model_card_of_a_temporal_bundle_uses_predict_sequence(
    tmp_path: Path, synthetic_root: Path
):
    card = _card(
        tmp_path,
        synthetic_root,
        model_extra={"in_channels": 9, "temporal_fusion": "features"},
        data_extra={"neighbour_frames": 1},
    )

    assert "predict_sequence(model, composites" in card, (
        "a 3-frame model refuses one 3-channel composite: the card must use predict_sequence"
    )
    assert "predict(model, composite" not in card, "the single-frame example would fail"
    assert "3 consecutive frames" in card, "the input states how many frames the model stacks"


def test_model_card_of_a_track_memory_bundle_explains_the_memory(
    tmp_path: Path, synthetic_root: Path
):
    card = _card(tmp_path, synthetic_root, model_extra={"track_memory": True})

    assert "predict_sequence(model, composites" in card, "the memory is fed by predict_sequence"
    assert "previous frame" in card, "the input states that the memory is the previous map"


def _instance_files(tmp_path: Path, *, tta: bool | None) -> tuple[Path, Path]:
    """Write a pipeline YAML and a tree-less score model trained with it."""
    instance = pytest.importorskip("deepcontrail.instance")
    config = instance.InstancePipelineConfig()
    pipeline, score = tmp_path / "pipeline.yaml", tmp_path / "score.json"
    config.to_yaml(pipeline)
    trained_on = {} if tta is None else {"tta": tta}
    instance.ScoreModel(0.5, (), config, trained_on=trained_on).to_json(score)
    return pipeline, score


def test_export_ships_the_instance_step_in_the_bundle(tmp_path: Path, synthetic_root: Path):
    pipeline, score = _instance_files(tmp_path, tta=True)  # skips without deepcontrail-instance
    from deepcontrail.instance import load_instance_step

    ckpt, config, _ = _checkpoint(tmp_path, synthetic_root)
    out = tmp_path / "bundle"

    _load_script().main(
        ["--checkpoint", str(ckpt), "--config", str(config), "--output-dir", str(out),
         "--instance-pipeline", str(pipeline), "--score-model", str(score)]
    )  # fmt: skip

    step = load_instance_step(out, tta=True)
    assert step.score_model is not None, "the score model travels with the weights it fits"
    assert "load_instance_step" in (out / "README.md").read_text(), "the card shows how to use it"


def test_export_refuses_a_score_model_made_with_the_other_tta(tmp_path: Path, synthetic_root: Path):
    pipeline, score = _instance_files(tmp_path, tta=False)
    ckpt, config, _ = _checkpoint(tmp_path, synthetic_root)

    with pytest.raises(ValueError, match="TTA"):
        _load_script().main(
            ["--checkpoint", str(ckpt), "--config", str(config), "--output-dir",
             str(tmp_path / "bundle"), "--instance-pipeline", str(pipeline),
             "--score-model", str(score)]
        )  # fmt: skip


def test_export_score_model_needs_its_pipeline(tmp_path: Path, synthetic_root: Path):
    _, score = _instance_files(tmp_path, tta=True)
    ckpt, config, _ = _checkpoint(tmp_path, synthetic_root)

    with pytest.raises(SystemExit):
        _load_script().main(
            ["--checkpoint", str(ckpt), "--config", str(config), "--output-dir",
             str(tmp_path / "bundle"), "--score-model", str(score)]
        )  # fmt: skip
