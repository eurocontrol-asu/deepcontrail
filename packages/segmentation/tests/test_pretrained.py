"""Tests for deepcontrail.segmentation.pretrained — weight bundles, loading and prediction."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import numpy as np
import pytest
import torch

if TYPE_CHECKING:
    from pathlib import Path

RECIPE = {
    "channels": [
        {"bands": ["ir_123", "ir_105"], "bounds": [-4, 2]},
        {"bands": ["ir_105", "ir_87"], "bounds": [-4, 5]},
        {"bands": ["ir_105"], "bounds": [243, 303]},
    ]
}


def _config(**overrides: object):  # noqa: ANN202
    from deepcontrail.segmentation.pretrained import (
        BUNDLE_FORMAT_VERSION,
        PretrainedConfig,
        required_format_version,
    )

    # A temporal/track-memory bundle is format 2; a plain GOES one stays format 1. Build with a
    # placeholder version (a format-1 file with these fields would be refused) then set the minimum.
    config = PretrainedConfig.model_validate(
        {
            "format_version": BUNDLE_FORMAT_VERSION,
            "model": {
                "architecture": "Unet",
                "encoder_name": "resnet18",
                "encoder_weights": None,
                "in_channels": 3,
                "classes": 1,
            },
            "false_color": RECIPE,
            "image_size": 32,
            "native_size": 16,
        }
        | overrides
    )
    return config.model_copy(update={"format_version": required_format_version(config)})


def _model(seed: int = 0) -> torch.nn.Module:
    from deepcontrail.segmentation.models import build_model

    torch.manual_seed(seed)
    return build_model(_config().model).eval()


def _composite(n: int | None = None, seed: int = 0) -> np.ndarray:
    shape = (16, 16, 3) if n is None else (n, 16, 16, 3)
    return np.random.RandomState(seed).uniform(0, 1, shape).astype(np.float32)


class _ConstantLogit(torch.nn.Module):
    """A network whose logit is the same value for every pixel, whatever the input is.

    ``predict`` applies the sigmoid, so it returns the corresponding probability everywhere;
    a larger scene then exercises the tile blend, which must return that probability exactly
    (the tent weights sum to one).
    """

    def __init__(self, probability: float) -> None:
        super().__init__()
        logit = float(np.log(probability / (1.0 - probability)))
        self.register_buffer("logit", torch.tensor(logit, dtype=torch.float32))
        # A parameter so Pretrained.device (which reads the first weight) has one to return;
        # it is never used, the forward pass ignores the input entirely.
        self.probe = torch.nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.full((x.shape[0], 1, x.shape[2], x.shape[3]), self.logit, dtype=x.dtype)


# --- bundle on disk ---------------------------------------------------------------------


def test_save_pretrained_writes_weights_and_config(tmp_path: Path):
    from deepcontrail.segmentation.pretrained import save_pretrained

    save_pretrained(_model(), _config(), tmp_path)

    assert (tmp_path / "model.safetensors").is_file()
    config = json.loads((tmp_path / "config.json").read_text())
    assert config["format_version"] == 1
    assert config["false_color"]["channels"][1]["bands"] == ["ir_105", "ir_87"]


def test_load_pretrained_round_trip_gives_identical_outputs(tmp_path: Path):
    from deepcontrail.segmentation.pretrained import load_pretrained, save_pretrained

    model = _model()
    save_pretrained(model, _config(), tmp_path)
    x = torch.randn(2, 3, 32, 32)

    loaded = load_pretrained(tmp_path)

    with torch.no_grad():
        assert torch.equal(loaded.model(x), model(x)), "the bundle must hold the exact weights"
    assert loaded.config == _config()


def test_load_pretrained_never_downloads_encoder_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from deepcontrail.segmentation import pretrained

    save_pretrained = pretrained.save_pretrained
    save_pretrained(
        _model(),
        _config(model=_config().model.model_copy(update={"encoder_weights": "imagenet"})),
        tmp_path,
    )
    built = []
    real_build = pretrained.build_model
    monkeypatch.setattr(pretrained, "build_model", lambda cfg: built.append(cfg) or real_build(cfg))

    pretrained.load_pretrained(tmp_path)

    assert built[0].encoder_weights is None, "weights come from model.safetensors"


def test_load_pretrained_from_the_hub_downloads_the_bundle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import huggingface_hub

    from deepcontrail.segmentation.pretrained import load_pretrained, save_pretrained

    save_pretrained(_model(), _config(), tmp_path)
    calls: list[dict] = []

    def fake_snapshot_download(**kwargs: object) -> str:
        calls.append(kwargs)
        return str(tmp_path)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot_download)

    loaded = load_pretrained("eurocontrol-asu/some-model", revision="v0.1.0")

    assert calls[0]["repo_id"] == "eurocontrol-asu/some-model"
    assert calls[0]["revision"] == "v0.1.0"
    assert loaded.config.image_size == 32


def test_load_pretrained_exposes_the_bundle_folder(tmp_path: Path):
    from deepcontrail.segmentation.pretrained import load_pretrained, save_pretrained

    save_pretrained(_model(), _config(), tmp_path)

    loaded = load_pretrained(tmp_path)

    assert loaded.directory == tmp_path, "optional files of the bundle are read from this folder"


def test_load_pretrained_from_the_hub_also_fetches_the_optional_instance_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import huggingface_hub

    from deepcontrail.segmentation.pretrained import load_pretrained, save_pretrained

    save_pretrained(_model(), _config(), tmp_path)
    calls: list[dict] = []

    def fake_snapshot_download(**kwargs: object) -> str:
        calls.append(kwargs)
        return str(tmp_path)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot_download)

    loaded = load_pretrained("eurocontrol-asu/some-model")

    patterns = set(calls[0]["allow_patterns"])
    assert {"instance_pipeline.yaml", "score_model.json"} <= patterns, (
        "a bundle may carry the instance step; downloading only the network would drop it"
    )
    assert loaded.directory == tmp_path


def test_load_pretrained_missing_bundle_file_is_a_clear_error(tmp_path: Path):
    from deepcontrail.segmentation.pretrained import load_pretrained, save_pretrained

    save_pretrained(_model(), _config(), tmp_path)
    (tmp_path / "model.safetensors").unlink()

    with pytest.raises(FileNotFoundError, match=r"model\.safetensors"):
        load_pretrained(tmp_path)


def test_pretrained_config_rejects_unknown_fields():
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        _config(epochs=40)


# --- predict ----------------------------------------------------------------------------


def test_predict_returns_probabilities_at_the_input_size():
    from deepcontrail.segmentation.pretrained import Pretrained, predict

    probs = predict(Pretrained(_model(), _config()), _composite())

    assert probs.shape == (16, 16), "probabilities come back at the composite's resolution"
    assert probs.dtype == np.float32
    assert probs.min() >= 0.0
    assert probs.max() <= 1.0


@pytest.mark.parametrize("configured", [True, False])
def test_predict_without_tta_argument_follows_the_model_config(configured: bool):
    from deepcontrail.segmentation.pretrained import Pretrained, predict

    pretrained = Pretrained(_model(), _config(tta=configured))
    composite = _composite()

    default = predict(pretrained, composite)

    with_tta = predict(pretrained, composite, tta=True)
    without_tta = predict(pretrained, composite, tta=False)
    assert not np.allclose(with_tta, without_tta), "the test model must give different TTA output"
    expected = with_tta if configured else without_tta
    np.testing.assert_allclose(
        default,
        expected,
        atol=1e-6,
        err_msg="predict uses TTA exactly when the model's config says so",
    )


def test_predict_explicit_tta_overrides_the_model_config():
    from deepcontrail.segmentation.pretrained import Pretrained, predict

    composite = _composite()
    with_tta = Pretrained(_model(), _config(tta=True))
    without_tta = Pretrained(with_tta.model, _config(tta=False))

    np.testing.assert_allclose(
        predict(with_tta, composite, tta=False), predict(without_tta, composite), atol=1e-6
    )


def test_predict_accepts_a_batch():
    from deepcontrail.segmentation.pretrained import Pretrained, predict

    pretrained = Pretrained(_model(), _config())
    batch = _composite(n=3)

    probs = predict(pretrained, batch, batch_size=2)

    assert probs.shape == (3, 16, 16)
    np.testing.assert_allclose(probs[1], predict(pretrained, batch[1]), atol=1e-6)


def test_predict_rejects_a_composite_that_is_not_three_channels():
    from deepcontrail.segmentation.pretrained import Pretrained, predict

    with pytest.raises(ValueError, match="3"):
        predict(Pretrained(_model(), _config()), np.zeros((16, 16, 10), np.float32))


def test_predict_rejects_wrong_channel_count_for_context():
    """A k=1 bundle expects 9 channels, so a plain 3-channel composite is rejected."""
    from deepcontrail.segmentation.pretrained import Pretrained, predict

    pretrained = Pretrained(_model(), _config(neighbour_frames=1))

    with pytest.raises(ValueError, match="9"):
        predict(pretrained, _composite())  # (16, 16, 3), needs 9


def test_predict_accepts_9_channels_with_context_1():
    from deepcontrail.segmentation.models import build_model
    from deepcontrail.segmentation.pretrained import Pretrained, predict

    model_cfg = _config().model.model_copy(update={"in_channels": 9})
    pretrained = Pretrained(build_model(model_cfg).eval(), _config(neighbour_frames=1))
    composite = np.random.RandomState(0).uniform(0, 1, (16, 16, 9)).astype(np.float32)

    probs = predict(pretrained, composite, tta=False)

    assert probs.shape == (16, 16), "a 9-channel composite comes back at the composite's resolution"
    assert probs.dtype == np.float32
    assert probs.min() >= 0.0
    assert probs.max() <= 1.0


def test_pretrained_config_round_trip_keeps_neighbour_frames(tmp_path: Path):
    from deepcontrail.segmentation.pretrained import load_pretrained, save_pretrained

    save_pretrained(_model(), _config(neighbour_frames=1), tmp_path)

    loaded = load_pretrained(tmp_path)

    assert loaded.config.neighbour_frames == 1, (
        "neighbour_frames must survive the bundle round trip"
    )


def test_save_pretrained_writes_neighbour_frames(tmp_path: Path):
    """The saved bundle uses the new key, never the old context_frames one."""
    from deepcontrail.segmentation.pretrained import save_pretrained

    save_pretrained(_model(), _config(neighbour_frames=1), tmp_path)

    text = (tmp_path / "config.json").read_text()
    assert '"neighbour_frames"' in text, "the saved bundle records the new key"
    assert '"context_frames"' not in text, "the saved bundle must not keep the old key"


def test_load_pretrained_reads_the_old_context_frames_key(tmp_path: Path):
    """A bundle exported before the rename (old context_frames key) is still read."""
    from deepcontrail.segmentation.pretrained import load_pretrained, save_pretrained

    save_pretrained(_model(), _config(neighbour_frames=1), tmp_path)
    cfg = tmp_path / "config.json"
    cfg.write_text(cfg.read_text().replace('"neighbour_frames"', '"context_frames"'))

    loaded = load_pretrained(tmp_path)

    assert loaded.config.neighbour_frames == 1, (
        "the pre-rename context_frames key is still read into neighbour_frames"
    )


def test_predict_scene_smaller_than_native_raises():
    from deepcontrail.segmentation.pretrained import Pretrained, predict

    with pytest.raises(ValueError, match="smaller than"):
        predict(Pretrained(_model(), _config()), np.zeros((8, 8, 3), np.float32))


def test_predict_batch_smaller_than_native_in_any_scene_raises():
    from deepcontrail.segmentation.pretrained import Pretrained, predict

    with pytest.raises(ValueError, match="smaller than"):
        predict(Pretrained(_model(), _config()), np.zeros((2, 8, 8, 3), np.float32))


def test_predict_rejects_an_integer_composite():
    from deepcontrail.segmentation.pretrained import Pretrained, predict

    with pytest.raises(ValueError, match="float composite"):
        predict(Pretrained(_model(), _config()), np.zeros((16, 16, 3), np.uint8))


def test_predict_rejects_a_composite_with_nan():
    from deepcontrail.segmentation.pretrained import Pretrained, predict

    composite = _composite()
    composite[0, 0, 0] = np.nan

    with pytest.raises(ValueError, match="NaN"):
        predict(Pretrained(_model(), _config()), composite)


def test_predict_rejects_values_outside_zero_one():
    from deepcontrail.segmentation.pretrained import Pretrained, predict

    composite = _composite()
    composite[0, 0, 0] = 1.5

    with pytest.raises(ValueError, match="composite values must be in"):
        predict(Pretrained(_model(), _config()), composite)


def test_predict_rejects_an_empty_batch():
    from deepcontrail.segmentation.pretrained import Pretrained, predict

    with pytest.raises(ValueError, match="empty batch"):
        predict(Pretrained(_model(), _config()), np.zeros((0, 16, 16, 3), np.float32))


def test_predict_rejects_a_batch_size_below_one():
    from deepcontrail.segmentation.pretrained import Pretrained, predict

    with pytest.raises(ValueError, match="batch_size"):
        predict(Pretrained(_model(), _config()), _composite(), batch_size=0)


# --- larger scenes: tiled and blended ---------------------------------------------------


def test_blend_weights_are_positive_and_peak_at_the_centre():
    from deepcontrail.segmentation.pretrained import _blend_weights

    weight = _blend_weights(16)

    assert weight.dtype == np.float32
    assert weight.shape == (16, 16)
    assert weight.min() > 0.0, "edges must still contribute, so overlapping tiles always blend"
    centre = weight.max()
    assert weight[8, 8] == centre, "the tile centre counts most"
    assert weight[0, 0] < centre, "an edge counts less than the centre"
    np.testing.assert_allclose(weight, weight.T, err_msg="tent weights are symmetric")
    np.testing.assert_allclose(weight, weight[::-1, ::-1], err_msg="and symmetric about the centre")


def test_predict_native_size_output_is_unchanged():
    from deepcontrail.segmentation.pretrained import (
        Pretrained,
        _AtInputSize,
        _blend_weights,
        _prepare,
        predict,
    )

    pretrained = Pretrained(_model(), _config())
    composite = _composite()  # exactly native size (16 x 16)
    probs = predict(pretrained, composite, tta=False)

    # A native scene is a single tile covering itself; blending that one full-cover tile (whose
    # tent weights normalise to one) must return the same probabilities the native path returns.
    network = _AtInputSize(pretrained.model, (16, 16)).eval()
    with torch.no_grad():
        tile = torch.sigmoid(network(_prepare(composite, pretrained.config, 0.0)[None]))[
            0, 0
        ].numpy()
    blended = (_blend_weights(16).astype(np.float64) * tile) / _blend_weights(16).astype(np.float64)

    assert probs.shape == (16, 16)
    np.testing.assert_allclose(probs, blended, atol=1e-6, err_msg="native size is one full tile")


def test_predict_larger_scene_returns_its_full_size():
    from deepcontrail.segmentation.pretrained import Pretrained, predict

    composite = np.random.RandomState(0).uniform(0, 1, (40, 24, 3)).astype(np.float32)

    probs = predict(Pretrained(_model(), _config()), composite)

    assert probs.shape == (40, 24), "a larger scene comes back at its own size, not resized"
    assert probs.dtype == np.float32
    assert probs.min() >= 0.0
    assert probs.max() <= 1.0


def test_predict_larger_scene_of_a_constant_model_is_that_constant():
    from deepcontrail.segmentation.pretrained import Pretrained, predict

    probability = 0.7
    model = _ConstantLogit(probability)
    pretrained = Pretrained(model, _config())
    composite = np.random.RandomState(0).uniform(0, 1, (40, 24, 3)).astype(np.float32)

    probs = predict(pretrained, composite, tta=False)

    np.testing.assert_allclose(
        probs, probability, atol=1e-6, err_msg="blended weights sum to one, so a constant stays"
    )


def test_predict_tiles_match_native_predictions_where_only_one_tile_covers():
    from deepcontrail.segmentation.pretrained import Pretrained, predict

    pretrained = Pretrained(_model(), _config())
    # native 16, scene 16 x 32: columns 0..7 are covered only by the leftmost tile.
    composite = np.random.RandomState(1).uniform(0, 1, (16, 32, 3)).astype(np.float32)

    blended = predict(pretrained, composite, tta=False)
    left_tile = predict(pretrained, composite[:, :16], tta=False)

    np.testing.assert_allclose(
        blended[:, :8],
        left_tile[:, :8],
        atol=1e-6,
        err_msg="a pixel covered by a single tile is that tile's prediction, unchanged",
    )


def test_predict_batch_of_larger_scenes_returns_a_batch():
    from deepcontrail.segmentation.pretrained import Pretrained, predict

    batch = np.random.RandomState(2).uniform(0, 1, (2, 40, 24, 3)).astype(np.float32)
    pretrained = Pretrained(_model(), _config())

    probs = predict(pretrained, batch, batch_size=2)

    assert probs.shape == (2, 40, 24), "a batch of larger scenes comes back as a batch"
    np.testing.assert_allclose(probs[1], predict(pretrained, batch[1]), atol=1e-6)


def test_predict_accepts_a_float64_composite_in_range():
    from deepcontrail.segmentation.pretrained import Pretrained, predict

    composite = np.random.RandomState(0).uniform(0, 1, (16, 16, 3)).astype(np.float64)

    probs = predict(Pretrained(_model(), _config()), composite)

    assert probs.shape == (16, 16), "a float64 composite in [0, 1] is a valid single input"


def test_predict_matches_the_training_pipeline(synthetic_root: Path):
    """Same composite, resize, normalisation and output resize as SegmentationDataset."""
    from deepcontrail.core.false_color import false_color_from_spectral
    from deepcontrail.segmentation import SegmentationDataConfig, SegmentationDataset
    from deepcontrail.segmentation.losses import LossConfig, build_loss
    from deepcontrail.segmentation.pretrained import Pretrained, predict
    from deepcontrail.segmentation.training import SegmentationModule, tta_predict

    data_cfg = SegmentationDataConfig(
        root=str(synthetic_root), split="test", false_color=RECIPE, image_size=32
    )
    dataset = SegmentationDataset(data_cfg)
    model = _model()
    module = SegmentationModule(
        model=model,
        loss_fn=build_loss(LossConfig(name="bce")),
        lr=1e-4,
        weight_decay=0.0,
        scheduler="CosineAnnealingLR",
        epochs=1,
        native_size=16,
    ).eval()
    image, _ = dataset[0]
    bands = np.load(synthetic_root / "spectral_bands" / "test" / f"{dataset.stems[0]}.npy")
    composite = false_color_from_spectral(bands, data_cfg.false_color, dataset.manifest)
    pretrained = Pretrained(model, _config())

    with torch.no_grad():
        expected = torch.sigmoid(module(image[None]))[0, 0].numpy()
        expected_tta = tta_predict(module, image[None])[0].numpy()

    np.testing.assert_allclose(predict(pretrained, composite, tta=False), expected, atol=1e-6)
    np.testing.assert_allclose(predict(pretrained, composite, tta=True), expected_tta, atol=1e-6)


def test_predict_applies_the_pixel_shift():
    from deepcontrail.core.readers import shift_image
    from deepcontrail.segmentation.pretrained import Pretrained, predict

    pretrained = Pretrained(_model(), _config())
    composite = _composite()

    shifted = predict(pretrained, composite, pixel_shift=0.5)

    np.testing.assert_allclose(shifted, predict(pretrained, shift_image(composite, 0.5)), atol=1e-6)
    assert not np.allclose(shifted, predict(pretrained, composite))


def test_segmentation_package_exports_the_pretrained_api():
    import deepcontrail.segmentation as seg

    assert callable(seg.load_pretrained)
    assert callable(seg.predict)


# --- bundle format version ----------------------------------------------------------------


def test_required_format_version_is_1_for_a_goes_bundle_and_2_for_a_temporal_one():
    from deepcontrail.segmentation.pretrained import required_format_version

    assert required_format_version(_config()) == 1, "a plain GOES bundle stays at format 1"
    assert required_format_version(_config(neighbour_frames=1)) == 2, (
        "a temporal bundle needs format 2"
    )


def test_required_format_version_is_2_for_track_memory_and_for_nan_fill():
    from deepcontrail.core.false_color import FalseColorConfig
    from deepcontrail.segmentation.pretrained import required_format_version

    track_memory = _config().model_copy(
        update={"model": _config().model.model_copy(update={"track_memory": True})}
    )
    assert required_format_version(track_memory) == 2, "a track-memory bundle needs format 2"

    nan_fill = _config(false_color=FalseColorConfig(**RECIPE, nan_fill=0.5))
    assert required_format_version(nan_fill) == 2, "a NaN-fill bundle needs format 2"


def test_save_pretrained_writes_format_1_for_a_goes_bundle(tmp_path: Path):
    """A plain GOES bundle is written at format 1, still readable by the released 0.3.x."""
    from deepcontrail.segmentation.pretrained import save_pretrained

    save_pretrained(_model(), _config(), tmp_path)
    config = json.loads((tmp_path / "config.json").read_text())
    assert config["format_version"] == 1


def test_save_pretrained_writes_format_2_for_a_temporal_bundle(tmp_path: Path):
    """A temporal bundle is written at format 2, so it is not mislabelled as 0.3.x-readable."""
    from deepcontrail.segmentation.models import ModelConfig, build_model
    from deepcontrail.segmentation.pretrained import (
        BUNDLE_FORMAT_VERSION,
        PretrainedConfig,
        required_format_version,
        save_pretrained,
    )

    model_cfg = ModelConfig(
        architecture="Unet",
        encoder_name="resnet18",
        encoder_weights=None,
        in_channels=9,
        temporal_fusion="features",
    )
    config = PretrainedConfig(
        format_version=BUNDLE_FORMAT_VERSION,  # placeholder; set to the minimum below
        model=model_cfg,
        false_color=RECIPE,
        image_size=32,
        native_size=16,
        neighbour_frames=1,
    )
    config = config.model_copy(update={"format_version": required_format_version(config)})
    save_pretrained(build_model(model_cfg), config, tmp_path)
    version = json.loads((tmp_path / "config.json").read_text())["format_version"]
    assert version == 2, "a temporal bundle must be written at format 2"


def test_a_format_1_config_with_a_format_2_field_is_rejected():
    """A config that claims format 1 while using a format-2 field is refused, naming the field."""
    from pydantic import ValidationError

    from deepcontrail.segmentation.models import ModelConfig
    from deepcontrail.segmentation.pretrained import PretrainedConfig

    with pytest.raises(ValidationError, match="neighbour_frames"):
        PretrainedConfig(
            format_version=1,
            model=ModelConfig(in_channels=9, temporal_fusion="features"),
            false_color=RECIPE,
            image_size=32,
            native_size=16,
            neighbour_frames=1,
        )


def test_load_pretrained_rejects_a_newer_format_with_a_clear_message(tmp_path: Path):
    """A bundle newer than this library is refused before pydantic, with a message to upgrade."""
    from deepcontrail.segmentation.pretrained import load_pretrained, save_pretrained

    save_pretrained(_model(), _config(), tmp_path)
    cfg = tmp_path / "config.json"
    data = json.loads(cfg.read_text())
    data["format_version"] = 3
    cfg.write_text(json.dumps(data))

    with pytest.raises(ValueError, match="newer"):
        load_pretrained(tmp_path)


def test_load_pretrained_still_reads_an_old_format_1_bundle_with_temporal_fields(tmp_path: Path):
    """A format-1 file that carries the temporal fields (an early MTG bundle) still loads."""
    from deepcontrail.segmentation.models import ModelConfig, build_model
    from deepcontrail.segmentation.pretrained import (
        BUNDLE_FORMAT_VERSION,
        PretrainedConfig,
        load_pretrained,
        save_pretrained,
    )

    model_cfg = ModelConfig(
        architecture="Unet",
        encoder_name="resnet18",
        encoder_weights=None,
        in_channels=9,
        temporal_fusion="features",
    )
    config = PretrainedConfig(
        format_version=BUNDLE_FORMAT_VERSION,  # build a valid bundle, then downgrade its label
        model=model_cfg,
        false_color=RECIPE,
        image_size=32,
        native_size=16,
        neighbour_frames=1,
    )
    save_pretrained(build_model(model_cfg), config, tmp_path)
    cfg = tmp_path / "config.json"
    data = json.loads(cfg.read_text())
    data["format_version"] = 1  # as the old export wrote: format 1 with the temporal fields
    cfg.write_text(json.dumps(data))

    loaded = load_pretrained(tmp_path)

    assert loaded.config.format_version == 1, "the declared version is read unchanged"
    assert loaded.config.neighbour_frames == 1
    assert loaded.config.model.temporal_fusion == "features"
