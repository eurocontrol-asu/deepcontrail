"""Alignment by local correlation (attention over a window, soft-argmax displacement)."""

from __future__ import annotations

import pytest
import torch


def test_correlation_align_follows_a_known_shift_from_initialisation():
    from deepcontrail.segmentation.models.temporal import CorrelationAlign

    torch.manual_seed(0)
    corr = CorrelationAlign(16).eval()
    centre = torch.randn(1, 16, 16, 16, generator=torch.Generator().manual_seed(2))
    neighbour = torch.roll(
        centre, shifts=(-1, 2), dims=(2, 3)
    )  # centre(y, x) = neighbour(y - 1, x + 2)

    with torch.no_grad():
        flow = corr(centre, neighbour)

    interior = flow[0, :, 5:11, 5:11]
    assert abs(float(interior[0].median()) - 2.0) < 0.1, (
        "x displacement +2 cells, with no gate to open"
    )
    assert abs(float(interior[1].median()) + 1.0) < 0.1, (
        "y displacement -1 cell, with no gate to open"
    )


def test_build_model_correlation_alignment_starts_as_the_unaligned_model():
    from deepcontrail.segmentation.models import ModelConfig, build_model

    common = {"architecture": "Unet", "encoder_name": "resnet18", "encoder_weights": None}
    common |= {"in_channels": 9, "temporal_fusion": "features", "track_memory": True}
    torch.manual_seed(0)
    plain = build_model(ModelConfig(**common)).eval()
    torch.manual_seed(0)
    aligned = build_model(ModelConfig(**common, temporal_alignment="correlation")).eval()
    x = torch.rand(1, 10, 32, 32, generator=torch.Generator().manual_seed(3))

    with torch.no_grad():
        torch.testing.assert_close(
            aligned(x),
            plain(x),
            atol=1e-5,
            rtol=0,
            msg="the fusion's neighbour weights start at zero",
        )


def test_correlation_alignment_moves_the_neighbour_features_at_every_scale():
    from deepcontrail.segmentation.models.temporal import warp_features

    feature = torch.arange(16.0).expand(1, 2, 16, 16).clone()
    flow_eighth = torch.zeros(1, 2, 2, 2)
    flow_eighth[:, 0] = 0.25  # a quarter of a 1/8 cell = 2 cells at this 1/1 scale (16 / 2 = 8x)

    moved = warp_features(feature, flow_eighth)

    torch.testing.assert_close(moved[..., :14], feature[..., 2:], msg="moved by 2 cells along x")


def test_load_initial_weights_fills_the_correlation_layers(tmp_path):
    from deepcontrail.segmentation.models import ModelConfig, build_model
    from deepcontrail.segmentation.training.run import load_initial_weights

    common = {"architecture": "Unet", "encoder_name": "resnet18", "encoder_weights": None}
    common |= {"in_channels": 9, "temporal_fusion": "features", "track_memory": True}
    torch.manual_seed(1)
    source = build_model(ModelConfig(**common)).eval()
    path = tmp_path / "source.ckpt"
    torch.save({"state_dict": {f"model.{k}": v for k, v in source.state_dict().items()}}, path)
    target = build_model(ModelConfig(**common, temporal_alignment="correlation"))

    load_initial_weights(target, str(path))

    x = torch.rand(1, 10, 32, 32, generator=torch.Generator().manual_seed(4))
    with torch.no_grad():
        torch.testing.assert_close(target.eval()(x), source(x), atol=1e-5, rtol=0)


def test_correlation_alignment_needs_feature_fusion():
    from deepcontrail.segmentation.models import ModelConfig

    with pytest.raises(ValueError, match="temporal_alignment"):
        ModelConfig(in_channels=9, temporal_alignment="correlation")
