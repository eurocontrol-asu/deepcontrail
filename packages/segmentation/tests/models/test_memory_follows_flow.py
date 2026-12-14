"""The memory (a map of the previous frame) is moved by the motion learned for that frame."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from deepcontrail.segmentation.models.temporal import TemporalFusionEncoder


class _FixedEncoder(TemporalFusionEncoder):
    """Fixed features plus a fixed previous-frame flow, as a correlation fusion leaves them."""

    out_channels = (3, 4, 4)
    output_stride = 4

    def __init__(self) -> None:
        nn.Module.__init__(self)  # the module machinery, without the fusion layers
        g = torch.Generator().manual_seed(0)
        self.f1, self.f2 = (
            torch.randn(1, 4, 8, 8, generator=g),
            torch.randn(1, 4, 4, 4, generator=g),
        )
        flow = torch.zeros(1, 2, 2, 2)
        flow[:, 0] = 0.25  # 2 px at 16 px input
        self.flow = flow

    def forward_with_flow(self, x: torch.Tensor) -> tuple[list[torch.Tensor], torch.Tensor]:
        return [x, self.f1, self.f2], self.flow

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        return self.forward_with_flow(x)[0]


def _lit(encoder: nn.Module) -> nn.Module:
    with torch.no_grad():
        for seq in encoder.inject:  # type: ignore[union-attr]
            seq[-1].weight.fill_(0.05)
    return encoder


def test_memory_follows_the_learned_flow_of_the_previous_frame():
    from deepcontrail.segmentation.models.memory import TrackMemoryEncoder
    from deepcontrail.segmentation.models.temporal import warp_features

    inner = _FixedEncoder()
    torch.manual_seed(1)
    aligned = _lit(TrackMemoryEncoder(inner, image_channels=3, memory_follows_flow=True))
    torch.manual_seed(1)
    plain = _lit(TrackMemoryEncoder(inner, image_channels=3))
    image = torch.rand(1, 3, 16, 16, generator=torch.Generator().manual_seed(2))
    memory = torch.zeros(1, 1, 16, 16)
    memory[..., 4:8, 4:8] = 1.0

    with torch.no_grad():
        out = aligned(torch.cat([image, memory], dim=1))
        _, flow = inner.forward_with_flow(image)
        expected = plain(torch.cat([image, warp_features(memory, flow)], dim=1))

    for a, b in zip(out, expected, strict=True):
        torch.testing.assert_close(a, b, msg="the memory moved as the t-10 frame's features")


def test_memory_follows_flow_needs_correlation_alignment_and_memory():
    from deepcontrail.segmentation.models import ModelConfig

    temporal = {"in_channels": 9, "temporal_fusion": "features", "track_memory": True}
    with pytest.raises(ValueError, match="memory_follows_flow"):
        ModelConfig(**temporal, memory_follows_flow=True)


def test_build_model_memory_follows_flow_starts_as_the_correlation_model(full_precision_matmul):
    from deepcontrail.segmentation.models import ModelConfig, build_model

    common = {"architecture": "Unet", "encoder_name": "resnet18", "encoder_weights": None}
    common |= {"in_channels": 9, "temporal_fusion": "features", "track_memory": True}
    common |= {"temporal_alignment": "correlation"}
    torch.manual_seed(0)
    fixed_memory = build_model(ModelConfig(**common)).eval()
    torch.manual_seed(0)
    memory_follows = build_model(ModelConfig(**common, memory_follows_flow=True)).eval()
    x = torch.rand(1, 10, 32, 32, generator=torch.Generator().manual_seed(3))

    with torch.no_grad():
        torch.testing.assert_close(
            memory_follows(x), fixed_memory(x), atol=1e-5, rtol=0, msg="memory injection at zero"
        )
