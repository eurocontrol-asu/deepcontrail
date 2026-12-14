"""The temporal/track-memory model keeps no flow state between calls (re-entrant).

A forward pass must not store the previous frame's flow on the module: two passes sharing one
model (an inference server) would otherwise read each other's flow, and the tensor would block
``torch.compile`` / ONNX export and outlive the call. ``forward_with_flow`` returns it instead.
"""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch.nn as nn


def _resnet18_encoder() -> nn.Module:
    """Build a random-initialised 3-channel resnet18 encoder (eval mode) for the fusion wrapper."""
    from deepcontrail.segmentation.models import ModelConfig, build_model

    return copy.deepcopy(
        build_model(ModelConfig(encoder_name="resnet18", encoder_weights=None))
    ).encoder.eval()


def _correlation_wrapper() -> nn.Module:
    """Build a 3-frame correlation-alignment temporal fusion wrapper over a resnet18 encoder."""
    from deepcontrail.segmentation.models.temporal import TemporalFusionEncoder

    return TemporalFusionEncoder(_resnet18_encoder(), frames=3, alignment="correlation").eval()


def test_temporal_fusion_keeps_no_state_between_calls(full_precision_matmul):
    """No ``flow_prev`` (or any changed tensor attribute) is left on the module after a forward."""
    import torch

    wrapper = _correlation_wrapper()
    before = dict(vars(wrapper))
    x = torch.rand(2, 9, 32, 32, generator=torch.Generator().manual_seed(0))

    with torch.no_grad():
        wrapper(x)

    after = dict(vars(wrapper))
    assert "flow_prev" not in after, "the flow must not be stored on the module"
    assert set(before) == set(after), "a forward pass must add no new attributes"
    for key in before:
        old, new = before[key], after[key]
        if torch.is_tensor(old):
            assert torch.equal(old, new), f"the forward pass must not change {key!r}"


def test_forward_with_flow_returns_the_features_of_forward(full_precision_matmul):
    """``forward_with_flow`` returns the same feature maps as ``forward``, plus a (B, 2, h, w) flow."""
    import torch

    wrapper = _correlation_wrapper()
    x = torch.rand(2, 9, 32, 32, generator=torch.Generator().manual_seed(0))

    with torch.no_grad():
        features, flow = wrapper.forward_with_flow(x)
        via_forward = wrapper(x)

    assert len(features) == len(via_forward), "one map per encoder scale, as forward returns"
    for fused_scale, plain_scale in zip(features, via_forward, strict=True):
        torch.testing.assert_close(fused_scale, plain_scale)
    # 32 px input, correlation estimated at the 1/8 scale -> 4 x 4; x then y displacement.
    assert flow.shape == (2, 2, 4, 4), "the flow is (B, 2, h, w) at the 1/8 scale"


def test_forward_with_flow_returns_no_flow_without_correlation():
    """A plain (no-alignment) fusion still returns its features, with a ``None`` flow."""
    import torch

    from deepcontrail.segmentation.models.temporal import TemporalFusionEncoder

    wrapper = TemporalFusionEncoder(_resnet18_encoder(), frames=3, alignment="none").eval()
    x = torch.rand(1, 9, 32, 32, generator=torch.Generator().manual_seed(0))

    with torch.no_grad():
        _, flow = wrapper.forward_with_flow(x)

    assert flow is None, "no alignment means no flow to follow"


def test_memory_follows_flow_interleaved_calls_equal_sequential_calls(full_precision_matmul):
    """Two forward passes sharing one model give the same result whatever order they run in.

    A batch-2 input A and a batch-1 input B with different contents: A then B, or B then A, give
    the same A and the same B exactly. A call for A must not depend on a previous call for B — the
    flow of one must never reach the other (the old ``flow_prev`` attribute could).
    """
    import torch
    import torch.nn as nn

    from deepcontrail.segmentation.models import ModelConfig, build_model

    common = {
        "architecture": "Unet",
        "encoder_name": "resnet18",
        "encoder_weights": None,
        "in_channels": 9,  # 3 stacked frames
        "temporal_fusion": "features",
        "temporal_alignment": "correlation",
        "track_memory": True,
        "memory_follows_flow": True,
    }
    torch.manual_seed(0)
    model = build_model(ModelConfig(**common)).eval()
    with (
        torch.no_grad()
    ):  # a trained memory projection, so the memory (and its flow) actually matter
        for inject in model.encoder.inject:
            if isinstance(inject, nn.Sequential):
                inject[-1].weight.fill_(0.05)

    generator = torch.Generator().manual_seed(1)
    image_a = torch.rand(2, 9, 32, 32, generator=generator)
    memory_a = torch.rand(2, 1, 32, 32, generator=generator)
    image_b = torch.rand(1, 9, 32, 32, generator=generator)
    memory_b = torch.rand(1, 1, 32, 32, generator=generator)
    x_a = torch.cat([image_a, memory_a], dim=1)
    x_b = torch.cat([image_b, memory_b], dim=1)

    with torch.no_grad():
        a_first = (model(x_a).clone(), model(x_b).clone())
        b_first = (model(x_b).clone(), model(x_a).clone())
        # The old bug, planted by hand: a stale batch-1 flow left on the fusion encoder by a
        # previous B (that is where ``flow_prev`` used to live). A must ignore it entirely.
        model.encoder.encoder.flow_prev = memory_b.new_zeros(1, 2, 4, 4)  # type: ignore[attr-defined]
        a_after_stale = model(x_a).clone()

    torch.testing.assert_close(a_first[0], b_first[1], rtol=0, atol=0, msg="A is order-independent")
    torch.testing.assert_close(a_first[1], b_first[0], rtol=0, atol=0, msg="B is order-independent")
    torch.testing.assert_close(
        a_first[0],
        a_after_stale,
        rtol=0,
        atol=0,
        msg=("A must not read a flow left over from a previous call (the old flow_prev attribute)"),
    )


def test_memory_follows_flow_matches_the_previous_behaviour(full_precision_matmul):
    """The refactored path equals the old one: features + the flow, warp the memory, inject it."""
    import torch
    import torch.nn.functional as F

    from deepcontrail.segmentation.models import ModelConfig, build_model
    from deepcontrail.segmentation.models.temporal import warp_features

    common = {
        "architecture": "Unet",
        "encoder_name": "resnet18",
        "encoder_weights": None,
        "in_channels": 9,
        "temporal_fusion": "features",
        "temporal_alignment": "correlation",
        "track_memory": True,
        "memory_follows_flow": True,
    }
    torch.manual_seed(0)
    model = build_model(ModelConfig(**common)).eval()
    with torch.no_grad():
        for inject in model.encoder.inject:
            if isinstance(inject, torch.nn.Sequential):
                inject[-1].weight.fill_(0.05)

    generator = torch.Generator().manual_seed(2)
    image = torch.rand(1, 9, 32, 32, generator=generator)
    memory = torch.zeros(1, 1, 32, 32)
    memory[..., 4:8, 4:8] = 1.0
    x = torch.cat([image, memory], dim=1)

    with torch.no_grad():
        # Compare at the track-memory wrapper (which returns one map per scale), not the full model.
        got = model.encoder(x)
        fusion = model.encoder.encoder  # the TemporalFusionEncoder
        features, flow = fusion.forward_with_flow(image)
        moved = warp_features(memory, flow.to(memory.dtype))  # the memory, moved by the flow
        expected = [features[0]]
        for feature, projection in zip(features[1:], model.encoder.inject, strict=True):
            if feature.shape[1] == 0:
                expected.append(feature)
                continue
            size = feature.shape[-2:]
            pooled = torch.cat(
                [F.adaptive_avg_pool2d(moved, size), F.adaptive_max_pool2d(moved, size)], dim=1
            )
            expected.append(feature + projection(pooled.to(feature.dtype)))

    for actual, hand_made in zip(got, expected, strict=True):
        torch.testing.assert_close(
            actual,
            hand_made,
            rtol=0,
            atol=0,
            msg=("the memory follows the flow exactly as before the refactor"),
        )
