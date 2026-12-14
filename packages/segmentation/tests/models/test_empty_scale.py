"""The empty 1/2 encoder scale, kept empty by the temporal-fusion and track-memory wrappers.

``tu-convnext_atto`` (like the released ``tu-caformer_b36``) has no feature at 1/2 resolution, so
its ``out_channels`` has a 0 there. A plain ``Unet`` keeps that empty scale (only Unet++ adds a
half-scale stem), so it exercises the empty-scale branches of both wrappers.
"""

from __future__ import annotations

import copy


def _atto_encoder() -> object:
    """Return a single-frame Unet whose encoder has an empty 1/2 scale (a 0 in out_channels)."""
    import torch.nn as nn

    from deepcontrail.segmentation.models import ModelConfig, build_model

    encoder = build_model(
        ModelConfig(architecture="Unet", encoder_name="tu-convnext_atto", encoder_weights=None)
    ).encoder
    assert isinstance(encoder, nn.Module)
    assert 0 in encoder.out_channels, "this test needs an encoder with an empty scale (a 0 channel)"
    return encoder


def test_atto_encoder_has_an_empty_scale() -> None:
    assert 0 in _atto_encoder().out_channels


def test_temporal_fusion_keeps_the_empty_scale_empty_and_matches_the_encoder(
    full_precision_matmul,
) -> None:
    """Every scale's shape matches the encoder's, and at init the fusion is the centre frame's.

    The empty 1/2 scale stays a 0-channel map; every other scale equals the encoder's output on the
    centre frame within the same stack, so there is no batch-size rounding (a batch-of-one reference
    would differ by ~1e-6).
    """
    import torch

    from deepcontrail.segmentation.models.temporal import TemporalFusionEncoder

    torch.manual_seed(0)
    encoder = copy.deepcopy(_atto_encoder()).eval()
    wrapper = TemporalFusionEncoder(copy.deepcopy(encoder), frames=3).eval()

    frames = [
        torch.rand(1, 3, 32, 32, generator=torch.Generator().manual_seed(i)) for i in range(3)
    ]
    stacked = torch.cat(frames, dim=1)
    with torch.no_grad():
        fused = wrapper(stacked)
        # The single-frame encoder applied to the centre frame within the same stack: the wrapper's
        # fused features at init are exactly this (the merge is the identity on the centre frame).
        centre = encoder(stacked.reshape(3, 3, 32, 32))

    assert len(fused) == len(centre), "one fused map per encoder scale"
    for i, (f, scale) in enumerate(zip(fused, centre, strict=True)):
        centre_frame = scale[1:2]  # the centre frame, kept with its batch dim
        assert f.shape == centre_frame.shape, f"scale {i} shape must match ({f.shape})"
        if f.numel() == 0:
            assert centre_frame.numel() == 0, f"the empty scale (1/2) stays empty at scale {i}"
        else:
            torch.testing.assert_close(f, centre_frame, rtol=0, atol=1e-6)


def test_track_memory_keeps_the_empty_scale_empty_and_matches_the_encoder(
    full_precision_matmul,
) -> None:
    """Every scale's shape matches the encoder's, and at init the memory projection is zero.

    The empty 1/2 scale stays a 0-channel map; every other scale equals the encoder's output, so
    the wrapper equals the encoder whatever the memory map.
    """
    import torch

    from deepcontrail.segmentation.models.memory import TrackMemoryEncoder

    torch.manual_seed(0)
    encoder = copy.deepcopy(_atto_encoder()).eval()
    wrapper = TrackMemoryEncoder(copy.deepcopy(encoder), image_channels=3).eval()

    generator = torch.Generator().manual_seed(0)
    image = torch.rand(1, 3, 32, 32, generator=generator)
    memory = torch.rand(1, 1, 32, 32, generator=generator)
    with torch.no_grad():
        injected = wrapper(torch.cat([image, memory], dim=1))
        single = encoder(image)

    assert len(injected) == len(single), "one injected map per encoder scale"
    for i, (map_, scale) in enumerate(zip(injected, single, strict=True)):
        assert map_.shape == scale.shape, f"scale {i} shape must match ({map_.shape})"
        if map_.numel() == 0:
            assert scale.numel() == 0, f"the empty scale (1/2) stays empty at scale {i}"
        else:
            torch.testing.assert_close(map_, scale, rtol=0, atol=1e-6)


def test_track_memory_empty_scale_channel_changes_nothing_at_init(full_precision_matmul) -> None:
    """A random memory changes nothing at init, including across the empty scale."""
    import torch

    from deepcontrail.segmentation.models.memory import TrackMemoryEncoder

    torch.manual_seed(0)
    wrapper = TrackMemoryEncoder(copy.deepcopy(_atto_encoder()), image_channels=3).eval()

    generator = torch.Generator().manual_seed(0)
    image = torch.rand(1, 3, 32, 32, generator=generator)
    with torch.no_grad():
        with_memory = wrapper(
            torch.cat([image, torch.rand(1, 1, 32, 32, generator=generator)], dim=1)
        )
        without_memory = wrapper(torch.cat([image, torch.zeros(1, 1, 32, 32)], dim=1))

    for map_, empty in zip(with_memory, without_memory, strict=True):
        torch.testing.assert_close(map_, empty, rtol=0, atol=1e-6)
