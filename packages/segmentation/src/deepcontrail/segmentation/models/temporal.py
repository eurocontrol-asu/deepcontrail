"""Late temporal fusion: the same encoder on every frame, the frames' features merged per scale.

A temporal input stacks ``F = 2k+1`` three-channel frames, the centre frame in the middle (the data
option ``neighbour_frames``). As the channels of one image, the frames are mixed by the first
convolution, before any feature exists. Here every frame goes through the same encoder instead, and
the frames' features are merged at every scale, where a contrail that moved a few pixels between
two frames is still the same feature.
"""

from __future__ import annotations

import torch
import torch.nn as nn

FRAME_CHANNELS = 3
CORRELATION_RADIUS = 4  # cells of the 1/8 scale compared each way: +/-32 px at the input
CORRELATION_DIM = 64
# Cosine similarity x 20: a match better by 0.25 than the rest of the window weighs e^5 ~ 150x more.
CORRELATION_TEMPERATURE = 20.0


class TemporalFusionEncoder(nn.Module):
    """Run one encoder on each of ``frames`` stacked frames and merge their features per scale.

    The input is ``(B, 3*F, H, W)``: ``F`` three-channel frames, frame-major, the centre frame in
    the middle. Every frame goes through ``encoder`` (shared weights); at every scale the ``F``
    feature maps are concatenated and a 3x3 convolution maps them back to the encoder's channels.
    Each convolution starts as the identity on the centre frame (every other weight and the bias
    zero), so before training the network gives exactly the single-frame model's output on the
    centre frame; the neighbour weights then learn from zero. Scale 0 (the input itself, which the
    decoders do not use) is the centre frame.

    Parameters
    ----------
    encoder
        A single-frame smp encoder (3 input channels).
    frames
        Number of stacked frames ``F``: odd and at least 3.
    alignment
        ``"none"`` (default): the frames' features are merged where they are. ``"correlation"``:
        at the 1/8 scale each centre-frame position compares itself with a window of each
        neighbour (``CorrelationAlign``); the attention-weighted displacement, scaled to every
        level, moves the neighbour's features before merging. Contrails drift with the wind (often
        10-30 px per 10 min at 1 km), so at the fine scales a neighbour's contrail lies several
        cells away from the centre frame's. The alignment leaves the starting model unchanged, as
        the merge's neighbour weights start at zero. ``forward_with_flow`` also returns the flow
        found for the previous frame (for a track memory to follow, ``TrackMemoryEncoder``) instead
        of keeping it on the module, so two calls sharing one model never read each other's flow.

    Raises
    ------
    ValueError
        If ``frames`` is even or smaller than 3.
    """

    def __init__(self, encoder: nn.Module, frames: int, alignment: str = "none") -> None:
        super().__init__()
        if frames < 3 or frames % 2 == 0:
            raise ValueError(f"frames must be odd and at least 3, got {frames}")
        if alignment not in ("none", "correlation"):
            msg = f"alignment must be 'none' or 'correlation', got {alignment!r}"
            raise ValueError(msg)
        self.alignment = alignment
        self.encoder = encoder
        self.frames = frames
        self.out_channels = list(encoder.out_channels)  # type: ignore[arg-type]
        self.output_stride = encoder.output_stride
        # Merge input: the frames' features in time order.
        self.fuse = nn.ModuleList(
            [
                _centre_identity_conv(channels, frames, frames // 2)
                if channels > 0
                else nn.Identity()
                for channels in self.out_channels[1:]
            ]
        )
        if alignment == "correlation":
            if len(self.out_channels) < 4 or self.out_channels[3] == 0:
                raise ValueError("correlation alignment needs an encoder feature at 1/8 scale")
            self.correlate = CorrelationAlign(self.out_channels[3])

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Return one fused feature map per scale, shaped as the encoder's for a single frame."""
        return self.forward_with_flow(x)[0]

    def forward_with_flow(self, x: torch.Tensor) -> tuple[list[torch.Tensor], torch.Tensor | None]:
        """Return the fused feature maps and the previous frame's flow, or ``None``.

        Same computation as :meth:`forward`, which returns the first element, but also hands back
        the displacement field the correlation alignment found for the frame just before the
        centre (``flows[centre - 1]``), for a track memory to follow. It is returned rather than
        stored on the module, so two forward passes sharing one model (an inference server, or a
        ``torch.compile`` / ONNX trace) never read each other's flow, and no flow tensor outlives
        the call. Without correlation alignment the second element is ``None``.
        """
        batch, channels, height, width = x.shape
        image_channels = self.frames * FRAME_CHANNELS
        if channels != image_channels:
            msg = (
                f"expected {self.frames} stacked frames ({image_channels} channels), "
                f"got {channels} channels"
            )
            raise ValueError(msg)
        centre = self.frames // 2
        features = self.encoder(x.reshape(batch * self.frames, FRAME_CHANNELS, height, width))
        fused = [x[:, centre * FRAME_CHANNELS : (centre + 1) * FRAME_CHANNELS]]
        flows: dict[int, torch.Tensor] = {}
        flow_prev: torch.Tensor | None = None
        if self.alignment == "correlation":
            # One displacement field per neighbour, estimated at 1/8 scale, used at every scale.
            ref = features[3]
            per_frame = ref.reshape(batch, self.frames, *ref.shape[1:])
            for j in range(self.frames):
                if j != centre:
                    flows[j] = self.correlate(per_frame[:, centre], per_frame[:, j])
            # The previous frame's flow, for a memory of that frame to follow.
            flow_prev = flows[centre - 1]
        for feature, fuse in zip(features[1:], self.fuse, strict=True):
            _, feature_channels, feature_height, feature_width = feature.shape
            if feature_channels == 0:
                # An empty scale (no feature at this resolution) stays empty.
                empty = feature.reshape(batch, self.frames, 0, feature_height, feature_width)
                fused.append(empty[:, centre])
                continue
            if self.alignment == "correlation":
                per_frame = feature.reshape(
                    batch, self.frames, feature_channels, feature_height, feature_width
                )
                stacked = torch.cat(
                    [
                        per_frame[:, j] if j == centre else warp_features(per_frame[:, j], flows[j])
                        for j in range(self.frames)
                    ],
                    dim=1,
                )
            else:
                stacked = feature.reshape(
                    batch, self.frames * feature_channels, feature_height, feature_width
                )
            fused.append(fuse(stacked))
        return fused, flow_prev


def warp_features(feature: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
    """Move ``(B, C, h, w)`` features by a displacement field given at a coarser scale.

    ``flow`` is ``(B, 2, H, W)`` (x then y) in cells of its own scale; it is resized to ``(h, w)``
    and scaled by ``h / H``, then ``out(y) = feature(y + flow(y))`` (bilinear, zeros outside).
    """
    import torch.nn.functional as F

    _, _, height, width = feature.shape
    scale = height / flow.shape[-2]
    flow = F.interpolate(flow, size=(height, width), mode="bilinear", align_corners=False) * scale
    rows, cols = torch.meshgrid(
        torch.arange(height, device=feature.device, dtype=flow.dtype),
        torch.arange(width, device=feature.device, dtype=flow.dtype),
        indexing="ij",
    )
    x = (cols + flow[:, 0]) * (2.0 / max(width - 1, 1)) - 1.0
    y = (rows + flow[:, 1]) * (2.0 / max(height - 1, 1)) - 1.0
    grid = torch.stack([x, y], dim=-1).to(feature.dtype)
    return F.grid_sample(feature, grid, mode="bilinear", padding_mode="zeros", align_corners=True)


class CorrelationAlign(nn.Module):
    """Estimate where each centre-frame position moved to in a neighbour frame (soft-argmax).

    Both frames' features are projected (1x1 convolution, shared by all neighbours) and
    normalised; each centre position is compared (cosine x ``CORRELATION_TEMPERATURE``) with a
    window of +/-``radius`` cells of the neighbour; a softmax over the window gives attention
    weights whose expected displacement is the flow. The flow has no gate starting at zero: one
    learned scalar moves about ``lr`` per Adam step, so it would barely open in a fine-tune of a
    thousand steps; the fusion's neighbour weights, which start at zero, keep the starting model
    unchanged instead.

    Parameters
    ----------
    channels
        Channels of the features compared (the 1/8 scale).
    radius
        Cells compared each way.
    dim
        Channels of the projection.
    """

    dx: torch.Tensor
    dy: torch.Tensor

    def __init__(
        self, channels: int, radius: int = CORRELATION_RADIUS, dim: int = CORRELATION_DIM
    ) -> None:
        super().__init__()
        self.radius = radius
        self.project = nn.Conv2d(channels, dim, kernel_size=1)
        steps = torch.arange(-radius, radius + 1, dtype=torch.float32)
        dy, dx = torch.meshgrid(steps, steps, indexing="ij")
        self.register_buffer("dx", dx.reshape(1, -1, 1, 1), persistent=False)
        self.register_buffer("dy", dy.reshape(1, -1, 1, 1), persistent=False)

    def forward(self, centre: torch.Tensor, neighbour: torch.Tensor) -> torch.Tensor:
        """Return the neighbour's flow ``(B, 2, H, W)`` from the centre: x then y, in cells."""
        import torch.nn.functional as F

        batch, _, height, width = centre.shape
        window = 2 * self.radius + 1
        query = F.normalize(self.project(centre), dim=1)
        key = F.normalize(self.project(neighbour), dim=1)
        unfolded = F.unfold(key, window, padding=self.radius).view(
            batch, -1, window * window, height, width
        )
        weights = ((query.unsqueeze(2) * unfolded).sum(1) * CORRELATION_TEMPERATURE).softmax(dim=1)
        return torch.cat(
            [(weights * self.dx).sum(1, keepdim=True), (weights * self.dy).sum(1, keepdim=True)],
            dim=1,
        )


def _centre_identity_conv(channels: int, groups: int, centre: int) -> nn.Conv2d:
    """Return a 3x3 conv ``groups*channels -> channels``: the identity on group ``centre``."""
    conv = nn.Conv2d(groups * channels, channels, kernel_size=3, padding=1)
    with torch.no_grad():
        conv.weight.zero_()
        bias = conv.bias
        if bias is not None:
            bias.zero_()
        index = torch.arange(channels)
        conv.weight[index, centre * channels + index, 1, 1] = 1.0
    return conv
