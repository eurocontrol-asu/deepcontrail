"""Tests for ``predict_sequence`` — one call over a time-ordered sequence of frames."""

from __future__ import annotations

import numpy as np
import pytest
import torch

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


def _pretrained(seed: int = 0, **overrides: object):  # noqa: ANN202
    from deepcontrail.segmentation.models import build_model
    from deepcontrail.segmentation.pretrained import Pretrained

    torch.manual_seed(seed)
    config = _config(**overrides)
    return Pretrained(build_model(config.model), config)


def _frames(n: int, seed: int = 0) -> list[np.ndarray]:
    return [
        np.random.RandomState(seed + i).uniform(0, 1, (16, 16, 3)).astype(np.float32)
        for i in range(n)
    ]


def _memory_model() -> dict:
    return {
        "architecture": "Unet",
        "encoder_name": "resnet18",
        "encoder_weights": None,
        "in_channels": 3,
        "classes": 1,
        "track_memory": True,
    }


# --- a plain (GOES) bundle: no context, no memory ----------------------------------------


def test_predict_sequence_without_context_or_memory_equals_predict(full_precision_matmul):
    """A k=0, no-memory bundle: each yielded map is ``predict(frame)`` exactly."""
    from deepcontrail.segmentation.pretrained import predict, predict_sequence

    pretrained = _pretrained()  # neighbour_frames=0, no track memory
    frames = _frames(3)

    maps = list(predict_sequence(pretrained, frames))

    assert [map_.shape for map_ in maps] == [(16, 16)] * 3
    assert [map_.dtype for map_ in maps] == [np.float32] * 3
    for frame, prob in zip(frames, maps, strict=True):
        np.testing.assert_array_equal(predict(pretrained, frame), prob)


def test_predict_sequence_accepts_a_four_dimensional_array(full_precision_matmul):
    """A ``(T, H, W, 3)`` array is treated as T frames, like a list of the same frames."""
    from deepcontrail.segmentation.pretrained import predict_sequence

    pretrained = _pretrained()
    frames = _frames(3)

    from_list = list(predict_sequence(pretrained, frames))
    from_array = list(predict_sequence(pretrained, np.stack(frames)))

    assert len(from_array) == 3
    for list_map, array_map in zip(from_list, from_array, strict=True):
        np.testing.assert_array_equal(list_map, array_map)


# --- neighbour stacking -----------------------------------------------------------------


def test_predict_sequence_stacks_neighbours_in_time_order_with_edge_repetition(
    monkeypatch, full_precision_matmul
):
    """k=1: frame t stacks [t-1, t, t+1], the nearest frame repeated at a sequence end."""
    from deepcontrail.segmentation import pretrained as pretrained_module
    from deepcontrail.segmentation.pretrained import predict_sequence

    pretrained = _pretrained(neighbour_frames=1)
    frames = _frames(3)
    received: list[np.ndarray] = []

    def recorder(_pretrained: object, composite: np.ndarray, **kwargs: object) -> np.ndarray:
        received.append(composite)
        return np.zeros((16, 16), np.float32)

    monkeypatch.setattr(pretrained_module, "predict", recorder)

    list(predict_sequence(pretrained, frames))
    expected = [
        np.concatenate([frames[0], frames[0], frames[1]], axis=-1),
        np.concatenate([frames[0], frames[1], frames[2]], axis=-1),
        np.concatenate([frames[1], frames[2], frames[2]], axis=-1),
    ]
    assert len(received) == 3
    for got, want in zip(received, expected, strict=True):
        np.testing.assert_array_equal(got, want)
    assert all(got.shape == (16, 16, 9) for got in received), "k=1 stacks 3 x 3 channels"

    received.clear()
    list(predict_sequence(pretrained, [frames[0]]))
    np.testing.assert_array_equal(
        received[0], np.concatenate([frames[0], frames[0], frames[0]], axis=-1)
    )
    assert received[0].shape == (16, 16, 9), "a single frame repeats itself on both sides"


# --- track memory -----------------------------------------------------------------------


def test_predict_sequence_feeds_each_map_as_the_next_frames_memory(
    monkeypatch, full_precision_matmul
):
    """A track-memory bundle: frame 0 gets an empty memory, then each frame the previous map."""
    from deepcontrail.segmentation import pretrained as pretrained_module
    from deepcontrail.segmentation.pretrained import predict_sequence

    pretrained = _pretrained(model=_memory_model())
    frames = _frames(3)
    memories: list[np.ndarray | None] = []

    def recorder(
        _pretrained: object, composite: np.ndarray, *, memory=None, **kwargs: object
    ) -> np.ndarray:
        memories.append(memory)
        return np.full((16, 16), float(1 + len(memories)), np.float32)

    monkeypatch.setattr(pretrained_module, "predict", recorder)
    maps = list(predict_sequence(pretrained, frames))

    assert memories[0] is None, "the first frame starts with an empty memory"
    for index in range(1, len(frames)):
        np.testing.assert_array_equal(memories[index], maps[index - 1])
    assert not all(memory is None for memory in memories), "memory is fed after the first frame"


def test_predict_sequence_memory_ignores_in_place_edits_of_a_yielded_map(monkeypatch):
    """The next frame's memory is the model's own map, even if the caller edits the yielded one."""
    from deepcontrail.segmentation import pretrained as pretrained_module
    from deepcontrail.segmentation.pretrained import predict_sequence

    pretrained = _pretrained(model=_memory_model())
    memories: list[np.ndarray | None] = []

    def recorder(
        _pretrained: object, composite: np.ndarray, *, memory=None, **kwargs: object
    ) -> np.ndarray:
        memories.append(None if memory is None else memory.copy())
        return np.full((16, 16), 0.75, np.float32)

    monkeypatch.setattr(pretrained_module, "predict", recorder)

    for probability in predict_sequence(pretrained, _frames(2)):
        probability[...] = 0.0  # a caller thresholding or clearing the map in place

    np.testing.assert_array_equal(
        memories[1],
        np.full((16, 16), 0.75, np.float32),
        err_msg="the memory must be the model's prediction, not the caller's edited copy",
    )


def test_predict_sequence_feed_memory_false_gives_every_frame_an_empty_memory(monkeypatch):
    """feed_memory=False: a track-memory bundle gets an empty memory at every frame."""
    from deepcontrail.segmentation import pretrained as pretrained_module
    from deepcontrail.segmentation.pretrained import predict_sequence

    pretrained = _pretrained(model=_memory_model())
    frames = _frames(3)
    memories: list[np.ndarray | None] = []

    def recorder(
        _pretrained: object, composite: np.ndarray, *, memory=None, **kwargs: object
    ) -> np.ndarray:
        memories.append(memory)
        return np.zeros((16, 16), np.float32)

    monkeypatch.setattr(pretrained_module, "predict", recorder)

    list(predict_sequence(pretrained, frames, feed_memory=False))

    assert memories == [None, None, None], "no memory is fed when feed_memory is False"


def test_predict_sequence_does_not_carry_memory_between_calls(monkeypatch):
    """A second call starts empty: no memory leaks from the previous call's last frame."""
    from deepcontrail.segmentation import pretrained as pretrained_module
    from deepcontrail.segmentation.pretrained import predict_sequence

    pretrained = _pretrained(model=_memory_model())
    frames = _frames(3)
    memories: list[np.ndarray | None] = []

    def recorder(
        _pretrained: object, composite: np.ndarray, *, memory=None, **kwargs: object
    ) -> np.ndarray:
        memories.append(memory)
        return np.full((16, 16), float(1 + len(memories)), np.float32)

    monkeypatch.setattr(pretrained_module, "predict", recorder)

    list(predict_sequence(pretrained, frames))
    assert memories[0] is None
    assert memories[2] is not None
    memories.clear()
    list(predict_sequence(pretrained, frames))
    assert memories[0] is None, "the first frame of a new call starts with an empty memory"


# --- validation -------------------------------------------------------------------------


def test_predict_sequence_rejects_an_empty_sequence():
    from deepcontrail.segmentation.pretrained import predict_sequence

    with pytest.raises(ValueError, match="empty sequence"):
        predict_sequence(_pretrained(), [])  # raises at the call, before any iteration


def test_predict_sequence_rejects_a_frame_of_another_shape():
    from deepcontrail.segmentation.pretrained import predict_sequence

    frames = [*_frames(1), np.zeros((32, 16, 3), np.float32)]
    with pytest.raises(ValueError, match="share a shape"):
        predict_sequence(_pretrained(), frames)  # raises at the call, before any iteration


def test_predict_sequence_rejects_a_frame_without_three_channels():
    from deepcontrail.segmentation.pretrained import predict_sequence

    with pytest.raises(ValueError, match=r"\(H, W, 3\) composite"):
        predict_sequence(
            _pretrained(), [np.zeros((16, 16, 10), np.float32)]
        )  # raises at the call, before any iteration
