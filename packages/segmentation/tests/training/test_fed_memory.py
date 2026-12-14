"""Fed validation memory (training/fed_memory.py): previous-frame maps by item index."""

from __future__ import annotations


def _images(n: int = 2) -> object:
    """Build a batch of ``n`` items: 3 image channels and one empty memory channel, 4x4."""
    import torch

    return torch.zeros(n, 4, 4, 4)


def test_fed_memory_feed_replaces_the_last_channel_with_the_previous_frames_map():
    """The last channel becomes the stored previous-frame map; the image channels stay put."""
    import torch

    from deepcontrail.segmentation.training.fed_memory import FedMemory

    memory = FedMemory()
    previous = torch.full((1, 4, 4), 0.5)  # the map predicted for item 7
    memory.store(torch.tensor([7]), previous)

    out = memory.feed(_images(), torch.tensor([6, 7]))

    assert torch.equal(out[:, :3], _images()[:, :3]), "the three image channels are untouched"
    assert torch.equal(out[0, -1], torch.zeros(4, 4)), "no previous frame (index 6 absent): zeros"
    assert torch.equal(out[1, -1], previous[0]), "item 1 (index 7) gets the stored previous map"


def test_fed_memory_feed_without_a_previous_frame_gives_zeros():
    """A sequence start (prev -1) gets an empty memory, never a stray or reused map."""
    import torch

    from deepcontrail.segmentation.training.fed_memory import FedMemory

    memory = FedMemory()

    out = memory.feed(_images(), torch.tensor([-1, -1]))

    assert torch.equal(out[:, -1:], torch.zeros(2, 1, 4, 4)), "a sequence start gets zeros"
    assert torch.equal(out[:, :3], torch.zeros(2, 3, 4, 4)), "the image channels are untouched"


def test_fed_memory_feed_resizes_a_map_of_another_size():
    """A previous-frame map at another resolution is bilinearly resized to the current frame."""
    import torch

    from deepcontrail.segmentation.training.fed_memory import FedMemory

    memory = FedMemory()
    memory.store(torch.tensor([0]), torch.full((1, 8, 8), 0.25))  # an 8x8 map, item 0

    out = memory.feed(_images(1), torch.tensor([0]))  # the current frame is 4x4

    assert out.shape == (1, 4, 4, 4)
    assert torch.allclose(out[0, -1], torch.full((4, 4), 0.25), atol=1e-6), "resized, value kept"
    assert memory._maps == {}, "the map is popped: a frame's map feeds only its own next frame"


def test_fed_memory_store_keeps_a_detached_map_and_reset_clears_it():
    """Store keeps each item's map without a graph; reset drops every stored map."""
    import torch

    from deepcontrail.segmentation.training.fed_memory import FedMemory

    memory = FedMemory()
    probs = torch.sigmoid(torch.rand(2, 4, 4))  # a map per item

    memory.store(torch.tensor([3, 5]), probs)
    stored = dict(memory._maps)

    assert set(stored) == {3, 5}
    assert all(not t.requires_grad for t in stored.values()), "the stored maps are detached"
    assert torch.equal(stored[3], probs[0])
    assert torch.equal(stored[5], probs[1])

    memory.reset()
    assert memory._maps == {}, "reset clears the memory for the next sequence"
