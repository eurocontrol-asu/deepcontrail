"""Fed validation memory: the model's own previous-frame predictions, by item index.

A track-memory model takes the contrail probability map of the previous frame as its last input
channel; at inference that map is the model's own prediction for that frame. During training the
data carries an empty memory (``memory_prior: feed``), and the validation loop instead feeds each
item the map the model predicted for its previous frame, items in time order, so the checkpoint is
chosen the way the model is used. This helper holds the maps predicted so far, keyed by item index,
and hands each item the map of its previous frame (popping it, so a frame's map feeds only its own
next frame).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


class FedMemory:
    """The fed validation memory: previous-frame probability maps, by item index.

    ``feed`` returns the images with their last channel replaced by each item's previous frame's
    stored map (bilinear-resized when the size differs, zeros where there is none), popping those
    maps so each is used once. ``store`` keeps a batch's probabilities under each item's index, for
    its next frame to feed. ``reset`` starts a fresh memory, as at the start of every validation.
    """

    def __init__(self) -> None:
        # Item index -> the probability map predicted for that item's frame (detached, in [0, 1]).
        self._maps: dict[int, torch.Tensor] = {}

    def reset(self) -> None:
        """Drop every stored map (a new validation, or a new sequence start)."""
        self._maps = {}

    def feed(self, images: torch.Tensor, prev: torch.Tensor) -> torch.Tensor:
        """Return ``images`` with the last channel set to each item's previous frame's map.

        Parameters
        ----------
        images
            A batch ``(B, C, H, W)`` whose last channel is the (empty) memory slot.
        prev
            Each item's previous-frame index ``(B,)`` (``-1`` at a sequence start).

        Returns
        -------
        torch.Tensor
            The images with the last channel replaced by the stored previous-frame map, the three
            image channels unchanged.
        """
        memory = torch.zeros_like(images[:, -1:])
        for i, p in enumerate(prev.tolist()):
            fed = self._maps.pop(int(p), None) if p >= 0 else None
            if fed is None:
                continue
            fed = fed.to(images.dtype)[None, None]
            if fed.shape[-2:] != images.shape[-2:]:
                fed = F.interpolate(
                    fed, size=images.shape[-2:], mode="bilinear", align_corners=False
                )
            memory[i] = fed[0]
        return torch.cat([images[:, :-1], memory], dim=1)

    def store(self, index: torch.Tensor, probs: torch.Tensor) -> None:
        """Keep each item's probability map under its index, for its next frame to feed.

        Parameters
        ----------
        index
            Each item's index ``(B,)``.
        probs
            The batch's sigmoid probabilities ``(B, H, W)``, one map per item.
        """
        for i, k in enumerate(index.tolist()):
            self._maps[int(k)] = probs[i].detach()
