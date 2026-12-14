"""Tests for evaluation utilities (threshold search + global evaluation)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from deepcontrail.core.metrics import dice_coefficient
from deepcontrail.segmentation.training import (
    evaluate_ensemble,
    evaluate_global,
    find_optimal_threshold,
)

# ---------------------------------------------------------------------------
# evaluate_ensemble
# ---------------------------------------------------------------------------


class _SqueezingBCE(torch.nn.Module):
    """BCE that accepts ``(B, 1, H, W)`` logits and a ``(B, H, W)`` mask."""

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.binary_cross_entropy_with_logits(logits.squeeze(1), target)


class _RampConv(torch.nn.Module):
    """1x1 conv with seeded weights: output spatial size mirrors the input."""

    def __init__(self, seed: int, scale: float) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.conv = torch.nn.Conv2d(3, 1, 1)
        with torch.no_grad():
            self.conv.weight.copy_(torch.randn_like(self.conv.weight) * scale)
            self.conv.bias.copy_(torch.randn(1) * scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        return self.conv(x)


class _ValDataset(torch.utils.data.Dataset):
    """Tiny in-memory split: 64x64 images, 256x256 masks, 4 samples."""

    def __init__(self, n: int = 4) -> None:
        g = torch.Generator().manual_seed(7)
        self.images = [torch.randn(3, 64, 64, generator=g) for _ in range(n)]
        self.masks = [torch.randint(0, 2, (256, 256), generator=g).long() for _ in range(n)]

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.images[i], self.masks[i]


def _make_dummy_module(seed: int, scale: float) -> object:
    pytest.importorskip("torch")

    from deepcontrail.segmentation.training import SegmentationModule

    module = SegmentationModule(
        model=_RampConv(seed, scale),
        loss_fn=_SqueezingBCE(),
        lr=1e-4,
        weight_decay=0.0,
        scheduler="CosineAnnealingLR",
        epochs=1,
        native_size=256,
    )
    module.eval()
    return module  # type: ignore[return-value]


def _val_loader() -> object:
    torch = pytest.importorskip("torch")
    loader = torch.utils.data.DataLoader(_ValDataset(), batch_size=2, shuffle=False)
    return loader  # type: ignore[return-value]


def test_find_optimal_threshold_perfect_predictions_give_dice_one() -> None:
    targets = np.array([0, 0, 1, 1, 1, 0], dtype=np.uint8)
    probs = np.array([0.0, 0.0, 1.0, 1.0, 1.0, 0.0], dtype=np.float32)

    threshold, dice = find_optimal_threshold(probs, targets)

    assert dice == 1.0, f"Perfect predictions should yield Dice=1.0, got {dice}"
    assert 0.0 < threshold < 1.0


def test_find_optimal_threshold_all_zeros_gives_dice_one() -> None:
    targets = np.zeros(100, dtype=np.uint8)
    probs = np.zeros(100, dtype=np.float32)

    _threshold, dice = find_optimal_threshold(probs, targets)

    assert dice == 1.0, "All-zero targets with all-zero probs should give Dice=1.0"


def test_find_optimal_threshold_between_zero_and_one() -> None:
    rng = np.random.default_rng(42)
    targets = rng.integers(0, 2, size=200).astype(np.uint8)
    probs = rng.random(200).astype(np.float32)

    threshold, _dice = find_optimal_threshold(probs, targets)

    assert 0.0 < threshold < 1.0, f"Threshold should be in (0, 1), got {threshold}"


def test_find_optimal_threshold_custom_thresholds_respected() -> None:
    targets = np.array([0, 1, 1, 0], dtype=np.uint8)
    probs = np.array([0.1, 0.6, 0.7, 0.2], dtype=np.float32)
    custom = np.array([0.3, 0.5, 0.8])

    threshold, _dice = find_optimal_threshold(probs, targets, thresholds=custom)

    assert threshold in [0.3, 0.5, 0.8], (
        f"Threshold should be one of the custom values, got {threshold}"
    )


def test_find_optimal_threshold_returns_best_dice_value() -> None:
    targets = np.array([1, 1, 0, 0, 1], dtype=np.uint8)
    probs = np.array([0.9, 0.8, 0.1, 0.2, 0.7], dtype=np.float32)

    threshold, dice = find_optimal_threshold(probs, targets)

    preds = (probs > threshold).astype(np.uint8)
    tp = float(np.sum(preds & targets))
    expected_dice = 2.0 * tp / (float(np.sum(preds)) + float(np.sum(targets)))
    assert abs(dice - expected_dice) < 1e-6, (
        f"Returned dice ({dice}) doesn't match recomputed ({expected_dice})"
    )


def test_evaluate_ensemble_averages_multiple_models(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("pytorch_lightning")
    import pytorch_lightning as pl

    from deepcontrail.segmentation.losses import LossConfig
    from deepcontrail.segmentation.models import ModelConfig
    from deepcontrail.segmentation.training import evaluate_ensemble, evaluate_global

    device = torch.device("cpu")
    loader = _val_loader()

    # Train two dummy modules (different init) and checkpoint them.
    module_a = _make_dummy_module(1, 1.0)
    module_b = _make_dummy_module(2, 1.0)

    trainer = pl.Trainer(
        accelerator="cpu",
        devices=1,
        max_epochs=1,
        logger=False,
        enable_model_summary=False,
        default_root_dir=str(tmp_path),
    )
    ckpt_a = str(tmp_path / "fold_a.ckpt")
    ckpt_b = str(tmp_path / "fold_b.ckpt")
    trainer.fit(module_a, loader)
    trainer.save_checkpoint(ckpt_a)
    trainer.fit(module_b, loader)
    trainer.save_checkpoint(ckpt_b)

    cfg = ModelConfig()
    loss_cfg = LossConfig()

    # Rebuild modules from the checkpoint; architecture/loss come from the
    # monkeypatched factories, mirroring how scripts/evaluate.py loads folds.
    monkeypatch.setattr(
        "deepcontrail.segmentation.training.evaluation.build_model",
        lambda c: _make_dummy_module(0, 0.0).model,
    )
    monkeypatch.setattr(
        "deepcontrail.segmentation.training.evaluation.build_loss", lambda c: _SqueezingBCE()
    )

    ens = evaluate_ensemble(
        [ckpt_a, ckpt_b], cfg, loss_cfg, _dummy_training_cfg(), loader, device, 2
    )
    a_only = evaluate_global(module_a, loader, device)

    # Same metrics layout as the single-model evaluator.
    assert set(ens) == set(a_only), f"keys mismatch: {set(ens)} vs {set(a_only)}"
    for key, value in ens.items():
        if key.endswith("threshold"):
            continue
        assert 0.0 <= value <= 1.0, f"{key}={value} out of [0, 1]"

    # Averaging two different models changes the result versus one model.
    assert ens != a_only, "ensemble should differ from any single fold"
    # Deterministic: identical checkpoints produce identical metrics.
    ens2 = evaluate_ensemble(
        [ckpt_a, ckpt_b], cfg, loss_cfg, _dummy_training_cfg(), loader, device, 2
    )
    assert ens == ens2


class _DummyTrainingConfig:
    """Minimal stand-in for TrainingConfig used only as a build-loss arg."""

    lr = 1e-4
    weight_decay = 0.0
    scheduler = "CosineAnnealingLR"
    epochs = 1
    warmup_epochs = 0
    scheduler_interval = "epoch"


def _dummy_training_cfg() -> object:
    return _DummyTrainingConfig()  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# Fed-memory validation loaders (four-item batches)
# ---------------------------------------------------------------------------


class _FedModel(torch.nn.Module):
    """A 1x1 conv over the image and memory channels, weighted heavily on the memory channel.

    Feeding each frame the map of its previous frame then clearly changes its prediction, so a
    fed-memory evaluation differs from an empty-memory one.
    """

    def __init__(self, seed: int = 0) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.conv = torch.nn.Conv2d(4, 1, 1)
        with torch.no_grad():
            self.conv.weight[0, 3] = 3.0  # the last (memory) channel

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        return self.conv(x)


def _fed_module(seed: int = 0) -> object:
    """Build a ``SegmentationModule`` (native 8) whose prediction depends on the fed memory channel."""
    from deepcontrail.segmentation.losses import LossConfig, build_loss
    from deepcontrail.segmentation.training import SegmentationModule

    return SegmentationModule(
        model=_FedModel(seed),
        loss_fn=build_loss(LossConfig(name="bce")),
        lr=1e-3,
        weight_decay=0.0,
        scheduler="CosineAnnealingLR",
        epochs=1,
        native_size=8,
    )


# Global indices in time order (position 0, then 1, then 2, across the two sequences).
_FED_ORDER = [0, 3, 1, 4, 2, 5]
# Previous frame's index per global index (-1 at a sequence start).
_FED_PREV = [-1, -1, 0, 3, 1, 4]


class _FedDataset(torch.utils.data.Dataset):
    """Two sequences of three frames, returned in time order as four-tuple ``(image, mask, ...)``.

    A fed-memory validation loader groups them by position, so each previous frame is predicted in
    an earlier batch.
    """

    def __init__(self) -> None:
        g = torch.Generator().manual_seed(11)
        self.images = [torch.rand(3, 8, 8, generator=g) for _ in range(6)]
        self.masks = [torch.randint(0, 2, (8, 8), generator=g).long() for _ in range(6)]

    def __len__(self) -> int:
        return len(_FED_ORDER)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        index = _FED_ORDER[i]
        image = torch.cat([self.images[index], torch.zeros(1, 8, 8)], dim=0)  # empty memory slot
        # Scalars (as the dataset does): the loader stacks them into (B,) index and prev tensors.
        return image, self.masks[index], torch.tensor(index), torch.tensor(_FED_PREV[index])


def _fed_loader() -> object:
    return torch.utils.data.DataLoader(_FedDataset(), batch_size=2, shuffle=False)


class _TwoTupleAdapter(torch.utils.data.Dataset):
    """The same items as plain ``(image, mask)`` two-tuples, for the two-item training path."""

    def __init__(self) -> None:
        self._src = _FedDataset()

    def __len__(self) -> int:
        return len(self._src)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        image, mask, _index, _prev = self._src[i]
        return image, mask


def _train_loader() -> object:
    return torch.utils.data.DataLoader(_TwoTupleAdapter(), batch_size=2, shuffle=False)


def test_evaluate_global_on_a_fed_loader_equals_a_hand_fed_loop() -> None:
    """With a fed loader, evaluate_global feeds each frame the map of its previous frame.

    Its Dice and threshold match a hand-fed loop, and differ from an empty memory, so feeding
    really happens.
    """
    module = _fed_module(0)
    loader = _fed_loader()

    metrics = evaluate_global(module, loader, torch.device("cpu"), prefix="val")

    # The same feed-by-hand loop evaluate_global runs internally (under no_grad, like it does).
    stored: dict[int, torch.Tensor] = {}
    probs_chunks: list[np.ndarray] = []
    targets_chunks: list[np.ndarray] = []
    with torch.no_grad():
        for images, masks, index, prev in loader:
            memory = torch.zeros_like(images[:, -1:])
            for i, p in enumerate(prev.tolist()):
                if p >= 0 and p in stored:
                    memory[i, 0] = stored.pop(int(p))
            images = torch.cat([images[:, :3], memory], dim=1)
            probs = torch.sigmoid(module(images)).squeeze(1)
            for i, k in enumerate(index.tolist()):
                stored[int(k)] = probs[i]
            probs_chunks.append(probs.cpu().numpy().ravel())
            targets_chunks.append(masks.numpy().ravel())
    probs_flat = np.concatenate(probs_chunks)
    targets_flat = np.concatenate(targets_chunks)
    threshold, dice = find_optimal_threshold(probs_flat, targets_flat)
    dice_at_05 = dice_coefficient((probs_flat > 0.5).astype(np.uint8), targets_flat)

    assert metrics["final/val_threshold"] == threshold
    assert metrics["final/val_dice_global"] == dice
    assert metrics["final/val_dice_at_0.5"] == dice_at_05

    # An empty memory (never feeding) gives different probabilities, so feeding changed the result.
    empty_chunks: list[np.ndarray] = []
    with torch.no_grad():
        for images, _masks, _index, _prev in loader:
            images = torch.cat([images[:, :3], torch.zeros(images.shape[0], 1, 8, 8)], dim=1)
            empty_chunks.append(torch.sigmoid(module(images)).squeeze(1).numpy().ravel())
    empty_dice = dice_coefficient(
        (np.concatenate(empty_chunks) > 0.5).astype(np.uint8), targets_flat
    )
    assert empty_dice != dice, "the fed memory must change the predictions"


def test_evaluate_global_accepts_two_item_batches_unchanged() -> None:
    """A plain two-item loader still works and returns the same metric layout (regression)."""
    module = _make_dummy_module(1, 1.0)
    metrics = evaluate_global(module, _val_loader(), torch.device("cpu"), prefix="val")

    assert set(metrics) == {
        "final/val_dice_global",
        "final/val_iou_global",
        "final/val_threshold",
        "final/val_dice_at_0.5",
    }
    for key, value in metrics.items():
        if key.endswith("threshold"):
            continue
        assert 0.0 <= value <= 1.0


def test_evaluate_ensemble_on_a_fed_loader_runs(tmp_path, monkeypatch) -> None:
    """evaluate_ensemble accepts four-tuple fed batches, feeding the averaged map forward.

    It feeds the ensemble's averaged map to each frame's next one, and is deterministic across
    identical runs.
    """
    pytest.importorskip("pytorch_lightning")
    import pytorch_lightning as pl

    from deepcontrail.segmentation.losses import LossConfig
    from deepcontrail.segmentation.models import ModelConfig

    device = torch.device("cpu")
    fed_loader = _fed_loader()

    trainer = pl.Trainer(
        accelerator="cpu",
        devices=1,
        max_epochs=1,
        logger=False,
        enable_model_summary=False,
        default_root_dir=str(tmp_path),
    )
    ckpt_a = str(tmp_path / "fold_a.ckpt")
    ckpt_b = str(tmp_path / "fold_b.ckpt")
    # Training never feeds memory (only validation does): train on two-item batches.
    trainer.fit(_fed_module(1), _train_loader())
    trainer.save_checkpoint(ckpt_a)
    trainer.fit(_fed_module(2), _train_loader())
    trainer.save_checkpoint(ckpt_b)

    monkeypatch.setattr(
        "deepcontrail.segmentation.training.evaluation.build_model",
        lambda _cfg: _fed_module(9).model,
    )
    monkeypatch.setattr(
        "deepcontrail.segmentation.training.evaluation.build_loss", lambda _cfg: _SqueezingBCE()
    )

    common = (ModelConfig(), LossConfig(), _dummy_training_cfg(), fed_loader, device, 2)
    ens = evaluate_ensemble([ckpt_a, ckpt_b], *common, prefix="ens")
    ens2 = evaluate_ensemble([ckpt_a, ckpt_b], *common, prefix="ens")

    assert set(ens) == {
        "final/ens_dice_global",
        "final/ens_iou_global",
        "final/ens_threshold",
        "final/ens_dice_at_0.5",
    }
    for key, value in ens.items():
        if key.endswith("threshold"):
            continue
        assert 0.0 <= value <= 1.0, f"{key}={value} out of [0, 1]"
    assert ens == ens2, "the fed ensemble is deterministic"
