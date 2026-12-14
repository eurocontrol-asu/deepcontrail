"""Lightning module for contrail segmentation training."""

from __future__ import annotations

from typing import Any

import pytorch_lightning as pl
import torch
import torch.nn.functional as F

from deepcontrail.segmentation.training.fed_memory import FedMemory


class SegmentationModule(pl.LightningModule):
    """Thin Lightning wrapper around a plain ``nn.Module`` segmentation model.

    Parameters
    ----------
    model
        Segmentation model returning logits of shape ``(B, 1, H, W)``.
    loss_fn
        Loss function accepting ``(logits, target)`` pairs.
    lr
        Learning rate.
    weight_decay
        Weight decay for the optimizer.
    scheduler
        Scheduler name.
    optimizer
        ``"AdamW"`` (decoupled weight decay) or ``"Adam"`` (weight decay as an L2 penalty).
    epochs
        Total training epochs (used for ``CosineAnnealingLR``'s ``T_max``).
    native_size
        Native mask resolution (height and width) the model output is resized
        back to before loss/metric computation. The dataset keeps masks at this
        size even when images are upscaled to ``image_size`` (``SegmentationDataset.native_size``).
    """

    def __init__(
        self,
        model: torch.nn.Module,
        loss_fn: torch.nn.Module,
        lr: float,
        weight_decay: float,
        scheduler: str,
        epochs: int,
        native_size: int,
        warmup_epochs: int = 0,
        scheduler_interval: str = "epoch",
        steps_per_epoch: int = 1,
        optimizer: str = "AdamW",
    ) -> None:
        super().__init__()
        self.save_hyperparameters(ignore=["model", "loss_fn"])
        self.model = model
        self.loss_fn = loss_fn
        self.lr = lr
        self.weight_decay = weight_decay
        self.scheduler_name = scheduler
        self.epochs = epochs
        self.warmup_epochs = warmup_epochs
        self.scheduler_interval = scheduler_interval
        self.steps_per_epoch = steps_per_epoch
        self.optimizer_name = optimizer
        self.native_size = native_size

        # Fed validation memory: this epoch's predictions, by item index, until their next frame.
        self._fed = FedMemory()
        # Running (overlap, predicted, target) pixel counts of the training epoch, and of the
        # validation epoch (plus its target pixels that are neither 0 nor 1): global Dice/IoU at
        # constant memory, however large the validation set. Plain attributes, not buffers, so
        # the state_dict (and loading existing checkpoints) is unchanged.
        self._train_counts: torch.Tensor | None = None
        self._val_counts: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass, resizing model output back to native mask resolution.

        The model runs at the (possibly upscaled) input resolution. Its output
        is interpolated back to ``native_size`` so it matches the native-
        resolution masks used for loss and metric computation.
        """
        output = self.model(x)
        if output.shape[-2] != self.native_size:
            output = F.interpolate(
                output, size=self.native_size, mode="bilinear", align_corners=False
            )
        return output  # type: ignore[no-any-return]

    def training_step(
        self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int
    ) -> torch.Tensor:
        """Compute the training loss for one batch."""
        images, masks = batch
        logits = self(images)
        loss = self.loss_fn(logits, masks.float())

        self.log("train_loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        # Per-step loss (every `log_every_n_steps`) for the fine-grained training curve.
        self.log("train_loss_step", loss, on_step=True, on_epoch=False)

        with torch.no_grad():
            preds = torch.sigmoid(logits).squeeze(1) > 0.5
            # Soft labels: a pixel is contrail when more than half the annotators marked it.
            targets = masks > 0.5
            # Exact integer pixel counts; float64 would fail on devices without it (Apple MPS).
            counts = torch.stack([(preds & targets).sum(), preds.sum(), targets.sum()])
            self._train_counts = (
                counts if self._train_counts is None else self._train_counts + counts
            )
        return loss

    def on_train_epoch_end(self) -> None:
        """Log global train Dice and IoU (threshold 0.5) for the epoch, then reset."""
        if self._train_counts is None:
            return
        overlap, predicted, target = self._train_counts.tolist()
        dice, iou = _pooled_dice_iou(overlap, predicted, target)
        self.log("train_dice", dice, prog_bar=True)
        self.log("train_iou", iou)
        self._train_counts = None

    def on_validation_epoch_start(self) -> None:
        """Start every validation with no fed memory."""
        self._fed.reset()

    def validation_step(self, batch: tuple[torch.Tensor, ...], batch_idx: int) -> None:
        """Accumulate the pixel counts of the epoch's global Dice and IoU (threshold 0.5).

        Four integers are kept per epoch (overlap, predicted, target, and target pixels that are
        neither 0 nor 1), never the batch's maps: the memory does not grow with the validation set.
        A batch of four, ``(images, masks, index, prev)``, comes from a fed-memory validation
        (``memory_prior: feed``): the last input channel is replaced by the model's own prediction
        for each item's previous frame (zeros where there is none), as at inference, and this
        batch's predictions are kept for the items of the next frames.
        """
        items = list(batch)  # a list: its length check does not narrow a tuple type
        index = None
        if len(items) >= 4:
            images, masks, index, prev = items[0], items[1], items[2], items[3]
            images = self._fed.feed(images, prev)
        else:
            images, masks = items[0], items[1]
        logits = self(images)
        loss = self.loss_fn(logits, masks.float())
        if index is not None:
            probs = torch.sigmoid(logits.detach()).squeeze(1)
            self._fed.store(index, probs)

        with torch.no_grad():
            preds = torch.sigmoid(logits).squeeze(1) > 0.5
            targets = masks == 1
            not_binary = (masks != 0) & ~targets
            counts = torch.stack(
                [(preds & targets).sum(), preds.sum(), targets.sum(), not_binary.sum()]
            )
            self._val_counts = counts if self._val_counts is None else self._val_counts + counts

        self.log("val_loss", loss, on_step=False, on_epoch=True, prog_bar=True)

    def on_validation_epoch_end(self) -> None:
        """Log global Dice and IoU (threshold 0.5) over the whole validation set, then reset.

        The same values as ``deepcontrail.core.metrics`` on the concatenated maps. Nothing is
        logged when the epoch had no batch.

        Raises
        ------
        ValueError
            If a validation target held a value other than 0 or 1: validation scores binary
            masks (the strict consensus), as the core metrics require.
        """
        self._fed.reset()
        if self._val_counts is None:
            return
        overlap, predicted, target, not_binary = self._val_counts.tolist()
        self._val_counts = None
        if not_binary:
            msg = (
                f"validation targets must contain only 0 and 1, got {not_binary} pixel(s) "
                "with another value"
            )
            raise ValueError(msg)
        dice, iou = _pooled_dice_iou(overlap, predicted, target)
        self.log("val_dice", dice, prog_bar=True)
        self.log("val_iou", iou, prog_bar=True)

    def configure_optimizers(self) -> dict[str, Any]:
        """Build optimizer and learning rate scheduler."""
        optimizers = {"AdamW": torch.optim.AdamW, "Adam": torch.optim.Adam}
        if self.optimizer_name not in optimizers:
            raise ValueError(
                f"unknown optimizer {self.optimizer_name!r}; expected {list(optimizers)}"
            )
        optimizer = optimizers[self.optimizer_name](
            self.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )

        per_step = self.scheduler_interval == "step"
        unit = self.steps_per_epoch if per_step else 1

        if self.warmup_epochs > 0 and self.scheduler_name == "CosineAnnealingLR":
            warmup_iters = self.warmup_epochs * unit
            decay_iters = (self.epochs - self.warmup_epochs) * unit

            warmup = torch.optim.lr_scheduler.LinearLR(
                optimizer,
                start_factor=0.01,
                end_factor=1.0,
                total_iters=warmup_iters,
            )
            cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=decay_iters,
            )
            scheduler: torch.optim.lr_scheduler.LRScheduler = torch.optim.lr_scheduler.SequentialLR(
                optimizer, [warmup, cosine], milestones=[warmup_iters]
            )
        else:
            t_max = self.epochs * unit if per_step else self.epochs
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=t_max)

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": self.scheduler_interval,
            },
        }


def _pooled_dice_iou(overlap: int, predicted: int, target: int) -> tuple[float, float]:
    """Return Dice and IoU from pooled pixel counts, as ``deepcontrail.core.metrics`` gives them.

    The smoothing is the core metrics' (1e-6), so an empty prediction and target give 1.
    """
    smooth = 1e-6
    dice = (2 * overlap + smooth) / (predicted + target + smooth)
    iou = (overlap + smooth) / (predicted + target - overlap + smooth)
    return dice, iou
