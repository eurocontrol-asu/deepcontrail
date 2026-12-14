"""Export a trained Lightning checkpoint as a pretrained bundle, with a draft model card.

Writes ``model.safetensors`` + ``config.json`` (loadable with
``deepcontrail.segmentation.load_pretrained``) and a ``README.md`` model card, then
checks that the bundle reproduces the checkpoint's outputs exactly.

Usage
-----
::

    uv run python packages/segmentation/scripts/export_pretrained.py \
        --checkpoint /path/to/run/best-val_dice=0.6978.ckpt \
        --config packages/segmentation/configs/experiment.yaml \
        --output-dir /path/to/bundle \
        --metric test_dice_tta_at_0.5=0.6974 --metric test_dice_at_0.5=0.6890 \
        --instance-pipeline packages/instance/configs/instance_pipeline.yaml \
        --score-model /path/to/score_model.json

``--instance-pipeline`` (and ``--score-model``, trained on this model's predictions) ship the
instance step with the weights; they need ``deepcontrail-instance``.

The licence and attribution sections of the card are left for a person to fill in before
publishing.
"""

from __future__ import annotations

import argparse
from importlib.metadata import version
from pathlib import Path
from typing import Any

import torch

from deepcontrail.core.contract import DatasetContractError, read_band_manifest, read_dataset_info
from deepcontrail.segmentation.models import build_model
from deepcontrail.segmentation.pretrained import (
    BUNDLE_FORMAT_VERSION,
    PretrainedConfig,
    load_pretrained,
    required_format_version,
    save_pretrained,
)
from deepcontrail.segmentation.training import load_configs


def _parse_metric(text: str) -> tuple[str, float]:
    name, sep, value = text.partition("=")
    if not sep:
        msg = f"--metric expects name=value, got {text!r}"
        raise argparse.ArgumentTypeError(msg)
    return name, float(value)


def _band_description(keys: tuple[str, ...], root: str) -> str:
    """Describe ``a - b`` by key, with the sensor's band IDs when the dataset has them."""
    text = " - ".join(keys)
    try:
        manifest = read_band_manifest(root)
    except DatasetContractError:
        return text
    bands = [manifest.channels[manifest.index_of(k)].sensor_band for k in keys]
    if all(bands):
        noun = "band" if len(bands) == 1 else "bands"
        text += f" ({manifest.sensor} {noun} {' - '.join(b for b in bands if b)})"
    return text


def _model_card(config: PretrainedConfig, data_root: str, name: str) -> str:
    """Draft README.md for the Hugging Face Hub."""
    channels = "\n".join(
        f"| {colour} | {_band_description(ch.bands, data_root)} | {list(ch.bounds)} |"
        for colour, ch in zip("RGB", config.false_color.channels, strict=True)
    )
    metrics = "\n".join(f"| `{k}` | {v:.4f} |" for k, v in config.metrics.items()) or "| - | - |"
    provenance = "\n".join(f"| {k} | `{v}` |" for k, v in config.provenance.items())
    tta = "recommended (8 flips/rotations averaged)" if config.tta else "not used"
    input_line, usage = _input_and_usage(config)
    # predict() cuts a scene into native_size windows (a larger one: overlapping by half, blended)
    # and gives each window to the network at image_size.
    windows = (
        f"in windows of {config.native_size} px (a larger scene: windows overlapping by half, "
        "blended)"
    )
    if config.native_size != config.image_size:
        windows += f", each resized to {config.image_size} px,"
    return f"""---
library_name: deepcontrail
tags: [contrails, semantic-segmentation, remote-sensing, satellite]
license: TO FILL IN
---

# {name}

Contrail segmentation model for
[DeepContrail](https://github.com/eurocontrol-asu/deepcontrail): per-pixel contrail
probability in a satellite false-colour composite.

## Model

- **Architecture:** {config.model.architecture}, encoder `{config.model.encoder_name}`
- **Input:** {input_line} in [0, 1] (below), {windows} and
  normalised with mean {list(config.normalize.mean)}, std {list(config.normalize.std)}
- **Output:** contrail probability at the input's resolution; contrail where > {config.threshold}
- **Test-time augmentation:** {tta}

## Input composite

| Channel | Bands | Bounds (scaled to [0, 1], clipped) |
|---|---|---|
{channels}

## Usage

{usage}

## Evaluation

| Metric | Value |
|---|---|
{metrics}

## Provenance

| | |
|---|---|
{provenance}

## Licence and attribution

TO FILL IN before publishing: the licence of these weights, and the attribution
required by the training data's licence.
"""


_SINGLE_FRAME_USAGE = """```python
from deepcontrail.core import false_color_from_spectral, read_band_manifest
from deepcontrail.segmentation import load_pretrained, predict

model = load_pretrained("<this repository>")
composite = false_color_from_spectral(bands, model.config.false_color, read_band_manifest(root))
probabilities = predict(model, composite, tta=model.config.tta)
mask = probabilities > model.config.threshold
```

`bands` is one `spectral_bands/<id>.npy` array of a dataset in the DeepContrail format."""

_SEQUENCE_USAGE = """```python
from deepcontrail.core import false_color_from_spectral, read_band_manifest
from deepcontrail.segmentation import load_pretrained, predict_sequence

model = load_pretrained("<this repository>")
manifest = read_band_manifest(root)
composites = [false_color_from_spectral(b, model.config.false_color, manifest) for b in sequence]
for probabilities in predict_sequence(model, composites, tta=model.config.tta):
    mask = probabilities > model.config.threshold
```

`sequence` holds the `spectral_bands/<id>.npy` arrays of one sequence of a dataset in the
DeepContrail format, in time order, consecutive at the cadence the model was trained on (no gap
detection). Call `predict_sequence` once per sequence: it stacks the neighbour frames (the nearest
frame repeated at each end){memory_note}."""


def _input_and_usage(config: PretrainedConfig) -> tuple[str, str]:
    """Return the card's input description and usage example for this bundle.

    A temporal or track-memory bundle cannot predict one 3-channel composite with ``predict``:
    its example uses ``predict_sequence``, which stacks the frames and feeds the memory.
    """
    k = config.neighbour_frames
    memory = config.model.track_memory
    if k == 0 and not memory:
        return "a 3-channel composite", _SINGLE_FRAME_USAGE
    parts = []
    if k:
        parts.append(f"the 3-channel composites of {2 * k + 1} consecutive frames (t-{k} to t+{k})")
    else:
        parts.append("a 3-channel composite")
    if memory:
        parts.append(
            "plus the model's own probability map of the previous frame as a memory channel"
        )
    memory_note = " and feeds each frame the map of the previous frame" if memory else ""
    return ", ".join(parts), _SEQUENCE_USAGE.format(memory_note=memory_note)


_INSTANCE_CARD_SECTION = """
## Instance segmentation

This bundle also carries the instance step tuned for this model (`instance_pipeline.yaml`,
`score_model.json`), read with
[`deepcontrail-instance`](https://github.com/eurocontrol-asu/deepcontrail/tree/main/packages/instance):

```python
from deepcontrail.instance import load_instance_step

step = load_instance_step(model.directory, tta=model.config.tta)
masks, scores = step(probabilities)  # one boolean mask and one score per contrail
```

The score model is valid only for this model's probabilities, made with the same TTA setting.
"""


def _add_instance_step(
    directory: Path, pipeline: Path, score_model: Path | None, tta: bool
) -> None:
    """Copy the instance step into the bundle and check it fits the bundle's TTA setting."""
    from deepcontrail.instance import (
        InstancePipelineConfig,
        ScoreModel,
        load_instance_step,
        save_instance_step,
    )

    config = InstancePipelineConfig.from_yaml(pipeline)
    model = ScoreModel.from_json(score_model) if score_model is not None else None
    save_instance_step(directory, config, model)
    load_instance_step(directory, tta=tta)  # refuses a score model made with the other TTA


def main(argv: list[str] | None = None) -> int:
    """Export the checkpoint, check the bundle against it, write the card; return 0."""
    parser = argparse.ArgumentParser(description="Export a checkpoint as a pretrained bundle.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Lightning .ckpt file.")
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help=(
            "Experiment YAML the run was trained with"
            " (architecture and preprocessing come from it)."
        ),
    )
    parser.add_argument("--output-dir", type=Path, required=True, help="Bundle directory.")
    parser.add_argument(
        "--metric",
        type=_parse_metric,
        action="append",
        default=[],
        help="Evaluation result to record, name=value (repeatable).",
    )
    parser.add_argument("--run-name", default=None, help="Training run (default: ckpt folder).")
    parser.add_argument("--threshold", type=float, default=0.5, help="Decision threshold.")
    parser.add_argument(
        "--tta",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Whether test-time augmentation is recommended for this model"
            " (recorded in config.json)."
        ),
    )
    parser.add_argument(
        "--instance-pipeline",
        type=Path,
        default=None,
        help="instance_pipeline.yaml to ship with the bundle (needs deepcontrail-instance).",
    )
    parser.add_argument(
        "--score-model",
        type=Path,
        default=None,
        help="score_model.json trained on this model's predictions (needs --instance-pipeline).",
    )
    args = parser.parse_args(argv)
    if args.score_model is not None and args.instance_pipeline is None:
        parser.error("--score-model needs --instance-pipeline: it is valid only for its pipeline")

    data_cfg, _, _, model_cfg, _loss_cfg, training_cfg, *_ = load_configs(args.config)
    checkpoint: dict[str, Any] = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    weights = {
        k.removeprefix("model."): v
        for k, v in checkpoint["state_dict"].items()
        if k.startswith("model.")
    }
    model = build_model(model_cfg.model_copy(update={"encoder_weights": None}))
    model.load_state_dict(weights, strict=True)
    model.eval()

    provenance = {
        "checkpoint": args.checkpoint.name,
        "run_name": args.run_name or args.checkpoint.parent.name,
        "deepcontrail_version": version("deepcontrail-segmentation"),
    }
    if training_cfg.init_from is not None:
        provenance["init_from"] = training_cfg.init_from
    if training_cfg.init_revision is not None:
        provenance["init_revision"] = training_cfg.init_revision
    try:
        info = read_dataset_info(data_cfg.root)
        provenance["data_source"] = info.source
        if info.export is not None:
            provenance["data_export"] = info.export
    except DatasetContractError:
        pass

    # Build the config fields first (a placeholder version keeps the constructor happy), then set
    # the format version to the lowest the fields need: 1 for a GOES bundle (readable by 0.3.x), 2
    # for a temporal, track-memory or NaN-fill one.
    config = PretrainedConfig(
        format_version=BUNDLE_FORMAT_VERSION,
        model=model_cfg,
        false_color=data_cfg.false_color,
        normalize=data_cfg.normalize,
        image_size=data_cfg.image_size,
        native_size=int(checkpoint["hyper_parameters"]["native_size"]),
        neighbour_frames=data_cfg.neighbour_frames,
        threshold=args.threshold,
        tta=args.tta,
        metrics=dict(args.metric),
        provenance=provenance,
    )
    config = config.model_copy(update={"format_version": required_format_version(config)})
    save_pretrained(model, config, args.output_dir)

    # The bundle must give exactly the checkpoint's outputs, on the model's own input channels
    # (3 x (2k+1) for a temporal model, plus the memory channel of a track-memory model).
    loaded = load_pretrained(args.output_dir)
    x = torch.randn(
        1,
        model_cfg.in_channels + (1 if model_cfg.track_memory else 0),
        config.image_size,
        config.image_size,
        generator=torch.manual_seed(0),
    )
    with torch.no_grad():
        if not torch.equal(loaded.model(x), model(x)):
            msg = "the exported bundle does not reproduce the checkpoint's outputs"
            raise RuntimeError(msg)

    if args.instance_pipeline is not None:
        _add_instance_step(args.output_dir, args.instance_pipeline, args.score_model, config.tta)

    name = args.run_name or args.checkpoint.parent.name
    card = _model_card(config, data_cfg.root, name)
    if args.instance_pipeline is not None:
        card += _INSTANCE_CARD_SECTION
    (args.output_dir / "README.md").write_text(card)
    print(f"Exported {args.checkpoint} -> {args.output_dir} (outputs identical to the checkpoint)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
