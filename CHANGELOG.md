# Changelog

All notable changes to DeepContrail are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/). All packages share one version number.

## [Unreleased]

### Changed

- The MTG-I1 FCI quickstart says the model runs on the CPU unless `load_pretrained` gets
  `device="cuda"`, and gives the time per frame on a GPU and on a CPU, with and without
  test-time augmentation.
- The lowest supported versions are now tested: a new workflow installs each package with its
  dependencies at their lower bounds on Python 3.11 and runs its tests. Three bounds were too low
  and are raised: `pydantic>=2.1` (2.0 rejects the configs' field defaults), `pytorch-lightning>=2.4`
  (earlier versions import `pkg_resources`, missing without setuptools) and, for the `map` extra of
  `deepcontrail-instance`, `pycocotools>=2.0.7` (the first with wheels for Python 3.11).

## [0.4.0] - 2026-12-15

Temporal and track-memory segmentation models, for satellites that image the same area every few
minutes, such as MTG-I1 FCI, and the tools to train and evaluate them on whole frames.

### Added

- `deepcontrail-core`: `val_ids` fixes the validation scenes with a list (for example whole days);
  `bands.json` can declare `"nodata": "nan"`, and `FalseColorConfig.nan_fill` fills those pixels
  in the composite; the optional `metadata/neighbours.json` links each frame to its previous and
  next one (`read_neighbours`, `context_ids`); `read_stem_list` reads a file of scene ids.
- `deepcontrail-segmentation`:
  - `predict` takes scenes larger than the model's input: overlapping tiles, blended.
  - Training on random crops of large scenes (`data.crop_size`), validation on their tiles.
  - `training.init_from` starts from a pretrained model or a checkpoint (recorded in the bundle's
    provenance); `training.gradient_checkpointing` trades ~20% time for much less GPU memory.
  - Temporal models: neighbour frames through the same encoder, merged per scale
    (`model.temporal_fusion: features`), after a learned alignment
    (`model.temporal_alignment: correlation`).
  - Track memory: the previous frame's prediction as an input (`model.track_memory`,
    `model.memory_follows_flow`, `predict(..., memory=...)`), trained on corrupted previous labels
    (`data.memory_prior`, `data.memory_corruption`) and validated on its own predictions
    (`data.memory_validation: feed`). The README describes the input contract and its measured
    limits.
  - `predict_sequence` predicts a time-ordered sequence with a temporal or track-memory bundle:
    one map per frame, neighbour frames stacked and each frame fed the previous one's map.
  - Pretrained bundles record a `format_version`: 1 stays readable by 0.3.x, 2 is written for a
    temporal / track-memory / NaN-fill bundle and needs `>= 0.4`; a bundle newer than the library
    is refused with a clear message. The temporal / track-memory model is now re-entrant (the
    previous frame's flow is passed in, not kept on the module).
  - `configs/mtg.yaml`, the MTG reference configuration; `scripts/export_predictions.py` and
    `scripts/evaluate_scenes.py` predict and score whole scenes, sequences in time order.
- `deepcontrail-contraillife` (tools/contraillife): converter from
  [ContrailLife](https://doi.org/10.5281/zenodo.25023634), the MTG-I1 FCI contrail sequences, to the
  dataset format, with the whole-day split the MTG model was trained on
  (`deepcontrail-convert-contraillife`).

### Fixed

- Validation during training no longer keeps every batch's predictions and masks until the end
  of the epoch (two int64 copies of each map, 16 bytes per pixel): it adds up pixel counts, so its
  memory no longer grows with the validation set. `val_dice` and `val_iou` are unchanged.
- `prepare_training()`, and so `train()`, no longer sets PyTorch's float32 matmul precision for
  the rest of the process: `TrainingRun.fit()` trains at `"medium"` and then restores the
  caller's setting, even if training fails. The training script still runs at `"medium"`.
- `deepcontrail-segmentation` training notices (initial weights, gradient checkpointing, nesting
  pretrained weights) go to the module logger at INFO instead of stdout, so `train()` no longer
  writes to the console; the `deepcontrail-train` CLI still shows them.
- `scripts/export_predictions.py` refuses a rerun into an `--out` that already holds maps from a
  different bundle, config, split, TTA or memory mode — or maps with no manifest — instead of
  silently mixing two models in one directory.
- `scripts/evaluate_scenes.py` warns on stderr when it scores a test split without `--threshold`:
  the best-threshold line it reports over the sweep is optimistic on test.

### Changed

- The GOES-16 model moves to the Hugging Face repository
  [`eurocontrol-asu/deepcontrail-segmentation-goes`](https://huggingface.co/eurocontrol-asu/deepcontrail-segmentation-goes),
  next to the new `eurocontrol-asu/deepcontrail-segmentation-mtg`. The weights and the `v0.1.0`
  tag are unchanged, and the old name `eurocontrol-asu/deepcontrail-segmentation` still works.

## [0.3.1] - 2026-11-23

Documentation and metadata only: the code and the pretrained model are unchanged.

### Changed

- The README, `CITATION.cff` and the Zenodo record credit the people behind the project: the
  Zenodo record lists its contributors, and the README thanks them. The spelling of
  Valentin Tordjman-Levavasseur is corrected.

## [0.3.0] - 2026-11-16

Instance segmentation leaves preview, and the PyPI package `deepcontrail` installs the whole
library. The pretrained model is unchanged (Hugging Face revision `v0.1.0`); its instance files
(format version 1) are read as before.

### Added

- `pip install deepcontrail` installs the library: `deepcontrail-core`,
  `deepcontrail-segmentation` and `deepcontrail-instance[map,scores]`, at the same release. It
  has no code of its own; the OpenContrails converter stays a separate install.

### Changed

- `deepcontrail-instance` is no longer a preview: it has the same status as the other packages
  (alpha: the API may change between minor versions, and every change is listed here).
- `MannsteinConfig.min_r_score` is renamed `min_straightness` and compared directly with the
  straightness, so its value is the square of the old one (defaults 0.00613 and, for the
  consensus settings, 0.00299; detections are unchanged). `instance_pipeline.yaml` and
  `score_model.json` move to format version 2; version-1 files, such as those of the published
  model `v0.1.0`, are still read and converted, as is a hand-written file without `format_version`
  that uses `min_r_score`.
- `instance_pipeline.yaml` and `score_model.json` written by a newer `deepcontrail-instance` (a
  higher `format_version`) are refused with a message to upgrade. Any new field, or change of
  meaning, in these files raises their `format_version`.
- `load_instance_step` warns when a bundle has no `instance_pipeline.yaml` and the default
  settings are used.
- The root README shows the instance results and, in the quickstart, how to separate the
  contrails. The instance README explains what a score means, corrects the crossing-angle limit
  (contrails crossing at less than about 25° often merge) and says which instance step is
  published.

### Fixed

- An empty section in an instance config (`mannstein:` with nothing below it) counts as empty
  instead of raising a `TypeError`; a malformed config or score-model file gets a `ValueError`
  that names the file.
- The instance training and tuning scripts skip hidden files, like the rest of the library.
- The line-filter widths `sigma1` and `sigma_delta` are documented in their real units: one
  unit is about half a pixel (the default `sigma1` of 3.39 is about 1.6 px), not one pixel.

### Removed

- `deepcontrail.instance.instance_features`: it found the contrail among the scene's masks by
  object identity, so an equal copy of a mask got a wrong `shared_pixels_frac`. Use
  `scene_features(masks, probabilities, scores)`, now public, which describes every detection of
  a scene.

## [0.2.0] - 2026-11-13

Fixes and clearer behaviour on top of 0.1.0, found after the first release. The pretrained model
is unchanged (Hugging Face revision `v0.1.0`).

### Added

- `deepcontrail.core.scene_stems(directory, suffix)`: the ids of one dataset directory, skipping
  hidden files.
- Five sample scenes, published as the Hugging Face dataset `eurocontrol-asu/deepcontrail-samples`:
  the README quickstart now runs in a minute, without downloading the full dataset.

### Changed

- `predict` follows the model's `config.tta` when `tta` is not given (it defaulted to no
  test-time augmentation, while the released model recommends it). Pass `tta=False` for the
  previous behaviour.
- Dataset format: unknown fields in `bands.json` and `dataset_info.json` are now ignored with a
  warning naming them, instead of rejected, so optional fields can be added within version 1;
  a dataset of a newer format version gets an error asking to upgrade `deepcontrail-core`. The
  versioning rule is documented in the `deepcontrail-core` README.
- `deepcontrail.instance.refine.grow_instances` grows with 8-connectivity by default, like the
  instance pipeline (it defaulted to 4). The pipeline and the published instance step are
  unchanged.
- Instance scoring is much faster on busy scenes (11 s → 0.9 s for 613 detections), with
  identical features and scores.
- Package metadata names the author and the maintaining unit; the packages are published by the
  `eurocontrol-asu` PyPI organisation.
- `segmentation-models-pytorch` 0.6 is supported (the released model predicts bit-identically).

### Fixed

- `save_instance_step` without a score model removes an earlier `score_model.json` from the
  folder; it was left behind and still loaded.
- Hidden files, such as the `._<name>` companions macOS writes when copying a dataset, were
  counted as scenes by the validator, the segmentation dataset, the instance evaluation and the
  converter.
- The deprecated albumentations `ShiftScaleRotate` (removed in albumentations 3) is replaced by the
  equivalent `Affine`; augmentations are identical for the same seed.

### Removed

- `resolve_run_paths`, `CHECKPOINT_ROOT_ENV` and `MLFLOW_TRACKING_URI_ENV` are no longer exported
  by `deepcontrail.segmentation.training`; they served only the repository's training script,
  where they now live.

## [0.1.0] - 2026-11-11

The first release: semantic segmentation of contrails in GOES-16 ABI imagery, and a preview of
instance segmentation.

### Added

- `deepcontrail-core` (torch-free): the dataset format v1 (`bands.json`, `dataset_info.json`)
  and its validator `deepcontrail-validate`; false-colour composites built from band keys;
  train/validation/fold splits; Dice and IoU.
- `deepcontrail-segmentation`: dataset, models (segmentation-models-pytorch with timm encoders,
  including Unet++ with transformer-style encoders) and losses; a Lightning training entry point,
  `train()` / `deepcontrail-train`, with csv or MLflow logging; D4 test-time augmentation;
  pretrained models (`load_pretrained`, `predict`).
- `deepcontrail-instance` (preview; the API may change): splits a segmentation map into
  individual contrails and evaluates them with COCO metrics.
- `deepcontrail-opencontrails` (a tool): converts the OpenContrails TFRecords to the dataset
  format.
- Pretrained model [`eurocontrol-asu/deepcontrail-segmentation`](https://huggingface.co/eurocontrol-asu/deepcontrail-segmentation),
  revision `v0.1.0`: Unet++ with a CAFormer-B36 encoder, test Dice 0.6974 with test-time
  augmentation, plus the instance step tuned for it.

[Unreleased]: https://github.com/eurocontrol-asu/deepcontrail/compare/v0.4.0...HEAD
[0.4.0]: https://github.com/eurocontrol-asu/deepcontrail/releases/tag/v0.4.0
[0.3.1]: https://github.com/eurocontrol-asu/deepcontrail/releases/tag/v0.3.1
[0.3.0]: https://github.com/eurocontrol-asu/deepcontrail/releases/tag/v0.3.0
[0.2.0]: https://github.com/eurocontrol-asu/deepcontrail/releases/tag/v0.2.0
[0.1.0]: https://github.com/eurocontrol-asu/deepcontrail/releases/tag/v0.1.0
