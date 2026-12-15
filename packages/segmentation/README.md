# deepcontrail-segmentation

Semantic segmentation of contrails, part of
[DeepContrail](https://github.com/eurocontrol-asu/deepcontrail): the segmentation dataset,
transforms, model factory (segmentation-models-pytorch with timm encoders), losses, a Lightning
module, D4 test-time augmentation, a training entry point, and pretrained models.

It reads datasets in the DeepContrail format (see [`deepcontrail-core`](https://github.com/eurocontrol-asu/deepcontrail/tree/main/packages/core)).
`import deepcontrail.segmentation` stays light; torch is loaded by the parts that need it.

```bash
pip install deepcontrail-segmentation             # installs deepcontrail-core too
pip install "deepcontrail-segmentation[mlflow]"   # with the optional MLflow logger
```

Unet++ also works with transformer-style encoders such as CAFormer, which have no feature map at
half the input resolution: `build_model` adds a small convolutional stem for that level (two 3×3
convolutions, 64 channels), which segmentation-models-pytorch's Unet++ needs and cannot build itself.

## Pretrained models

A pretrained model is a folder (or Hugging Face Hub repository) with `model.safetensors` and a
`config.json` holding everything needed to run it: architecture, composite recipe by band key,
normalisation, input size, decision threshold and whether test-time augmentation is recommended.
`config.json` also records a `format_version`: **1** is readable by the released 0.3.x (a plain
GOES bundle), **2** adds the temporal, track-memory and NaN-fill fields and needs deepcontrail
`>= 0.4`. A bundle newer than the library is refused with a message to upgrade.
The reference models are published as
[`eurocontrol-asu/deepcontrail-segmentation-goes`](https://huggingface.co/eurocontrol-asu/deepcontrail-segmentation-goes)
(GOES-16 ABI, format 1) and
[`eurocontrol-asu/deepcontrail-segmentation-mtg`](https://huggingface.co/eurocontrol-asu/deepcontrail-segmentation-mtg)
(MTG-I1 FCI sequences, format 2, see below); `load_pretrained` also takes a local folder.

```python
from deepcontrail.core import false_color_from_spectral, read_band_manifest
from deepcontrail.segmentation import load_pretrained, predict

model = load_pretrained("eurocontrol-asu/deepcontrail-segmentation-goes", revision="v0.1.0")
composite = false_color_from_spectral(bands, model.config.false_color, read_band_manifest(root))
probabilities = predict(model, composite, tta=model.config.tta)
mask = probabilities > model.config.threshold
```

`predict` takes one `(H, W, 3)` composite or a batch `(N, H, W, 3)` of scenes at least the size the
model was trained on (`config.native_size`: 256 for the GOES-16 model, 512 for the MTG one) and
returns probabilities
at that resolution. A scene exactly that size is predicted as-is; a larger one is cut into
`native_size` tiles overlapping by half and blended with tent weights (centres weigh most), so the
pixel scale never changes. A scene smaller than `native_size` is refused, as it cannot be cut into
native-size tiles. It applies exactly the training preprocessing (resize, normalisation);
`pixel_shift=` aligns inputs that follow another label convention (0.5 for Kaggle data with a
`20250305` model).

A bundle may also carry the instance step tuned for its model (`instance_pipeline.yaml`,
`score_model.json`): `deepcontrail.instance.load_instance_step(model.directory)` reads it, and
`scripts/export_pretrained.py --instance-pipeline ... --score-model ...` adds it.

## Temporal and track-memory models

A model can see a sequence instead of a single image. Datasets whose scenes are the frames of
sequences link each frame to its previous and next one in `metadata/neighbours.json` (see
`deepcontrail-core`); the MTG reference configuration,
[`configs/mtg.yaml`](https://github.com/eurocontrol-asu/deepcontrail/blob/main/packages/segmentation/configs/mtg.yaml),
uses all of the options below.

- **Neighbour frames** (`data.neighbour_frames: 1`, `model.in_channels: 9`,
  `model.temporal_fusion: features`): frames t-1, t and t+1 go through the same encoder and their
  features are merged at every scale. With `model.temporal_alignment: correlation` the neighbours
  are first moved onto frame t by a motion the model finds itself, by comparing the frames'
  features at 1/8 scale (up to ±32 px each way at the input).
- **Track memory** (`model.track_memory: true`, `data.memory_prior: labels`): the model also
  takes a contrail probability map of the previous frame as one more input channel, so it can keep
  following a contrail as it ages and fades. In use the map is the model's own prediction for the
  previous frame; in training it is the previous frame's label, made to look like a prediction by
  `data.memory_corruption` (shifted, blurred, contrails dropped, false copies added).
  `model.memory_follows_flow: true` moves the map by the motion found for the previous frame.
  `data.memory_validation: feed` chooses the checkpoint on a validation fed with the model's own
  previous predictions, frames in time order, as in use.
- **Starting from a single-frame model** (`training.init_from`): the published model loads into
  the temporal and memory model as is; the new layers start so that, before training, the model
  gives exactly the single-frame model's output on frame t.

How the MTG model is built (128 M parameters):
- **Encoder** (93 M): the GOES-16 model's CAFormer-B36 with its half-scale stem, shared by the
  three frames, which go through it as one batch. Stacking the frames as input channels instead
  did not help.
- **Alignment** (0.02 M): at 1/8 scale the features of frame t and of each neighbour are projected
  to 64 channels and compared over a ±4-cell window (±32 px at the input; contrails drift about
  12 px per 10 minutes); a soft-argmax gives one flow per neighbour, which moves its features onto
  frame t at every scale.
- **Merge** (25 M): at every scale a 3×3 convolution maps the three frames' features back to the
  encoder's channels; it starts as the identity on frame t.
- **Memory** (0.25 M): the previous map, moved by the flow found for frame t-1, is pooled to every
  scale (mean and max) and added to the features through two 3×3 convolutions, the last starting
  at zero.
- **Decoder** (9 M): the Unet++ decoder and head of the GOES-16 model.

**Input contract of a track-memory model.** `predict(model, composite, memory=...)` predicts one
frame. To use the model as it was trained and evaluated:

1. Build `composite` from the frames t-1, t and t+1 of one sequence, in that order, each with
   `model.config.false_color` (so the prediction for t waits for frame t+1). At a sequence start
   or end, repeat frame t in place of the missing neighbour.
2. Predict the frames of a sequence in time order, passing as `memory` the probabilities returned
   for the previous frame. Start each sequence with `memory=None` (an empty memory).
3. Use the cadence the model was trained on (10 minutes for MTG).

`predict_sequence` does this in one call: give it the `(H, W, 3)` composites of one sequence in
time order and it yields one map per frame, stacking the neighbour frames (each end frame repeated,
as above) and feeding each frame the previous one's map as its memory. A new sequence needs a new
call — no memory is carried between calls — and the frames are assumed consecutive at the bundle's
cadence, so there is no gap detection.

```python
from deepcontrail.segmentation import load_pretrained, predict_sequence

model = load_pretrained("eurocontrol-asu/deepcontrail-segmentation-mtg", revision="v0.1.0")
frames = [...]  # the (H, W, 3) false-colour composites of one sequence, in time order
maps = list(predict_sequence(model, frames))  # one (H, W) map per frame, fed the previous one
```

The model runs on the CPU unless you pass `device="cuda"` to `load_pretrained`. With test-time
augmentation (the default), a 1024 px frame takes about 4 s on a recent GPU (about 4 GB of GPU
memory) and about 5 minutes on 8 CPU threads; `predict_sequence(model, frames, tta=False)` is 8
times faster, for a test Dice of 0.6525 instead of 0.6576.

`scripts/export_predictions.py` does exactly this for a dataset split. What we measured on the
MTG validation days, on the published model (change in Dice at threshold 0.45):

| Situation | Effect |
|---|---|
| 20-minute cadence instead of 10 | -0.008 (a model without memory loses as much) |
| 10% of the frames missing, the memory carried across the gaps | -0.002 |
| Same, memory reset at every gap | -0.009: keep feeding the memory across short gaps |
| A wrong memory (shifted 40 px) at one frame | back to normal after 4-5 frames (40-50 min) |
| Memory carried across a gap of 60 min / 90 min or more | still helps (+0.004) / no longer helps: start a new sequence after long gaps |

Known limits of the MTG model:
- thin cirrus can be taken for contrails, and the memory then carries the false detections along
  the sequence (one test sequence scores 0.18);
- long contrails fading into the background are missed more often than the labellers, who follow
  each contrail through the whole sequence;
- young contrails, at the start of their track, are found less often than older ones;
- `predict_sequence` does not detect gaps: the frames must be consecutive;
- the instance step (separating contrails) is not tuned for MTG yet.

## Training

Lightning's `Trainer` runs the training; the entry point builds it from an experiment YAML
(`data`, `model`, `loss`, `training` sections). The reference one,
[`configs/experiment.yaml`](https://github.com/eurocontrol-asu/deepcontrail/blob/main/packages/segmentation/configs/experiment.yaml), is in the repository, not in the installed
package: copy it as a starting point.

```bash
deepcontrail-train experiment.yaml --data-root /path/to/dataset --output-dir runs \
    [--run-name NAME] [--logger csv|mlflow] [--epochs N] [--accelerator gpu]
```

```python
from deepcontrail.segmentation import train

run = train("experiment.yaml", output_dir="runs")
print(run.best_checkpoint, run.best_val_dice)
```

Each run writes into `runs/<run-name>/`: the best checkpoint by validation Dice and the last
one, `split/train.txt` and `split/val.txt` (the exact records used), and the logger's files. The
logger is `training.logger` in the config: `csv` (default, no extra package) or `mlflow` (install
`deepcontrail-segmentation[mlflow]`; tracking URI from `MLFLOW_TRACKING_URI`, else
`<output-dir>/mlflow.db`). Metrics: train and validation loss, Dice and IoU per epoch, the
per-step loss and the learning rate.

`prepare_training(...)`, in `deepcontrail.segmentation.training`, builds the same run without
training it.

### The MTG reference configuration

[`configs/mtg.yaml`](https://github.com/eurocontrol-asu/deepcontrail/blob/main/packages/segmentation/configs/mtg.yaml)
trains the MTG model on ContrailLife, converted with `deepcontrail-contraillife`, starting from the
GOES-16 model (`training.init_from: eurocontrol-asu/deepcontrail-segmentation-goes`, revision `v0.1.0`):

| Setting | Value |
|---|---|
| Items | random 512 px crops of the 1024 px training frames (no resize: the network pixel stays 1 km); the three frames and the memory are cropped alike |
| Target | the mean of the three labellers (`mask_type: probability`); validation and test against their majority |
| Loss | BCE + soft Dice (1 + 1), on logits |
| Augmentation | flips, 90° rotations, shift-scale-rotate (p 0.7), brightness-contrast (p 0.5), blur (p 0.3), the same on every frame and the memory |
| Optimiser | AdamW, lr 1e-4, weight decay 0.05, gradient clipping 1.0 |
| Schedule | 10 epochs, 1 warm-up epoch, cosine, stepped per batch |
| Batch | 32 items (96 frames), `bf16-mixed`, gradient checkpointing (about 33 GB of GPU memory) |
| Time | about 1.5 h on one 96 GB GPU |
| Memory in training | the previous frame's label, made to look like a prediction: emptied (p 0.25), contrails dropped (p 0.2), a false copy 16–64 px away (p 0.5), widened by 0–3 px, shifted by up to 8 px, blurred and scaled |
| Checkpoint | the best validation Dice, the validation frames predicted in time order and fed the model's own previous prediction (`data.memory_validation: feed`) |

The published model was trained with seed 42; prediction uses 512 px tiles overlapping by half,
D4 test-time augmentation and the threshold 0.45 chosen on validation (`config.threshold`).

## Repository scripts (not installed with the package)

- **`scripts/train.py`**: the project's experiment workflow on top of the entry point: MLflow
  tracking (parameters, curves figure, dataset metadata, split lists, best checkpoint), then a
  threshold search on validation and evaluation on the test split, with and without D4 TTA.
  Where runs go is set once in a `.env` at the repository root (`cp .env.example .env`):
  `DEEPCONTRAIL_CHECKPOINT_ROOT` and `MLFLOW_TRACKING_URI`.

  ```bash
  uv run python packages/segmentation/scripts/train.py --data-root /path/to/dataset --run-name my-run
  ```
- **`scripts/evaluate.py`**: evaluate a checkpoint (`--checkpoint`) or an ensemble
  (`--checkpoints a.ckpt b.ckpt ...`) on validation and test, with `--tta` and `--threshold`.
- **`scripts/export_predictions.py`**: write one float32 probability map per scene of a dataset
  split, on whole scenes (tiled when larger than the model's input). A track-memory model is run
  sequence by sequence in time order, each map fed to the next frame (`--memory empty` runs it
  without its memory, for comparison).
- **`scripts/evaluate_scenes.py`**: score those maps against the dataset's labels: pooled Dice
  over a threshold sweep and its confidence interval by bootstrap over days (the days are the
  `group` of each scene in `metadata/scenes.json`, when present). On the test split, pass
  `--threshold` chosen on validation; the best-threshold line is optimistic there.
- **`scripts/export_pretrained.py`**: turn a checkpoint into a pretrained bundle, check that it
  reproduces the checkpoint exactly, and write a draft model card:

  ```bash
  uv run python packages/segmentation/scripts/export_pretrained.py \
      --checkpoint run/best.ckpt --config configs/experiment.yaml --output-dir bundle \
      --metric test_dice_tta_at_0.5=0.6974
  ```

The reference configuration is [`configs/experiment.yaml`](https://github.com/eurocontrol-asu/deepcontrail/blob/main/packages/segmentation/configs/experiment.yaml).
