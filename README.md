# DeepContrail

[![PyPI](https://img.shields.io/pypi/v/deepcontrail-segmentation?label=PyPI)](https://pypi.org/project/deepcontrail-segmentation/)
[![Python](https://img.shields.io/pypi/pyversions/deepcontrail-segmentation)](https://pypi.org/project/deepcontrail-segmentation/)
[![CI](https://github.com/eurocontrol-asu/deepcontrail/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/eurocontrol-asu/deepcontrail/actions/workflows/ci.yml)
[![License: EUPL-1.2](https://img.shields.io/badge/license-EUPL--1.2-blue)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24130966.svg)](https://doi.org/10.5281/zenodo.24130966)

Open-source library for **contrail detection in satellite imagery**. It does semantic and
instance segmentation of contrails in GOES-16 imagery, and semantic segmentation of contrail
sequences in MTG-I1 FCI imagery; tracking, flight attribution and altitude estimation are planned
(see [Goal](#goal)).

This repository will host every phase of the project. **The current release ships the first two
phases: semantic and instance segmentation** of contrails in GOES-16 ABI imagery, trained and
evaluated on the OpenContrails dataset, and **semantic segmentation in MTG-I1 FCI imagery**,
trained and evaluated on the ContrailLife dataset. The later phases will be added as they are
developed.

**Status: alpha.** The API may change between minor versions. The packages support Python 3.11
to 3.13 and are tested on Linux. Training is meant for a GPU; prediction also runs on a CPU.

## Goal

Provide a clean, well-typed, and reusable library for detecting contrails in satellite imagery.
Development follows a phased roadmap:

1. **Semantic segmentation**: detect contrail pixels in GOES-16 imagery (**released in v0.1.0**)
   and in MTG-I1 FCI sequences (**released in v0.4.0**)
2. **Instance segmentation**: separate individual contrails (**released in v0.3.0**, tuned on
   GOES-16; MTG next)
3. **Tracking**: follow contrails across time steps
4. **Attribution**: assign ADS-B flight trajectories to detected contrails
5. **Altitude estimation**: infer contrail altitude from imagery

## Packages

The repository is a [uv](https://github.com/astral-sh/uv) workspace of separately installable
packages that share the `deepcontrail` namespace:

| Package | Import | Contents |
|---|---|---|
| [`deepcontrail-core`](packages/core) | `deepcontrail.core` | Torch-free foundations: the dataset format and its validation, false-colour composites, train/val/fold splits, Dice/IoU |
| [`deepcontrail-segmentation`](packages/segmentation) | `deepcontrail.segmentation` | Semantic segmentation: dataset, models, losses, training (`train`), pretrained models (`load_pretrained`, `predict`) |
| [`deepcontrail-instance`](packages/instance) | `deepcontrail.instance` | Instance segmentation: splits a segmentation map into individual contrails (Mannstein pipeline, learned scores); torch-free |
| [`deepcontrail-opencontrails`](tools/opencontrails) | `deepcontrail.opencontrails` | Converter from the OpenContrails TFRecords to the dataset format (a tool, not part of the library) |
| [`deepcontrail-contraillife`](tools/contraillife) | `deepcontrail.contraillife` | Converter from ContrailLife (MTG-I1 FCI) to the dataset format (a tool, not part of the library) |

## Results: semantic segmentation

### GOES-16 ABI

Reference model: Unet++ with a CAFormer-B36 encoder at 512 px, trained 40 epochs on the
OpenContrails `20250305` export with
[`packages/segmentation/configs/experiment.yaml`](packages/segmentation/configs/experiment.yaml).
CAFormer has no feature map at half the input resolution, which Unet++ needs: `build_model` adds a
small convolutional stem for that level (see [`packages/segmentation`](packages/segmentation)).
Its weights are on the Hugging Face Hub as
[`eurocontrol-asu/deepcontrail-segmentation-goes`](https://huggingface.co/eurocontrol-asu/deepcontrail-segmentation-goes)
(formerly `eurocontrol-asu/deepcontrail-segmentation`; the old name still works).
Global Dice on the held-out test split (1,879 scenes):

| Inference | Threshold | Test Dice |
|---|---|---|
| Single pass | 0.5 | 0.6890 |
| Single pass | tuned on validation | 0.6870 |
| D4 test-time augmentation (8×) | 0.5 | **0.6974** |
| D4 test-time augmentation (8×) | tuned on validation | 0.6937 |

GPU training is not bit-for-bit deterministic, so compare architectures over several runs (TTA,
threshold 0.5, same recipe). Before the augmentation fix of #47, when the two flips always fired
together, two Unet++ trainings scored 0.6992 and 0.6995 and four UPerNet trainings 0.6916–0.6960.
With the fix, Unet++ scored 0.6974 (the model above) and UPerNet 0.6912.

The released model scored **0.70414 private / 0.69328 public** on the hidden test set of the
Kaggle *Google Research – Identify Contrails to Reduce Global Warming* competition (TTA,
threshold 0.5). Kaggle's labels follow the older `20230419` export,
which differs from `20250305` (see [Data notes](#data-notes)).

### MTG-I1 FCI

MTG-I1 FCI, the imager of Meteosat Third Generation, scans Europe and Africa every 10 minutes. The
MTG model is Unet++ with a CAFormer-B36 encoder, started from the GOES-16 model above and fine-tuned
on [ContrailLife](https://doi.org/10.5281/zenodo.25023634) with
[`packages/segmentation/configs/mtg.yaml`](packages/segmentation/configs/mtg.yaml). It predicts
frame t of a sequence from:
- the frames t − 10 min, t and t + 10 min, aligned on frame t by a motion the model finds itself;
- its own prediction for the previous frame (a *track memory*), so it keeps following a contrail
  as it ages and fades.

Its weights are on the Hugging Face Hub as
[`eurocontrol-asu/deepcontrail-segmentation-mtg`](https://huggingface.co/eurocontrol-asu/deepcontrail-segmentation-mtg).
Global Dice on the held-out test split (1,104 frames, 23 sequences from 14 days, never used for
training or model selection), against the majority of the three labellers, frames predicted in
time order:

| Inference | Threshold | Test Dice |
|---|---|---|
| Single pass | 0.5 | 0.6596 |
| Single pass | 0.45, tuned on validation | 0.6525 |
| D4 test-time augmentation (8×) | 0.5 | 0.6657 |
| D4 test-time augmentation (8×) | 0.45, tuned on validation | **0.6576** |

Three trainings of the same recipe (seeds 42–44) scored 0.6576, 0.6623 and 0.6656 (TTA, 0.45); the
published model is the first. The instance step is not tuned for MTG yet.

## Results: instance segmentation

The instance step splits the reference model's probability map into individual contrails
([`packages/instance`](packages/instance)). On the 1,879 test scenes (probabilities with D4
test-time augmentation), scored with the COCO segmentation mAP averaged over IoU 0.25–0.75:

| Settings | Per-annotator mAP | Consensus mAP |
|---|---|---|
| Defaults + learned scores (shipped with the model) | **0.280** | 0.435 |
| Consensus settings (`InstancePipelineConfig.consensus()`) | 0.252 | **0.446** |

"Per-annotator" scores the detections against each annotator's contrails; "consensus" scores each
scene once against the contrails drawn by most annotators. The full table, the metric and the
limits are in the [package README](packages/instance#evaluation).

## Installation

The packages are on PyPI; installing one installs `deepcontrail-core` too, and `deepcontrail`
installs the whole library:

```bash
pip install deepcontrail                            # the whole library (all but the converters)
pip install deepcontrail-segmentation               # semantic segmentation, pretrained models
pip install "deepcontrail-segmentation[mlflow]"     # + the optional MLflow logger
pip install "deepcontrail-instance[map,scores]"     # instance segmentation
pip install deepcontrail-opencontrails              # the OpenContrails converter (TensorFlow)
pip install deepcontrail-contraillife               # the ContrailLife converter (MTG-I1 FCI)
```

For development, clone the repository and let [uv](https://docs.astral.sh/uv/) install the
workspace:

```bash
git clone https://github.com/eurocontrol-asu/deepcontrail.git
cd deepcontrail
uv sync                    # the library, the dev tools and the training scripts' dependencies
uv sync --group convert    # + the OpenContrails converter (TensorFlow)
```

## Quickstart

### Predict with the pretrained model

Five sample scenes are published in the Hugging Face dataset
[`eurocontrol-asu/deepcontrail-samples`](https://huggingface.co/datasets/eurocontrol-asu/deepcontrail-samples)
(OpenContrails test scenes in the dataset format; 111 MB with the MTG sequence below), so this
runs in a minute after `pip install deepcontrail-segmentation`:

```python
import numpy as np
from huggingface_hub import snapshot_download
from deepcontrail.core import false_color_from_spectral, read_band_manifest
from deepcontrail.segmentation import load_pretrained, predict

root = snapshot_download("eurocontrol-asu/deepcontrail-samples", repo_type="dataset")
model = load_pretrained("eurocontrol-asu/deepcontrail-segmentation-goes", revision="v0.1.0")
bands = np.load(f"{root}/spectral_bands/test/1801360214472457069.npy")
composite = false_color_from_spectral(bands, model.config.false_color, read_band_manifest(root))
probabilities = predict(model, composite, tta=model.config.tta)  # (256, 256), float32 in [0, 1]
mask = probabilities > model.config.threshold
```

With your own data, `root` is any dataset in the DeepContrail format (see [Data](#data)).
`load_pretrained` also takes a local folder. The
[model card](https://huggingface.co/eurocontrol-asu/deepcontrail-segmentation-goes) describes the
training, the scores and the limits.

### Predict an MTG-I1 FCI sequence

The same dataset holds a short MTG sequence (4 frames, 10 minutes apart, in `mtg/`). The MTG model
predicts a whole sequence in time order, each frame from its neighbours and from its own
prediction for the previous frame:

```python
import numpy as np
from huggingface_hub import snapshot_download
from deepcontrail.core import false_color_from_spectral, read_band_manifest
from deepcontrail.segmentation import load_pretrained, predict_sequence

root = snapshot_download("eurocontrol-asu/deepcontrail-samples", repo_type="dataset") + "/mtg"
model = load_pretrained("eurocontrol-asu/deepcontrail-segmentation-mtg", revision="v0.1.0")
manifest = read_band_manifest(root)
ids = open(f"{root}/splits_test.txt").read().split()  # one sequence, in time order
composites = [
    false_color_from_spectral(
        np.load(f"{root}/spectral_bands/test/{i}.npy"), model.config.false_color, manifest
    )
    for i in ids
]
for frame_id, probabilities in zip(ids, predict_sequence(model, composites)):
    mask = probabilities > model.config.threshold  # (1024, 1024)
```

The model runs on the CPU unless you pass `device="cuda"` to `load_pretrained`. With test-time
augmentation (the default), a 1024 px frame takes about 4 s on a recent GPU (about 4 GB of GPU
memory) and about 5 minutes on 8 CPU threads; `predict_sequence(model, composites, tta=False)` is 8
times faster, for a test Dice of 0.6525 instead of 0.6576.

Give the frames of one sequence in time order, 10 minutes apart: the prediction for frame t waits
for frame t + 10 min. A 20-minute cadence costs about 0.008 Dice and 10% of missing frames about
0.002 (validation); after a gap of more than 60–90 minutes, start a new sequence. The
[input contract](packages/segmentation#temporal-and-track-memory-models) and the
[model card](https://huggingface.co/eurocontrol-asu/deepcontrail-segmentation-mtg) give the
details; the data the model expects is described under [MTG-I1 FCI data](#mtg-i1-fci-data-contraillife).

### Separate the contrails

The GOES-16 model bundle also holds the instance step tuned for that model (the MTG model has none
yet). Continuing from the GOES-16 example above, after `pip install "deepcontrail-instance[map]"`:

```python
from deepcontrail.instance import load_instance_step, to_coco_results

step = load_instance_step(model.directory, tta=model.config.tta)
contrails, scores = step(probabilities)  # one boolean (256, 256) mask and one score per contrail
results = to_coco_results(contrails, scores, image_id="1801360214472457069")  # JSON-ready
```

### Train

```bash
uv run deepcontrail-train packages/segmentation/configs/experiment.yaml \
    --data-root /path/to/dataset --output-dir runs        # csv logger by default
```

or from Python: `deepcontrail.segmentation.train("experiment.yaml", output_dir="runs")`.
Lightning's `Trainer` does the training; each run writes its checkpoints, metrics and the exact
train/validation records to `runs/<run-name>/`.

The repository's experiment script adds MLflow tracking, test evaluation and test-time
augmentation; see [`packages/segmentation`](packages/segmentation).

## Data

The library reads one on-disk **dataset format** and nothing else: spectral arrays, label
masks and two small metadata files describing the bands and the dataset. Any data converted to
it works, from any sensor; the format and its validation are described in
[`packages/core`](packages/core). For the OpenContrails dataset the converter does it:

```bash
uv run deepcontrail-convert-opencontrails \
    --tfrecord-dir /path/to/20250305/tfrecords --output-dir /path/to/dataset
uv run deepcontrail-validate /path/to/dataset --deep
```

The raw TFRecords are published by Google Research on the
[OpenContrails page](https://sites.research.google/gr/contrails/public-datasets/), under the
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) licence. They are in the public Google
Cloud Storage bucket `goes_contrails_dataset`; download the `20250305` export with the [Google Cloud CLI](https://cloud.google.com/sdk/docs/install):

```bash
gcloud storage cp -r gs://goes_contrails_dataset/20250305 .
```

### MTG-I1 FCI data (ContrailLife)

[ContrailLife](https://doi.org/10.5281/zenodo.25023634) holds 120 sequences of MTG-I1 FCI frames,
10 minutes apart (5,719 frames from November 2024 to September 2025, about 1,000 × 1,000 km
each), every frame drawn by three labellers; its labels are under the CC BY 4.0 licence. The
record publishes the labels and the code that rebuilds the frames from the FCI Level-1c data of
the [EUMETSAT Data Store](https://data.eumetsat.int/) (a free account; see its "Getting the
frames"). Build the frames with that code, then convert them with their labels:

```bash
uv run --package deepcontrail-contraillife deepcontrail-convert-contraillife \
    --record /path/to/contraillife --frames /path/to/contraillife/frames \
    --output-dir /path/to/mtg_dataset
uv run deepcontrail-validate /path/to/mtg_dataset --deep
```

The converter keeps the whole-day split the MTG model was trained, selected and tested on (the
validation frames stay in `train/` and are listed in `splits_val.txt`). The model trains on the
mean of the three labellers (`probability_masks`) and is scored against their majority
(`semantic_masks`, pixels drawn by at least two).

**The data the model expects.** Frames on a ~1 km grid (UTM, bilinear resampling of the FCI
channels, as satpy's `ash_22_12_1` composite), float32, NaN where there is no data, at least
512 × 512 px (larger frames are predicted in overlapping 512 px tiles), with these channels:

| Band key | Quantity | Native resolution | In the composite |
|---|---|---|---|
| `ir_105` | 10.5 µm brightness temperature (K) | 1 km (HRFI) | B = `ir_105` on [243, 303] K |
| `ir_87` | 8.7 µm brightness temperature (K) | 2 km (FDHSI) | G = `ir_105` − `ir_87` on [−4, 5] K |
| `ir_123_minus_ir_105` | 12.3 µm − 10.5 µm (K) | 2 km (FDHSI) | R on [−4, 2] K |

The composite is the standard ash RGB, the same as for GOES-16; NaN pixels become black, as in
the labelling tool. The scores above hold for frames built with ContrailLife's code, which renders
exactly what the model was trained on; frames from another pipeline must match this table.

**New dates.** ContrailLife's code builds any FCI slot, not only the dataset's: write a CSV with
the columns `frame_id`, `sequence`, `time_utc`, `utm_zone` and `frame_band` (one row per frame,
10 minutes apart; zone and band as in ContrailLife's "Geographic coordinates"), run its
`download_raw.py` and `build_frames.py` on it, then make the composites of the built frames
(`pip install deepcontrail-contraillife`) and predict them as in the
[quickstart](#predict-an-mtg-i1-fci-sequence):

```python
from deepcontrail.contraillife.bands import band_manifest
from deepcontrail.contraillife.frames import read_frame
from deepcontrail.core import BandManifest, false_color_from_spectral

manifest = BandManifest.model_validate(band_manifest())  # the bands of a built frame
composites = [
    false_color_from_spectral(read_frame(path), model.config.false_color, manifest)
    for path in paths  # the built frames of one sequence, in time order
]
maps = list(predict_sequence(model, composites))
```

### Data notes

- **Ash RGB recipe.** The models use the standard ash RGB: R = B15 − B14 on [−4, 2] K,
  G = B14 − B11 on [−4, 5] K, B = B14 on [243, 303] K (GOES-16 ABI bands). In the OpenContrails
  TFRecords `data_10um` is ABI band **13**; band 11 is the `cloud_top` key. A green channel built
  from `data_10um` is not the standard recipe and scored 0.009–0.018 Dice lower.
- **Pixel shift.** In the `20230419` export the masks follow the Kaggle convention, half a pixel
  down-right of the images (`pixel_shift: 0.5`); in `20250305` they are aligned
  (`pixel_shift: 0.0`). Each converted dataset records its value in
  `metadata/dataset_info.json`. On Kaggle data, keep the 0.5 shift even with a `20250305` model.
- **The exports differ beyond the shift.** After alignment the `20250305` masks overlap the
  `20230419`/Kaggle ones at an IoU of about 0.78, so scores on the two are not directly comparable.

## Development

```bash
uv run ruff check .
uv run ruff format --check .
uv run pyright
uv run pytest
```

All four must be green before opening a pull request. CI also tests each package in an
environment with only that package installed.

## Contributing

Contributions are welcome: see [CONTRIBUTING.md](CONTRIBUTING.md) and the
[Code of Conduct](CODE_OF_CONDUCT.md). Report security problems privately, as described in
[SECURITY.md](SECURITY.md). Changes are listed in [CHANGELOG.md](CHANGELOG.md).

## Use of AI tools

DeepContrail was developed with the help of [Claude Code](https://claude.com/claude-code), an AI
coding assistant by Anthropic, used for writing code, tests and documentation and for reviewing
them. The maintainers directed the design and the work, and reviewed, tested and merged
every change through pull requests; they are responsible for its content. The experiments and
the reported results come from training and evaluation runs, not from the assistant.

## Citing

If you use DeepContrail, please cite it
([doi:10.5281/zenodo.24130966](https://doi.org/10.5281/zenodo.24130966), all versions); GitHub's
"Cite this repository" button gives the reference from [CITATION.cff](CITATION.cff). If you use
the GOES-16 model or the OpenContrails data, please also cite the dataset:

```bibtex
@article{Ng2024ContrailDO,
  title={Contrail Detection on GOES-16 ABI With the OpenContrails Dataset},
  author={Joe Yue-Hei Ng and Kevin McCloskey and Jian Cui and Vincent R. Meijer and Erica Brand and Aaron Sarna and Nita Goyal and Christopher Van Arsdale and Scott Geraedts},
  journal={IEEE Transactions on Geoscience and Remote Sensing},
  year={2024},
  volume={62},
  pages={1-14}
}
```

If you use the MTG model or the ContrailLife data, please cite ContrailLife
([doi:10.5281/zenodo.25023634](https://doi.org/10.5281/zenodo.25023634), all versions; the entry
below is version 1.0.0, the one the MTG model was trained on):

```bibtex
@dataset{ContrailLife_v1,
  author    = {Ballerini, Franck and Jarry, Gabriel and Very, Philippe and Heffar, Amine and Dalmau, Ramon and de Buyl, Pierre},
  title     = {ContrailLife: Frame-by-frame contrail annotations and tracks in Meteosat Third Generation imagery},
  publisher = {Zenodo},
  version   = {1.0.0},
  year      = {2026},
  doi       = {10.5281/zenodo.25023635}
}
```

DeepContrail continues an earlier study of contrail segmentation on GOES-16 by the same unit:

```bibtex
@inproceedings{jarry2024deep,
  author    = {Jarry, Gabriel and Very, Philippe and Heffar, Amine and Tordjman-Levavasseur, Valentin},
  title     = {Deep Semantic Contrails Segmentation of {GOES-16} Satellite Images: A Hyperparameter Exploration},
  booktitle = {Proceedings of the SESAR Innovation Days},
  year      = {2024},
  url       = {https://sesar.eu/sites/default/files/documents/sid/2024/papers/SIDs_2024_paper_028%20final.pdf}
}
```

## Acknowledgements

The models are trained on the [OpenContrails](https://sites.research.google/gr/contrails/public-datasets/)
dataset by Google Research and on ContrailLife. GOES-16 imagery is courtesy of NOAA; the MTG-I1
FCI data come from EUMETSAT (the MTG samples contain modified EUMETSAT Meteosat data 2026). The
segmentation models build on [segmentation-models-pytorch](https://github.com/qubvel-org/segmentation_models.pytorch),
[timm](https://github.com/huggingface/pytorch-image-models) and
[PyTorch Lightning](https://github.com/Lightning-AI/pytorch-lightning). The instance package's
references are listed in [`packages/instance`](packages/instance#references-and-acknowledgements).
DeepContrail continues the contrail segmentation study of Jarry, Very, Heffar and
Tordjman-Levavasseur ([SESAR Innovation Days 2024](https://sesar.eu/sites/default/files/documents/sid/2024/papers/SIDs_2024_paper_028%20final.pdf); see [Citing](#citing)).

DeepContrail was initiated within the EUROCONTROL Aviation Sustainability Unit, led by Philippe
Very. We thank Gabriel Jarry, Valentin Tordjman-Levavasseur, Philippe Very and Ana-Maria Pelin for
their earlier work on contrail segmentation. We also thank Marylin Bastin (Head of the EUROCONTROL
Aviation Sustainability Unit), Robin Deransy (Senior Team Leader, Environmental Modelling &
Assessments Service) and Ramon Dalmau for their support.

## Contact

DeepContrail is developed by the EUROCONTROL Aviation Sustainability Unit. Use
[GitHub issues](https://github.com/eurocontrol-asu/deepcontrail/issues) for bugs and questions, or
email [github-asu@eurocontrol.int](mailto:github-asu@eurocontrol.int).

## License

The code is licensed under the [European Union Public Licence v1.2 (EUPL-1.2)](LICENSE). The
pretrained weights are released under the Apache License 2.0; see their model cards
([GOES-16](https://huggingface.co/eurocontrol-asu/deepcontrail-segmentation-goes),
[MTG-I1 FCI](https://huggingface.co/eurocontrol-asu/deepcontrail-segmentation-mtg)).
