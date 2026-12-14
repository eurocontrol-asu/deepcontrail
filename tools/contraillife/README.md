# deepcontrail-contraillife

Converts [ContrailLife](https://doi.org/10.5281/zenodo.25023634), 120 labelled sequences of MTG-I1
FCI frames 10 minutes apart, into the
[DeepContrail dataset format](https://github.com/eurocontrol-asu/deepcontrail/tree/main/packages/core).
It is one producer of that format, not part of the library.

ContrailLife publishes the labels (under the
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) licence) and the code that builds the
frames from the FCI Level-1c data of the [EUMETSAT Data Store](https://data.eumetsat.int/), which
anyone can download free of charge with an account. Download the record, build the frames with
its `code.zip` (its README, "Getting the frames"), then convert them with their labels. If you use
it, cite ContrailLife (doi:10.5281/zenodo.25023634).

```bash
pip install deepcontrail-contraillife   # installs netCDF4 and deepcontrail-core
deepcontrail-convert-contraillife --record /path/to/contraillife \
    --frames /path/to/contraillife/frames --output-dir /path/to/dataset
deepcontrail-validate /path/to/dataset --deep
```

- `--record` is the record folder: `frames.csv` and the labeller masks, `annotator_masks.tar` or
  its extracted `annotator_masks/` folder.
- `--frames` holds the built frames, `<frame_id>.nc`, or `<frame_id>/<frame_id>.nc` as in the
  record's `reference_frames.zip`. Frames listed in `frames.csv` but not built are skipped and
  counted, so the 10 reference frames alone already make a small dataset.
- The split is by whole days, the one the MTG model of DeepContrail was trained, selected and
  tested on (shipped with the package; `--split` takes another file of the same form): training
  and validation frames go to `train/`, the validation frames are listed in `splits_val.txt`, test
  frames go to `test/`.
- `spectral_bands/<id>.npy` holds the frame's three channels as published, float32 in kelvin with
  NaN where there is no data: `ir_105`, `ir_87` and `ir_123_minus_ir_105` (see `bands.json`).
  `deepcontrail.contraillife.bands.FALSE_COLOR` is the standard ash composite on these keys.
- Labels: `annotator_masks` (the three labellers, L1 L2 L3), `probability_masks` (their mean) and
  `semantic_masks` (their majority, pixels drawn by at least two). The labels are used as
  published, with no shift (`recommended_pixel_shift` 0).
- `metadata/neighbours.json` links each frame to the previous and next converted frame of its
  sequence; `metadata/scenes.json` gives each frame its split, sequence, day and time.
- Conversion resumes: frames already converted are skipped (`--overwrite` rewrites them).

`deepcontrail.contraillife.frames.read_frame(path)` reads one built frame as a `(H, W, 3)` array
in the same channel order, for example a frame built for a date that is not in the dataset. To
predict it with the MTG model (`pip install deepcontrail-segmentation`), make its composite with
the bands of `band_manifest()`:

```python
from deepcontrail.contraillife.bands import band_manifest
from deepcontrail.contraillife.frames import read_frame
from deepcontrail.core import BandManifest, false_color_from_spectral
from deepcontrail.segmentation import load_pretrained, predict_sequence

model = load_pretrained("eurocontrol-asu/deepcontrail-segmentation-mtg", revision="v0.1.0")
manifest = BandManifest.model_validate(band_manifest())
composites = [
    false_color_from_spectral(read_frame(path), model.config.false_color, manifest)
    for path in paths  # the built frames of one sequence, in time order
]
maps = list(predict_sequence(model, composites))
```
