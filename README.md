# Cricket Shot Classification

Cricket batting-shot classification from short video clips, using six
different deep-learning architectures. This is a from-scratch repackaging
of the original Jupyter notebook
(`notebooks/original_notebook.ipynb`) into a proper, importable, testable
Python project — with every bug found in the notebook fixed along the way
(see [Bugs fixed](#bugs-fixed-vs-the-original-notebook) below).

## Models

| Name (registry key) | Architecture | README description |
|---|---|---|
| `cnn_gru` | CNN | + GRU |
| `dcnn_gru` | Dilated CNN | + GRU |
| `vgg16_frozen4` | VGG16 (last 4 layers unfrozen) | + GRU |
| `vgg16_frozen8` | VGG16 (last 8 layers unfrozen) | + GRU |
| `lrcn` | CNN | + LSTM |
| `convlstm` | ConvLSTM2D directly on frame sequences | |

## Project layout

```
cricket_shot_classification/
├── src/cricket_shots/
│   ├── config.py         # Config dataclass: image size, classes, hyperparameters
│   ├── data.py            # frame extraction, dataset assembly, synthetic dataset for tests
│   ├── models/
│   │   ├── cnn_gru.py
│   │   ├── dcnn_gru.py
│   │   ├── vgg16_transfer.py
│   │   ├── lrcn.py
│   │   ├── convlstm.py
│   │   └── registry.py    # name -> build function + training recipe
│   ├── train.py           # generic train/evaluate/save loop
│   ├── evaluate.py        # load a saved model, evaluate, classification report
│   ├── predict.py         # run inference on a video file
│   ├── visualize.py       # plotting helpers ported from the notebook
│   └── cli.py             # `python -m cricket_shots.cli ...`
├── app.py                 # Streamlit demo (fixed version of the original app.py)
├── tests/                 # pytest suite (see "Testing" below)
├── notebooks/original_notebook.ipynb   # kept for reference / provenance
├── requirements.txt
└── pyproject.toml
```

## Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# or, as an editable package:
pip install -e ".[app,youtube,dev]"
```

## Dataset

The models expect the same layout as the Kaggle "crick-shot" dataset the
original notebook used (note the duplicated class-name sub-folder — that's
how the dataset ships, not a mistake here):

```
data/cricket_shots/<class_name>/<class_name>/<video files>.avi
```

Classes: `cover, defense, flick, hook, late_cut, lofted, pull, square_cut,
straight, sweep`.

If your data is organized as a flat `<class_name>/<video files>` instead,
that also works — `data.py` checks for the nested layout first and falls
back to the flat one.

## Usage

Train a single model:

```bash
python -m cricket_shots.cli train --model lrcn --dataset-dir data/cricket_shots
```

Train every model in the registry:

```bash
python -m cricket_shots.cli train --model all --dataset-dir data/cricket_shots
```

Evaluate a saved model:

```bash
python -m cricket_shots.cli evaluate --model-path artifacts/models/lrcn__....h5 --dataset-dir data/cricket_shots
```

Classify a single clip:

```bash
python -m cricket_shots.cli predict --model-path artifacts/models/lrcn__....h5 --video clip.mp4
```

Run the Streamlit demo:

```bash
streamlit run app.py
```

### Smoke-testing without the real dataset

Every subcommand accepts `--smoke-test`, which trains/evaluates against a
tiny in-memory synthetic dataset (random arrays with the exact shape real
data would have) instead of reading from `--dataset-dir`. This is how you
verify the whole pipeline — model building, compiling, training, saving,
reloading — works end-to-end without needing the (large,
non-redistributable) video dataset:

```bash
python -m cricket_shots.cli train --model all --smoke-test --epochs 1
```

## Testing

```bash
pip install -e ".[dev]"
pytest
```

- `tests/test_data.py` only needs OpenCV/NumPy and runs anywhere.
- `tests/test_models_build.py` and `tests/test_cli_smoke.py` build every
  model, run one training step, evaluate, and save/reload it against a
  tiny synthetic dataset. They require TensorFlow and are skipped
  automatically (via `pytest.importorskip`) if it isn't installed.

**Note on how this was validated:** the sandbox used to assemble this
project has no outbound network access, so TensorFlow could not be
installed or executed here — `tests/test_data.py` (no TF dependency) was
run and passes; the TensorFlow-dependent model tests were written and
carefully hand-reviewed against the Keras API but could not be executed in
this environment. Please run `pytest` yourself after `pip install`-ing the
requirements to get a green build in your own environment; that's exactly
what `tests/test_models_build.py` and `--smoke-test` are for.

## Known limitations / things to double check in your environment

- VGG16 models download ImageNet weights on first use, which needs
  internet access. Set the environment variable `CRICKET_VGG_WEIGHTS=none`
  to build them with random initialization instead (useful for offline
  testing; the `--smoke-test` test suite does this automatically).
- Full-size training (`IMAGE_HEIGHT=IMAGE_WIDTH=180`, `SEQUENCE_LENGTH=15`,
  all ~10 classes) is heavy, especially `dcnn_gru` (768 filters at the
  deepest block) and the VGG16 variants; a GPU is strongly recommended.
- `app.py`'s ffmpeg re-encode step requires `ffmpeg` to be on `PATH`; if
  it isn't, the app now warns and falls back to showing the un-re-encoded
  output instead of crashing.
