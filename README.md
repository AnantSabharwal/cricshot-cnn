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

## Bugs fixed vs. the original notebook

The original notebook could not run top-to-bottom as written. Fixed here:

1. **`create_cnn_gru` / `create_dcnn_gru`**: several
   `model.add(TimeDistributed(Conv2D(...))` calls were missing a closing
   parenthesis (`SyntaxError`), and `BatchNormalization`/`GRU` were used
   without being imported in that cell (`NameError`).
2. **`create_dcnn_gru`**: was missing a `TimeDistributed(Flatten())` before
   the `GRU` layer, so a 5D feature map was fed straight into a layer that
   requires 3D input. Added.
3. **VGG16 transfer-learning models**: `base_model_vgg` was built for
   single 4D images (`input_shape=(180,180,3)`) but was applied directly
   (not wrapped in `TimeDistributed`) to 5D `(batch, sequence, H, W, 3)`
   clip tensors. Fixed by wrapping the whole backbone in `TimeDistributed`
   so it runs per-frame, which is also what turns this into the "CNN
   feature extractor + RNN" architecture the README describes.
4. **Loss/label mismatch**: `CNN_GRU`/`DCNN_GRU` were compiled with
   `sparse_categorical_crossentropy` but trained against one-hot encoded
   labels. Standardized on `categorical_crossentropy` for every model,
   matching the one-hot labels the data pipeline actually produces.
5. **Broken metric bookkeeping**: several cells did
   `eval_loss, eval_acc = model_training_history` — unpacking the `History`
   object returned by `.fit()` (not a 2-tuple) instead of the tuple
   returned by `.evaluate()`. Fixed in the shared `train_model()` function.
6. **`dt.datetime.now()`** was called in cells that only ever did
   `import datetime` (not `import datetime as dt`), raising `NameError`.
7. **`predict_on_video`** referenced `original_video_width` /
   `original_video_height` without ever reading them from the video.
8. **`predict_single_action`** had a typo, `cv2.CAP_POS_FRAMES` (should be
   `cv2.CAP_PROP_POS_FRAMES`), appended to an undefined `frame_list`
   (only `frames_list` existed), and computed `cv2.resized_frame / 255`
   instead of `resized_frame / 255`.
9. **`app.py`**: called `load_model("")` with an empty path (guaranteed
   crash), used hard-coded Windows paths
   (`C:/Users/HP/Desktop/cricket_shots/`), and the ffmpeg re-encode step
   used `subprocess.call([...], shell=True)` with a list of args, which
   doesn't do what it looks like it does on most platforms. Replaced with a
   sidebar model-path input, a cross-platform temp directory, and a
   guarded, correct `subprocess.run([...])` call.
10. **YouTube test-clip downloader**: replaced `pafy` + the long-deprecated
    `youtube-dl` (both routinely break against current YouTube) with
    `yt-dlp`, and made it an optional dependency only imported when
    actually used.
11. The sketched-out "3D CNN" cell in the notebook was never completed
    (`Conv3D()` with no arguments, written inside a markdown cell so it
    never even executed) and isn't one of the six models the README
    describes, so it was intentionally left out rather than guessed at.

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
