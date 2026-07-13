"""Build + train-one-step + evaluate + save/reload every model in the
registry against a tiny synthetic dataset.
"""
import os

import numpy as np
import pytest

tf = pytest.importorskip("tensorflow")

from cricket_shots.data import make_synthetic_dataset, train_test_split_dataset  # noqa: E402
from cricket_shots.models.registry import MODEL_REGISTRY, build_model, resolve_optimizer  # noqa: E402

# Skip the ImageNet weights download for the VGG16 models; irrelevant to
# whether the architecture itself is wired up correctly.
os.environ.setdefault("CRICKET_VGG_WEIGHTS", "none")


@pytest.mark.parametrize("model_name", list(MODEL_REGISTRY.keys()))
def test_model_builds_and_predicts(model_name, tiny_cfg):
    model = build_model(model_name, tiny_cfg)
    spec = MODEL_REGISTRY[model_name]
    model.compile(loss=spec.loss, optimizer=resolve_optimizer(spec), metrics=["accuracy"])

    features, labels = make_synthetic_dataset(tiny_cfg, videos_per_class=1)
    one_hot_labels = np.zeros((len(labels), tiny_cfg.num_classes), dtype="float32")
    one_hot_labels[np.arange(len(labels)), labels] = 1.0

    predictions = model.predict(features, verbose=0)
    assert predictions.shape == (features.shape[0], tiny_cfg.num_classes)
    # softmax outputs should each sum to ~1
    np.testing.assert_allclose(predictions.sum(axis=1), 1.0, atol=1e-4)


@pytest.mark.parametrize("model_name", list(MODEL_REGISTRY.keys()))
def test_model_trains_evaluates_and_round_trips(model_name, tiny_cfg, tmp_path):
    from cricket_shots.train import train_model

    features, labels = make_synthetic_dataset(tiny_cfg, videos_per_class=3)
    f_train, f_test, l_train, l_test = train_test_split_dataset(features, labels, tiny_cfg)

    cfg = tiny_cfg
    cfg.models_dir = str(tmp_path)
    cfg.artifacts_dir = str(tmp_path)
    cfg.logs_dir = str(tmp_path)

    result = train_model(
        model_name,
        f_train,
        l_train,
        f_test,
        l_test,
        cfg=cfg,
        epochs=1,
        batch_size=2,
        validation_split=0.34,  # small train set -> keep a validation batch available
    )

    assert os.path.exists(result.model_path)
    assert np.isfinite(result.eval_loss)
    assert 0.0 <= result.eval_accuracy <= 1.0

    # round-trip: the saved model should reload and still predict correctly-shaped output
    from cricket_shots.evaluate import load_model

    reloaded = load_model(result.model_path)
    preds = reloaded.predict(f_test, verbose=0)
    assert preds.shape == (f_test.shape[0], tiny_cfg.num_classes)
