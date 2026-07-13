"""Single place that knows about every model architecture, and the
training recipe (optimizer/loss/epochs) the notebook used for it.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict

from ..config import Config, DEFAULT_CONFIG
from .cnn_gru import create_cnn_gru
from .convlstm import create_convlstm_model
from .dcnn_gru import create_dcnn_gru
from .lrcn import create_lrcn_model
from .vgg16_transfer import create_vgg16_frozen4, create_vgg16_frozen8

BuildFn = Callable[[Config], "tf.keras.Model"]  # noqa: F821 (tf imported lazily by callers)


@dataclass(frozen=True)
class ModelSpec:
    name: str
    build_fn: BuildFn
    loss: str = "categorical_crossentropy"
    optimizer: str = "adam"
    epochs: int = 30
    batch_size: int = 4


def _vgg16_weights_mode() -> str:
    """Allow tests / offline environments to skip the ImageNet weights
    download (which requires internet access) by setting
    CRICKET_VGG_WEIGHTS=none. Defaults to the notebook's original
    behaviour of pretrained ImageNet weights."""
    import os

    mode = os.environ.get("CRICKET_VGG_WEIGHTS", "imagenet")
    return None if mode.lower() in ("none", "null", "") else mode


def _build_vgg16_frozen4(cfg: Config):
    model, _base = create_vgg16_frozen4(cfg, weights=_vgg16_weights_mode())
    return model


def _build_vgg16_frozen8(cfg: Config):
    model, _base = create_vgg16_frozen8(cfg, weights=_vgg16_weights_mode())
    return model


def _sgd_optimizer():
    from tensorflow.keras.optimizers import SGD

    return SGD(learning_rate=0.0001, momentum=0.9)


MODEL_REGISTRY: Dict[str, ModelSpec] = {
    "cnn_gru": ModelSpec(
        name="cnn_gru",
        build_fn=create_cnn_gru,
        optimizer="sgd_notebook",  # resolved specially, see train.py
        epochs=70,
    ),
    "dcnn_gru": ModelSpec(
        name="dcnn_gru",
        build_fn=create_dcnn_gru,
        optimizer="sgd_notebook",
        epochs=70,
    ),
    "vgg16_frozen4": ModelSpec(
        name="vgg16_frozen4",
        build_fn=_build_vgg16_frozen4,
        optimizer="adam",
        epochs=30,
    ),
    "vgg16_frozen8": ModelSpec(
        name="vgg16_frozen8",
        build_fn=_build_vgg16_frozen8,
        optimizer="adam",
        epochs=70,
    ),
    "lrcn": ModelSpec(
        name="lrcn",
        build_fn=create_lrcn_model,
        optimizer="adam",
        epochs=30,
    ),
    "convlstm": ModelSpec(
        name="convlstm",
        build_fn=create_convlstm_model,
        optimizer="adam",
        epochs=20,
    ),
}


def list_models():
    return list(MODEL_REGISTRY.keys())


def build_model(name: str, cfg: Config = DEFAULT_CONFIG):
    if name not in MODEL_REGISTRY:
        raise KeyError(f"Unknown model '{name}'. Available: {list_models()}")
    return MODEL_REGISTRY[name].build_fn(cfg)


def resolve_optimizer(spec: ModelSpec):
    if spec.optimizer == "sgd_notebook":
        return _sgd_optimizer()
    return spec.optimizer
