"""VGG16 transfer-learning model (the "frozen 4 layers" / "frozen 8 layers"
variants from the README).
"""
from __future__ import annotations

from typing import Tuple

from tensorflow.keras import Input
from tensorflow.keras.applications.vgg16 import VGG16
from tensorflow.keras.layers import Dense, Flatten, GRU, TimeDistributed
from tensorflow.keras.models import Model, Sequential

from ..config import Config, DEFAULT_CONFIG


def build_vgg16_backbone(cfg: Config = DEFAULT_CONFIG, weights: str = "imagenet"):
    """Build the (single-frame) VGG16 feature extractor."""
    return VGG16(
        input_shape=(cfg.image_height, cfg.image_width, 3),
        weights=weights,
        include_top=False,
    )


def _freeze_all_but_last_n(base_model, unfreeze_last_n: int) -> None:
    base_model.trainable = False
    if unfreeze_last_n > 0:
        for layer in base_model.layers[-unfreeze_last_n:]:
            layer.trainable = True


def create_vgg16_model(
    cfg: Config = DEFAULT_CONFIG,
    unfreeze_last_n: int = 4,
    weights: str = "imagenet",
) -> Tuple[Sequential, Model]:
    """Build a VGG16 + GRU sequence classifier.

    Returns ``(model, base_model)`` -- the base model is returned too since
    later code (e.g. progressively unfreezing more layers) may want direct
    access to it, matching how the notebook kept ``base_model_vgg`` around.
    """
    base_model = build_vgg16_backbone(cfg, weights=weights)
    _freeze_all_but_last_n(base_model, unfreeze_last_n)

    model = Sequential(name=f"VGG16_unfreeze_last_{unfreeze_last_n}")
    model.add(Input(shape=cfg.input_shape))
    # Bug fix: apply the VGG16 backbone per-frame via TimeDistributed instead
    # of feeding a 5D clip tensor straight into a model built for 4D images.
    model.add(TimeDistributed(base_model))
    model.add(TimeDistributed(Flatten()))
    model.add(GRU(128))
    model.add(Dense(512, activation="relu"))
    model.add(Dense(128, activation="relu"))
    model.add(Dense(64, activation="relu"))
    model.add(Dense(cfg.num_classes, activation="softmax"))

    return model, base_model


def create_vgg16_frozen4(cfg: Config = DEFAULT_CONFIG, weights: str = "imagenet"):
    """VGG16 (4 layers) variant from the README."""
    return create_vgg16_model(cfg, unfreeze_last_n=4, weights=weights)


def create_vgg16_frozen8(cfg: Config = DEFAULT_CONFIG, weights: str = "imagenet"):
    """VGG16 (8 layers) variant from the README."""
    return create_vgg16_model(cfg, unfreeze_last_n=8, weights=weights)
