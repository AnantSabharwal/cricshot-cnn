"""Generic training entry point
"""
from __future__ import annotations

import datetime
import os
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from .config import Config, DEFAULT_CONFIG
from .models.registry import MODEL_REGISTRY, build_model, resolve_optimizer


@dataclass
class TrainResult:
    model: "tf.keras.Model"  # noqa: F821
    history: "tf.keras.callbacks.History"  # noqa: F821
    eval_loss: float
    eval_accuracy: float
    model_path: str


def train_model(
    model_name: str,
    features_train: np.ndarray,
    labels_train: np.ndarray,
    features_test: np.ndarray,
    labels_test: np.ndarray,
    cfg: Config = DEFAULT_CONFIG,
    epochs: Optional[int] = None,
    batch_size: Optional[int] = None,
    validation_split: Optional[float] = None,
) -> TrainResult:
    """Build, compile, train, evaluate and save a single model by name."""
    from tensorflow.keras.callbacks import EarlyStopping

    spec = MODEL_REGISTRY[model_name]
    cfg.ensure_dirs()

    model = build_model(model_name, cfg)
    optimizer = resolve_optimizer(spec)
    model.compile(loss=spec.loss, optimizer=optimizer, metrics=["accuracy"])

    early_stopping_callback = EarlyStopping(
        monitor="val_loss",
        patience=cfg.early_stopping_patience,
        mode="min",
        restore_best_weights=True,
    )

    history = model.fit(
        x=features_train,
        y=labels_train,
        epochs=epochs or spec.epochs,
        batch_size=batch_size or spec.batch_size,
        shuffle=True,
        validation_split=validation_split if validation_split is not None else cfg.validation_split,
        callbacks=[early_stopping_callback],
    )

    eval_loss, eval_accuracy = model.evaluate(features_test, labels_test)

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    model_filename = f"{model_name}__{timestamp}__loss_{eval_loss:.4f}__acc_{eval_accuracy:.4f}.h5"
    model_path = os.path.join(cfg.models_dir, model_filename)
    model.save(model_path)

    return TrainResult(
        model=model,
        history=history,
        eval_loss=eval_loss,
        eval_accuracy=eval_accuracy,
        model_path=model_path,
    )
