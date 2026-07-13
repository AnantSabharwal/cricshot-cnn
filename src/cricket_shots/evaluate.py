"""Evaluation helpers"""
from __future__ import annotations

from typing import Tuple

import numpy as np


def load_model(model_path: str):
    from tensorflow.keras.models import load_model as _load_model

    return _load_model(model_path)


def evaluate_model(model, features_test: np.ndarray, labels_test: np.ndarray) -> Tuple[float, float]:
    loss, accuracy = model.evaluate(features_test, labels_test)
    return loss, accuracy


def classification_report(model, features_test: np.ndarray, labels_test: np.ndarray, classes):
    from sklearn.metrics import classification_report as sk_report

    probabilities = model.predict(features_test)
    y_pred = np.argmax(probabilities, axis=1)
    y_true = np.argmax(labels_test, axis=1)
    # Explicit `labels` so this doesn't blow up if a small/synthetic test
    # split happens to be missing one of the classes.
    return sk_report(y_true, y_pred, labels=list(range(len(classes))), target_names=classes)
