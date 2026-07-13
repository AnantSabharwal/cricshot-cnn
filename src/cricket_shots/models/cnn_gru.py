"""CNN + GRU model.
"""
from __future__ import annotations

from tensorflow.keras.layers import (
    BatchNormalization,
    Conv2D,
    Dense,
    Flatten,
    GRU,
    MaxPooling2D,
    TimeDistributed,
)
from tensorflow.keras.models import Sequential

from ..config import Config, DEFAULT_CONFIG


def create_cnn_gru(cfg: Config = DEFAULT_CONFIG) -> Sequential:
    model = Sequential(name="CNN_GRU")

    model.add(
        TimeDistributed(
            Conv2D(64, (3, 3), padding="same", activation="relu"),
            input_shape=cfg.input_shape,
        )
    )
    model.add(TimeDistributed(BatchNormalization()))
    model.add(TimeDistributed(MaxPooling2D((2, 2))))

    model.add(TimeDistributed(Conv2D(128, (3, 3), padding="same", activation="relu")))
    model.add(TimeDistributed(Conv2D(128, (3, 3), padding="same", activation="relu")))
    model.add(TimeDistributed(BatchNormalization()))
    model.add(TimeDistributed(MaxPooling2D((2, 2))))

    model.add(TimeDistributed(Conv2D(256, (3, 3), padding="same", activation="relu")))
    model.add(TimeDistributed(Conv2D(256, (3, 3), padding="same", activation="relu")))
    model.add(TimeDistributed(BatchNormalization()))
    model.add(TimeDistributed(MaxPooling2D((2, 2))))

    model.add(TimeDistributed(Conv2D(384, (3, 3), padding="same", activation="relu")))
    model.add(TimeDistributed(Conv2D(384, (3, 3), padding="same", activation="relu")))
    model.add(TimeDistributed(BatchNormalization()))
    model.add(TimeDistributed(MaxPooling2D((2, 2))))

    model.add(TimeDistributed(Conv2D(480, (3, 3), padding="same", activation="relu")))
    model.add(TimeDistributed(Conv2D(480, (3, 3), padding="same", activation="relu")))
    model.add(TimeDistributed(BatchNormalization()))
    model.add(TimeDistributed(MaxPooling2D((2, 2))))
    model.add(TimeDistributed(Flatten()))

    model.add(GRU(180))

    model.add(Dense(512, activation="relu"))
    model.add(Dense(128, activation="relu"))
    model.add(Dense(64, activation="relu"))
    model.add(Dense(cfg.num_classes, activation="softmax"))

    return model
