"""Dilated CNN + GRU model.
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


def create_dcnn_gru(cfg: Config = DEFAULT_CONFIG) -> Sequential:
    model = Sequential(name="DCNN_GRU")

    model.add(
        TimeDistributed(
            Conv2D(96, (3, 3), padding="valid", activation="relu", dilation_rate=2),
            input_shape=cfg.input_shape,
        )
    )
    model.add(TimeDistributed(BatchNormalization()))
    model.add(TimeDistributed(MaxPooling2D((2, 2))))

    model.add(TimeDistributed(Conv2D(128, (3, 3), padding="valid", activation="relu", dilation_rate=2)))
    model.add(TimeDistributed(Conv2D(128, (3, 3), padding="valid", activation="relu", dilation_rate=2)))
    model.add(TimeDistributed(BatchNormalization()))
    model.add(TimeDistributed(MaxPooling2D((2, 2))))

    model.add(TimeDistributed(Conv2D(480, (3, 3), padding="valid", activation="relu", dilation_rate=2)))
    model.add(TimeDistributed(Conv2D(480, (3, 3), padding="valid", activation="relu", dilation_rate=2)))
    model.add(TimeDistributed(BatchNormalization()))
    model.add(TimeDistributed(MaxPooling2D((2, 2))))

    model.add(TimeDistributed(Conv2D(768, (3, 3), padding="valid", activation="relu", dilation_rate=2)))
    model.add(TimeDistributed(Conv2D(768, (3, 3), padding="valid", activation="relu", dilation_rate=2)))
    model.add(TimeDistributed(BatchNormalization()))
    model.add(TimeDistributed(MaxPooling2D((2, 2))))

    # Bug fix: original notebook went straight from a 5D feature map into
    # GRU(180). GRU needs (batch, time, features), so flatten each frame first.
    model.add(TimeDistributed(Flatten()))

    model.add(GRU(180))

    model.add(Dense(512, activation="relu"))
    model.add(Dense(128, activation="relu"))
    model.add(Dense(64, activation="relu"))
    model.add(Dense(cfg.num_classes, activation="softmax"))

    return model
