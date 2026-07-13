"""ConvLSTM2D model"""
from __future__ import annotations

from tensorflow.keras.layers import ConvLSTM2D, Dense, Dropout, Flatten, MaxPooling3D, TimeDistributed
from tensorflow.keras.models import Sequential

from ..config import Config, DEFAULT_CONFIG


def create_convlstm_model(cfg: Config = DEFAULT_CONFIG) -> Sequential:
    model = Sequential(name="ConvLSTM")

    model.add(
        ConvLSTM2D(
            filters=4,
            kernel_size=(3, 3),
            activation="tanh",
            data_format="channels_last",
            recurrent_dropout=0.2,
            return_sequences=True,
            input_shape=cfg.input_shape,
        )
    )
    model.add(MaxPooling3D(pool_size=(1, 2, 2), padding="same", data_format="channels_last"))
    model.add(TimeDistributed(Dropout(0.2)))

    model.add(
        ConvLSTM2D(
            filters=8,
            kernel_size=(3, 3),
            activation="tanh",
            data_format="channels_last",
            recurrent_dropout=0.2,
            return_sequences=True,
        )
    )
    model.add(MaxPooling3D(pool_size=(1, 2, 2), padding="same", data_format="channels_last"))
    model.add(TimeDistributed(Dropout(0.2)))

    model.add(
        ConvLSTM2D(
            filters=14,
            kernel_size=(3, 3),
            activation="tanh",
            data_format="channels_last",
            recurrent_dropout=0.2,
            return_sequences=True,
        )
    )
    model.add(MaxPooling3D(pool_size=(1, 2, 2), padding="same", data_format="channels_last"))
    model.add(TimeDistributed(Dropout(0.2)))

    model.add(
        ConvLSTM2D(
            filters=16,
            kernel_size=(3, 3),
            activation="tanh",
            data_format="channels_last",
            recurrent_dropout=0.2,
            return_sequences=True,
        )
    )
    model.add(MaxPooling3D(pool_size=(1, 2, 2), padding="same", data_format="channels_last"))
    model.add(TimeDistributed(Dropout(0.2)))

    model.add(Flatten())
    model.add(Dense(cfg.num_classes, activation="softmax"))

    return model
