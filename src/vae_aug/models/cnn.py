"""Shared CNN classifier architecture matching the original research baseline."""

from __future__ import annotations

from typing import List, Optional, Tuple
from tensorflow.keras import layers, Sequential, callbacks


def build_cnn(
    input_shape: Tuple[int, int, int] = (28, 28, 1),
    num_classes: int = 10,
    dropout_rate: float = 0.3,
    optimizer: str = "adam",
    loss: str = "sparse_categorical_crossentropy",
    metrics: Optional[List[str]] = None,
) -> Sequential:
    model = Sequential(
        [
            layers.Input(shape=input_shape),
            layers.Conv2D(32, 3, activation="relu"),
            layers.MaxPooling2D(),
            layers.Conv2D(64, 3, activation="relu"),
            layers.MaxPooling2D(),
            layers.Flatten(),
            layers.Dense(128, activation="relu", name="feature_embedding"),
            layers.Dropout(dropout_rate),
            layers.Dense(num_classes, activation="softmax", name="classifier_head"),
        ],
        name="mnist_cnn",
    )
    model.compile(optimizer=optimizer, loss=loss, metrics=metrics or ["accuracy"])
    return model


def build_best_val_callbacks(monitor: str = "val_loss", patience: int = 3) -> list:
    """Returns validation checkpoint/early-stopping callbacks that restore best weights."""
    return [
        callbacks.EarlyStopping(
            monitor=monitor,
            patience=patience,
            restore_best_weights=True,
        )
    ]
