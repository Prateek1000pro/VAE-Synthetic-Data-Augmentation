"""CNN classifier architecture.

Faithfully reproduced from notebooks/VAE_Synthetic_Data_Augmentation.ipynb.
Shared across baseline and VAE-augmented experiments to guarantee architectural parity.
"""

from typing import Tuple, List, Optional
import tensorflow as tf
from tensorflow.keras import layers, Sequential
from config import (
    IMAGE_SHAPE,
    NUM_CLASSES,
    CNN_DROPOUT,
    CNN_OPTIMIZER,
    CNN_LOSS,
    CNN_METRICS,
)


def build_cnn(
    input_shape: Tuple[int, int, int] = IMAGE_SHAPE,
    num_classes: int = NUM_CLASSES,
    dropout_rate: float = CNN_DROPOUT,
    optimizer: str = CNN_OPTIMIZER,
    loss: str = CNN_LOSS,
    metrics: Optional[List[str]] = None,
) -> Sequential:
    """Builds and compiles the CNN classifier used in the notebook.

    Architecture (from notebook):
    - Input(shape=(28, 28, 1))
    - Conv2D(32, 3, activation='relu')
    - MaxPooling2D()
    - Conv2D(64, 3, activation='relu')
    - MaxPooling2D()
    - Flatten()
    - Dense(128, activation='relu')
    - Dropout(0.3)
    - Dense(10, activation='softmax')

    Compiled with:
    - optimizer: 'adam'
    - loss: 'sparse_categorical_crossentropy'
    - metrics: ['accuracy']
    """
    if metrics is None:
        metrics = list(CNN_METRICS)

    model = Sequential([
        layers.Input(shape=input_shape),

        layers.Conv2D(32, 3, activation="relu"),
        layers.MaxPooling2D(),

        layers.Conv2D(64, 3, activation="relu"),
        layers.MaxPooling2D(),

        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(dropout_rate),
        layers.Dense(num_classes, activation="softmax")
    ])

    model.compile(
        optimizer=optimizer,
        loss=loss,
        metrics=metrics
    )

    return model
