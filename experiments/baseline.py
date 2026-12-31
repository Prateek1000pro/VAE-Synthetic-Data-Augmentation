"""Baseline CNN experiment.

Faithfully reproduced from notebooks/VAE_Synthetic_Data_Augmentation.ipynb.
Trains and evaluates the baseline CNN classifier on original MNIST training data.
"""

import json
from typing import Tuple, Dict, Any, Optional
import numpy as np
import tensorflow as tf
from tensorflow.keras.datasets import mnist

from config import (
    CNN_EPOCHS,
    CNN_BATCH_SIZE,
    CNN_VALIDATION_SPLIT,
    CNN_SHUFFLE,
    RESULTS_DIR,
    ensure_directories,
)
from models.cnn import build_cnn
from evaluation.metrics import compute_classification_metrics


def load_mnist_data() -> Tuple[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]]:
    """Loads and preprocesses MNIST dataset.

    Steps from notebook:
    1. Load data via mnist.load_data()
    2. Normalize pixel values from [0, 255] to [0.0, 1.0] (float32)
    3. Add channel dimension: (N, 28, 28) -> (N, 28, 28, 1)
    """
    (x_train, y_train), (x_test, y_test) = mnist.load_data()

    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0

    x_train = np.expand_dims(x_train, axis=-1)
    x_test = np.expand_dims(x_test, axis=-1)

    return (x_train, y_train), (x_test, y_test)


def run_baseline_experiment(
    epochs: int = CNN_EPOCHS,
    batch_size: int = CNN_BATCH_SIZE,
    validation_split: float = CNN_VALIDATION_SPLIT,
    shuffle: bool = CNN_SHUFFLE,
    save_model: bool = True,
    save_results: bool = True,
    subset_size: Optional[int] = None,
    verbose: int = 1
) -> Dict[str, Any]:
    """Runs the baseline CNN training and evaluation experiment.

    Configuration matches notebook:
    - epochs: 5
    - batch_size: 128
    - validation_split: 0.1
    - shuffle: True
    - optimizer: 'adam'
    - loss: 'sparse_categorical_crossentropy'
    """
    ensure_directories()

    (x_train, y_train), (x_test, y_test) = load_mnist_data()

    if subset_size is not None and subset_size > 0:
        x_train = x_train[:subset_size]
        y_train = y_train[:subset_size]
        x_test = x_test[:min(subset_size, len(x_test))]
        y_test = y_test[:min(subset_size, len(y_test))]

    cnn = build_cnn()

    if verbose:
        print("=" * 60)
        print("Training Baseline CNN on Original MNIST Data")
        print(f"Training samples: {len(x_train)}, Test samples: {len(x_test)}")
        print("=" * 60)

    baseline_history = cnn.fit(
        x_train,
        y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=validation_split,
        shuffle=shuffle,
        verbose=verbose
    )

    baseline_loss, baseline_accuracy = cnn.evaluate(
        x_test,
        y_test,
        verbose=0
    )

    if verbose:
        print(f"Baseline Test Accuracy: {baseline_accuracy * 100:.2f}%")

    baseline_pred_prob = cnn.predict(x_test, verbose=0)
    baseline_pred = np.argmax(baseline_pred_prob, axis=1)

    metrics = compute_classification_metrics(y_test, baseline_pred)

    if verbose:
        print("\nClassification Report - Baseline CNN")
        print(metrics["classification_report"])

    results = {
        "model_name": "Baseline CNN",
        "training_samples": int(len(x_train)),
        "synthetic_samples": 0,
        "test_loss": float(baseline_loss),
        "test_accuracy": float(baseline_accuracy),
        "test_accuracy_pct": float(baseline_accuracy * 100.0),
        "metrics": metrics,
        "history": {k: [float(val) for val in v] for k, v in baseline_history.history.items()},
    }

    if save_results:
        results_file = RESULTS_DIR / "baseline_results.json"
        with open(results_file, "w", encoding="utf-8") as f:
            json.dump(
                {
                    k: v for k, v in results.items()
                    if k != "metrics" or "classification_report" not in v
                },
                f,
                indent=4
            )

    if save_model:
        model_path = RESULTS_DIR / "baseline_cnn.keras"
        cnn.save(model_path)

    return {
        "model": cnn,
        "history": baseline_history,
        "test_loss": baseline_loss,
        "test_accuracy": baseline_accuracy,
        "y_pred": baseline_pred,
        "metrics": metrics,
        "x_test": x_test,
        "y_test": y_test,
        "results_summary": results,
    }
