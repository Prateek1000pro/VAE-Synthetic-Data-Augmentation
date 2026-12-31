"""Data loading and deterministic stratified splitting utilities."""

from __future__ import annotations

import hashlib
from typing import Any, Callable, Dict, Tuple
import numpy as np
from sklearn.model_selection import train_test_split


def _hash_array_indices(arr: np.ndarray) -> str:
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(arr).tobytes())
    return h.hexdigest()[:16]


def load_mnist_normalized() -> Tuple[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]]:
    """Loads MNIST normalized to float32 [0, 1] with shape (N, 28, 28, 1) and int64 labels.

    Fixes Finding B10 (inconsistent uint8 vs int64 label dtypes across experiments).
    """
    from tensorflow.keras.datasets import mnist

    (x_train, y_train), (x_test, y_test) = mnist.load_data()
    x_train = np.expand_dims(x_train.astype("float32") / 255.0, axis=-1)
    x_test = np.expand_dims(x_test.astype("float32") / 255.0, axis=-1)
    y_train = y_train.astype(np.int64)
    y_test = y_test.astype(np.int64)
    return (x_train, y_train), (x_test, y_test)


def create_stratified_splits(
    x_train_full: np.ndarray,
    y_train_full: np.ndarray,
    x_test_full: np.ndarray,
    y_test_full: np.ndarray,
    val_size: int = 6000,
    random_seed: int = 42,
    stratify: bool = True,
) -> Dict[str, object]:
    """Creates reproducible stratified train/val splits and returns index fingerprints.

    Ensures zero overlap between train, val, and test splits and records SHA-256
    fingerprints of train/val index arrays for downstream provenance verification
    (addresses Finding R6).
    """
    all_idx = np.arange(len(x_train_full), dtype=np.int64)
    strat_target = y_train_full if stratify else None
    train_idx, val_idx = train_test_split(
        all_idx,
        test_size=val_size,
        random_state=random_seed,
        stratify=strat_target,
    )
    train_idx = np.asarray(train_idx, dtype=np.int64)
    val_idx = np.asarray(val_idx, dtype=np.int64)

    x_train = x_train_full[train_idx].astype("float32", copy=False)
    y_train = y_train_full[train_idx].astype(np.int64, copy=False)
    x_val = x_train_full[val_idx].astype("float32", copy=False)
    y_val = y_train_full[val_idx].astype(np.int64, copy=False)
    x_test = x_test_full.astype("float32", copy=False)
    y_test = y_test_full.astype(np.int64, copy=False)

    return {
        "x_train": x_train,
        "y_train": y_train,
        "x_val": x_val,
        "y_val": y_val,
        "x_test": x_test,
        "y_test": y_test,
        "train_indices": train_idx,
        "val_indices": val_idx,
        "metadata": {
            "random_seed": int(random_seed),
            "stratified": bool(stratify),
            "train_count": int(len(train_idx)),
            "val_count": int(len(val_idx)),
            "test_count": int(len(x_test)),
            "train_index_sha256_prefix": _hash_array_indices(np.sort(train_idx)),
            "val_index_sha256_prefix": _hash_array_indices(np.sort(val_idx)),
            "train_class_counts": {int(k): int(v) for k, v in zip(*np.unique(y_train, return_counts=True))},
            "val_class_counts": {int(k): int(v) for k, v in zip(*np.unique(y_val, return_counts=True))},
            "test_class_counts": {int(k): int(v) for k, v in zip(*np.unique(y_test, return_counts=True))},
        },
    }


def load_run_mnist_splits(
    run: Dict[str, Any],
    *,
    data_loader: Callable[[], Tuple[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]]] = load_mnist_normalized,
) -> Dict[str, Any]:
    """Loads deterministic dataset splits configured specifically for ``run``.

    Resolves seed, validation size, and stratification strictly from the run's recorded
    metadata via ``resolve_run_split_config()`` without silently falling back to
    ``seed=42`` / ``val_size=6000``.
    """
    from vae_aug.registry.manager import resolve_run_split_config

    split_cfg = resolve_run_split_config(run)
    if split_cfg["seed"] is None or split_cfg["val_size"] is None:
        raise ValueError(
            f"Run {split_cfg['run_id']!r} does not define a reproducible stratified split "
            f"(seed={split_cfg['seed']!r}, val_size={split_cfg['val_size']!r})."
        )

    (x_tr_full, y_tr_full), (x_te_full, y_te_full) = data_loader()
    val_size = int(split_cfg["val_size"])
    if val_size >= len(x_tr_full):
        raise ValueError(
            f"Run {split_cfg['run_id']!r} specifies val_size={val_size}, which must be smaller than "
            f"training pool size ({len(x_tr_full)})."
        )

    splits = create_stratified_splits(
        x_tr_full,
        y_tr_full,
        x_te_full,
        y_te_full,
        val_size=val_size,
        random_seed=int(split_cfg["seed"]),
        stratify=bool(split_cfg["stratified"]),
    )
    splits["resolved_split_config"] = split_cfg
    return splits
