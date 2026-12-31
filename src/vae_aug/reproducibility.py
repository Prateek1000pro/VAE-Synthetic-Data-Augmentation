"""Reproducibility and deterministic execution utilities."""

from __future__ import annotations

import os
import random
import numpy as np


def set_deterministic_seed(seed: int = 42, enable_op_determinism: bool = True) -> None:
    """Seeds Python, NumPy, and TensorFlow RNGs and enables op determinism.

    Addresses Finding R1 (non-determinism across identical seed=42 runs).
    Note: TF_ENABLE_ONEDNN_OPTS=0 only takes full effect if set before TF import.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    try:
        import tensorflow as tf

        tf.keras.utils.set_random_seed(seed)
        if enable_op_determinism:
            try:
                tf.config.experimental.enable_op_determinism()
            except Exception:
                # Some TF runtime builds/devices may not expose or support full op determinism.
                pass
    except ImportError:
        pass


def make_numpy_rng(seed: int) -> np.random.Generator:
    """Returns an isolated NumPy Generator without mutating global RNG state."""
    return np.random.default_rng(seed)


def get_environment_snapshot() -> dict:
    """Captures runtime library versions for run manifests and reproducibility audits."""
    import importlib.metadata as md
    import platform
    import sys

    packages = [
        "tensorflow",
        "keras",
        "numpy",
        "pandas",
        "scikit-learn",
        "scipy",
        "statsmodels",
        "matplotlib",
        "plotly",
        "streamlit",
        "umap-learn",
    ]
    versions = {}
    for pkg in packages:
        try:
            versions[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            versions[pkg] = None

    return {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "tf_enable_onednn_opts": os.environ.get("TF_ENABLE_ONEDNN_OPTS", "unset"),
        "packages": versions,
    }
