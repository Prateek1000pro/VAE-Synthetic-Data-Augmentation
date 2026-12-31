"""Reproducibility and deterministic execution utilities."""

from __future__ import annotations

import os
import random
import warnings
import numpy as np


def set_deterministic_seed(seed: int = 42, enable_op_determinism: bool = True) -> dict:
    """Seeds Python, NumPy, and TensorFlow RNGs and records op-determinism outcome.

    Returns a structured status dict distinguishing *requested* determinism from
    *successfully enabled* determinism. Never silently claims full determinism.
    Note: ``PYTHONHASHSEED`` and ``TF_ENABLE_ONEDNN_OPTS=0`` only take full effect
    if configured prior to Python/TensorFlow startup.
    """
    pythonhashseed_at_start = os.environ.get("PYTHONHASHSEED")
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    status = {
        "seed": int(seed),
        "op_determinism_requested": bool(enable_op_determinism),
        "op_determinism_enabled": False,
        "op_determinism_error": None,
        "tf_available": False,
        "pythonhashseed_present_before_call": pythonhashseed_at_start is not None,
        "tf_enable_onednn_opts": os.environ.get("TF_ENABLE_ONEDNN_OPTS", "unset"),
        "note": (
            "PYTHONHASHSEED and TF_ENABLE_ONEDNN_OPTS=0 take full effect only when set "
            "before interpreter/TensorFlow startup. GPU determinism is not guaranteed."
        ),
    }

    try:
        import tensorflow as tf

        status["tf_available"] = True
        tf.keras.utils.set_random_seed(seed)
        if enable_op_determinism:
            try:
                tf.config.experimental.enable_op_determinism()
                status["op_determinism_enabled"] = True
            except Exception as exc:
                err_msg = f"{type(exc).__name__}: {exc}"
                status["op_determinism_error"] = err_msg
                warnings.warn(
                    f"TensorFlow op determinism could not be enabled: {err_msg}",
                    RuntimeWarning,
                    stacklevel=2,
                )
    except ImportError as exc:
        status["op_determinism_error"] = f"TensorFlow not available: {exc}"

    return status


def make_numpy_rng(seed: int) -> np.random.Generator:
    """Returns an isolated NumPy Generator without mutating global RNG state."""
    return np.random.default_rng(seed)


def get_environment_snapshot(determinism_status: dict | None = None) -> dict:
    """Captures runtime library versions and optional determinism outcome for manifests."""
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

    snapshot = {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "tf_enable_onednn_opts": os.environ.get("TF_ENABLE_ONEDNN_OPTS", "unset"),
        "pythonhashseed": os.environ.get("PYTHONHASHSEED", "unset"),
        "packages": versions,
    }
    if determinism_status is not None:
        snapshot["determinism"] = dict(determinism_status)
    return snapshot
