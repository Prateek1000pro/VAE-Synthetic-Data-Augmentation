"""Model serialization, deterministic inference, augmentation, and plot bug-fix tests."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf

os.environ.setdefault("KERAS_HOME", str(Path(tempfile.gettempdir()) / "keras_home_vae_tests"))

from vae_aug.data.augmentation import (
    apply_selective_augmentation_batch,
    build_traditional_augmentation_layer,
)
from vae_aug.models.cnn import build_cnn
from vae_aug.models.vae import BetaVAE, Sampling, build_vae
from vae_aug.reproducibility import set_deterministic_seed
from vae_aug.visualization.matplotlib_plots import (
    plot_accuracy_comparison,
    plot_confidence_distribution,
    plot_labeled_image_rows,
)


def test_vae_deterministic_mean_and_roundtrip_serialization(tmp_path: Path):
    set_deterministic_seed(42)
    vae, encoder, decoder = build_vae(latent_dim=8, input_shape=(28, 28, 1), beta=1.5)
    x = np.random.default_rng(1).random((4, 28, 28, 1), dtype=np.float32)

    out1 = vae(x, training=False, use_mean=True).numpy()
    out2 = vae(x, training=False, use_mean=True).numpy()
    assert out1.shape == (4, 28, 28, 1)
    assert np.allclose(out1, out2)

    # Full BetaVAE save/load roundtrip (fixes Finding R2)
    model_path = tmp_path / "beta_vae.keras"
    vae.save(model_path)
    reloaded = tf.keras.models.load_model(
        model_path,
        custom_objects={"BetaVAE": BetaVAE, "Sampling": Sampling},
        compile=False,
    )
    out3 = reloaded(x, training=False, use_mean=True).numpy()
    assert np.allclose(out1, out3, atol=1e-5)

    # Sampling deterministic eval mode
    samp = Sampling(use_mean_in_eval=True)
    mu = tf.zeros((2, 8))
    lv = tf.ones((2, 8))
    assert np.allclose(samp([mu, lv], training=False).numpy(), 0.0)


def test_selective_augmentation_keeps_synthetic_untouched():
    aug = build_traditional_augmentation_layer(seed=42)
    imgs = tf.ones((6, 28, 28, 1), dtype=tf.float32)
    labels = tf.range(6, dtype=tf.int64)
    is_syn = tf.constant([False, True, False, True, True, False])
    out_imgs, out_labels = apply_selective_augmentation_batch(imgs, labels, is_syn, aug)
    assert np.array_equal(out_labels.numpy(), labels.numpy())
    # Synthetic entries (indices 1, 3, 4) remain exact originals
    for idx in (1, 3, 4):
        assert np.allclose(out_imgs[idx].numpy(), imgs[idx].numpy())


def test_cnn_build_and_forward():
    cnn = build_cnn(input_shape=(28, 28, 1), num_classes=10)
    out = cnn(np.zeros((2, 28, 28, 1), dtype=np.float32), training=False).numpy()
    assert out.shape == (2, 10)
    assert np.allclose(out.sum(axis=1), 1.0, atol=1e-5)


def test_plot_fixes_b3_b4_b5(tmp_path: Path):
    # B3: dynamic bar labels
    fig1 = plot_accuracy_comparison(
        ["Baseline CNN", "Filtered-Augmented CNN"],
        [98.93, 98.93],
        save_path=tmp_path / "acc.png",
    )
    assert fig1 is not None and (tmp_path / "acc.png").is_file()

    # B5: dynamic confidence threshold label
    df = pd.DataFrame(
        {
            "assigned_confidence": [0.95, 0.72, 0.60, 0.88],
            "accepted": [True, True, False, True],
        }
    )
    fig2 = plot_confidence_distribution(df, threshold=0.70, save_path=tmp_path / "conf.png")
    assert fig2 is not None and (tmp_path / "conf.png").is_file()

    # B4: visible row labels
    imgs = np.zeros((4, 28, 28, 1), dtype=np.float32)
    fig3 = plot_labeled_image_rows(
        imgs, imgs,
        top_row_label="Accepted",
        bottom_row_label="Rejected",
        save_path=tmp_path / "grid.png",
    )
    assert fig3 is not None and (tmp_path / "grid.png").is_file()
