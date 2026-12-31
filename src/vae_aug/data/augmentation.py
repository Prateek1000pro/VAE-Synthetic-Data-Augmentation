"""Label-preserving traditional image augmentation for MNIST digits."""

from __future__ import annotations

from typing import Tuple
import numpy as np
import tensorflow as tf

from vae_aug.config import TraditionalAugConfig


def build_traditional_augmentation_layer(
    cfg: TraditionalAugConfig | None = None,
    seed: int = 42,
) -> tf.keras.Sequential:
    """Builds conservative label-preserving augmentation (no flips)."""
    c = cfg or TraditionalAugConfig()
    return tf.keras.Sequential(
        [
            tf.keras.layers.RandomRotation(
                factor=c.rotation_factor,
                fill_mode=c.fill_mode,
                fill_value=c.fill_value,
                seed=seed,
                name="random_rotation",
            ),
            tf.keras.layers.RandomTranslation(
                height_factor=c.translation_height_factor,
                width_factor=c.translation_width_factor,
                fill_mode=c.fill_mode,
                fill_value=c.fill_value,
                seed=seed + 1,
                name="random_translation",
            ),
            tf.keras.layers.RandomZoom(
                height_factor=c.zoom_factor,
                width_factor=c.zoom_factor,
                fill_mode=c.fill_mode,
                fill_value=c.fill_value,
                seed=seed + 2,
                name="random_zoom",
            ),
        ],
        name="traditional_augmentation_pipeline",
    )


def apply_selective_augmentation_batch(
    images: tf.Tensor,
    labels: tf.Tensor,
    is_synthetic: tf.Tensor,
    aug_layer: tf.keras.Sequential,
) -> Tuple[tf.Tensor, tf.Tensor]:
    """Transforms ONLY real images in a mixed batch (fixes wasted compute in Finding R6)."""
    real_mask = tf.logical_not(is_synthetic)
    real_indices = tf.squeeze(tf.where(real_mask), axis=-1)
    real_imgs = tf.gather(images, real_indices)
    real_aug = aug_layer(real_imgs, training=True)
    updated = tf.tensor_scatter_nd_update(images, tf.expand_dims(real_indices, axis=1), real_aug)
    return updated, labels


def build_deterministic_dataset(
    x_real: np.ndarray,
    y_real: np.ndarray,
    batch_size: int,
    seed: int = 42,
    aug_layer: tf.keras.Sequential | None = None,
    x_syn: np.ndarray | None = None,
    y_syn: np.ndarray | None = None,
    repeat: bool = False,
) -> tf.data.Dataset:
    """Builds a deterministic tf.data.Dataset with optional selective real-only augmentation."""
    if x_syn is not None and y_syn is not None and len(x_syn) > 0:
        x_all = np.concatenate([x_real, x_syn], axis=0).astype("float32")
        y_all = np.concatenate([y_real, y_syn], axis=0).astype(np.int64)
        is_syn = np.concatenate(
            [np.zeros(len(x_real), dtype=bool), np.ones(len(x_syn), dtype=bool)],
            axis=0,
        )
    else:
        x_all = x_real.astype("float32")
        y_all = y_real.astype(np.int64)
        is_syn = np.zeros(len(x_real), dtype=bool)

    ds = tf.data.Dataset.from_tensor_slices((x_all, y_all, is_syn))
    options = tf.data.Options()
    options.experimental_deterministic = True
    ds = ds.with_options(options)
    ds = ds.shuffle(buffer_size=len(x_all), seed=seed, reshuffle_each_iteration=True)
    if repeat:
        ds = ds.repeat()
    ds = ds.batch(batch_size)

    if aug_layer is not None:
        ds = ds.map(
            lambda x, y, syn: apply_selective_augmentation_batch(x, y, syn, aug_layer),
            num_parallel_calls=1,
        )
    else:
        ds = ds.map(lambda x, y, _syn: (x, y), num_parallel_calls=1)

    return ds.prefetch(1)
