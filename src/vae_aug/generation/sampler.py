"""Isolated-RNG VAE sampling, reconstruction, interpolation, and latent traversal utilities."""

from __future__ import annotations

from typing import Tuple
import numpy as np


def reconstruct_images(
    encoder,
    decoder,
    images: np.ndarray,
    use_mean: bool = True,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reconstructs images deterministically using z_mean (default) or stochastically via z.

    Returns: (reconstructions, z_mean, z_log_var)
    """
    images_f = images.astype("float32", copy=False)
    z_mean, z_log_var, _z = encoder(images_f, training=False)
    z_mean_np = np.asarray(z_mean, dtype=np.float32)
    z_log_var_np = np.asarray(z_log_var, dtype=np.float32)

    if use_mean:
        latent = z_mean_np
    else:
        rng = np.random.default_rng(seed)
        eps = rng.standard_normal(size=z_mean_np.shape).astype(np.float32)
        latent = z_mean_np + np.exp(0.5 * z_log_var_np) * eps

    recon = np.asarray(decoder(latent, training=False), dtype=np.float32)
    return recon, z_mean_np, z_log_var_np


def sample_from_prior(
    decoder,
    num_samples: int = 16,
    latent_dim: int = 16,
    stddev: float = 1.0,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generates images from an isotropic Gaussian prior N(0, stddev^2 I)."""
    rng = np.random.default_rng(seed)
    latents = rng.normal(loc=0.0, scale=stddev, size=(num_samples, latent_dim)).astype(np.float32)
    images = np.asarray(decoder(latents, training=False), dtype=np.float32)
    return images, latents


def encode_per_class_latents(
    encoder,
    x_real: np.ndarray,
    y_real: np.ndarray,
    num_classes: int = 10,
    batch_size: int = 512,
) -> dict[int, np.ndarray]:
    """Encodes real images once into per-class mean latent pools for fast repeated sampling."""
    x_f = x_real.astype("float32", copy=False)
    y_i = np.asarray(y_real, dtype=np.int64)
    z_mean_all, _lv, _z = encoder.predict(x_f, batch_size=batch_size, verbose=0) if hasattr(encoder, "predict") else encoder(x_f, training=False)
    z_mean_np = np.asarray(z_mean_all, dtype=np.float32)
    return {
        digit: z_mean_np[y_i == digit]
        for digit in range(num_classes)
        if np.any(y_i == digit)
    }


def generate_from_cached_latents(
    decoder,
    class_latents: dict[int, np.ndarray],
    samples_per_class: int = 500,
    noise_stddev: float = 0.5,
    num_classes: int = 10,
    seed: int = 42,
    use_full_pool: bool = True,
    legacy_pool_cap: int = 500,
    target_classes: list[int] | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generates class-conditioned samples directly from cached per-class z_mean arrays.

    Avoids re-encoding all 54,000 real images on every parameter tweak while preserving
    exact full-pool vs. legacy 500/class cap semantics and isolated RNG reproducibility.
    """
    rng = np.random.default_rng(seed)
    images_out = []
    labels_out = []
    classes = target_classes if target_classes is not None else list(range(num_classes))

    for digit in classes:
        pool = class_latents.get(digit)
        if pool is None or len(pool) == 0:
            continue
        if not use_full_pool:
            pool = pool[:legacy_pool_cap]

        idx = rng.integers(0, len(pool), size=samples_per_class)
        selected = pool[idx]
        noise = rng.normal(0.0, noise_stddev, size=selected.shape).astype(np.float32)
        perturbed = selected + noise
        generated = np.asarray(decoder(perturbed, training=False), dtype=np.float32)

        images_out.append(generated)
        labels_out.append(np.full(samples_per_class, digit, dtype=np.int64))

    if not images_out:
        return np.empty((0, 28, 28, 1), dtype=np.float32), np.empty((0,), dtype=np.int64)
    return np.concatenate(images_out, axis=0), np.concatenate(labels_out, axis=0)


def generate_class_conditioned_samples(
    encoder,
    decoder,
    x_real: np.ndarray,
    y_real: np.ndarray,
    samples_per_class: int = 500,
    noise_stddev: float = 0.5,
    num_classes: int = 10,
    seed: int = 42,
    use_full_pool: bool = True,
    legacy_pool_cap: int = 500,
    target_classes: list[int] | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generates class-conditioned synthetic digits using isolated NumPy RNG (fixes R8).

    When ``use_full_pool=True``, samples source seeds from ALL real training images of each
    class instead of capping at the first 500 images (<10% diversity).
    """
    rng = np.random.default_rng(seed)
    images_out = []
    labels_out = []
    classes = target_classes if target_classes is not None else list(range(num_classes))

    for digit in classes:
        mask = y_real == digit
        digit_imgs = x_real[mask]
        if len(digit_imgs) == 0:
            continue
        if not use_full_pool:
            digit_imgs = digit_imgs[:legacy_pool_cap]

        z_mean, _z_log_var, _z = encoder(digit_imgs.astype("float32", copy=False), training=False)
        z_mean_np = np.asarray(z_mean, dtype=np.float32)

        idx = rng.integers(0, len(z_mean_np), size=samples_per_class)
        selected = z_mean_np[idx]
        noise = rng.normal(0.0, noise_stddev, size=selected.shape).astype(np.float32)
        perturbed = selected + noise
        generated = np.asarray(decoder(perturbed, training=False), dtype=np.float32)

        images_out.append(generated)
        labels_out.append(np.full(samples_per_class, digit, dtype=np.int64))

    if not images_out:
        return np.empty((0, 28, 28, 1), dtype=np.float32), np.empty((0,), dtype=np.int64)
    return np.concatenate(images_out, axis=0), np.concatenate(labels_out, axis=0)


def interpolate_latents(
    encoder,
    decoder,
    image_a: np.ndarray,
    image_b: np.ndarray,
    steps: int = 10,
    mode: str = "linear",
) -> Tuple[np.ndarray, np.ndarray]:
    """Interpolates between two images in latent space (linear or spherical SLERP)."""
    a = image_a.reshape(1, 28, 28, 1).astype("float32")
    b = image_b.reshape(1, 28, 28, 1).astype("float32")
    za, _, _ = encoder(a, training=False)
    zb, _, _ = encoder(b, training=False)
    za = np.asarray(za[0], dtype=np.float32)
    zb = np.asarray(zb[0], dtype=np.float32)

    alphas = np.linspace(0.0, 1.0, steps, dtype=np.float32)
    vecs = []
    if mode == "slerp":
        na = za / (np.linalg.norm(za) + 1e-8)
        nb = zb / (np.linalg.norm(zb) + 1e-8)
        dot = float(np.clip(np.dot(na, nb), -1.0, 1.0))
        omega = float(np.arccos(dot))
        for t in alphas:
            if abs(omega) < 1e-5:
                v = (1.0 - t) * za + t * zb
            else:
                v = (np.sin((1.0 - t) * omega) / np.sin(omega)) * za + (
                    np.sin(t * omega) / np.sin(omega)
                ) * zb
            vecs.append(v)
    else:
        for t in alphas:
            vecs.append((1.0 - t) * za + t * zb)

    latents = np.stack(vecs, axis=0).astype(np.float32)
    decoded = np.asarray(decoder(latents, training=False), dtype=np.float32)
    return decoded, latents


def traverse_latent_dimension(
    decoder,
    base_latent: np.ndarray,
    dim: int,
    min_val: float = -3.0,
    max_val: float = 3.0,
    steps: int = 11,
) -> Tuple[np.ndarray, np.ndarray]:
    """Sweeps one latent coordinate while holding all others fixed."""
    values = np.linspace(min_val, max_val, steps, dtype=np.float32)
    batch = np.repeat(base_latent.reshape(1, -1).astype(np.float32), steps, axis=0)
    batch[:, dim] = values
    imgs = np.asarray(decoder(batch, training=False), dtype=np.float32)
    return imgs, values
