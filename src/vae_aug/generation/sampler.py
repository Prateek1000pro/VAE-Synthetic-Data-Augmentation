"""Isolated-RNG VAE sampling, reconstruction, interpolation, and latent traversal utilities."""

from __future__ import annotations

from typing import Tuple
import numpy as np


def _unwrap_single_shape(shape):
    """Unwraps Keras 3 single-element list-wrapped shapes like [(None, 16)]."""
    if isinstance(shape, list) and len(shape) == 1 and isinstance(shape[0], (list, tuple)):
        return shape[0]
    return shape


def infer_latent_dim(decoder) -> int:
    """Infers latent dimension from a Keras decoder's input shape (including list-wrapped shapes)."""
    raw_shape = getattr(decoder, "input_shape", None)
    shape = _unwrap_single_shape(raw_shape)
    if isinstance(shape, (list, tuple)) and len(shape) == 2 and isinstance(shape[-1], int) and shape[-1] > 0:
        return int(shape[-1])
    raise ValueError(f"Could not infer a positive 2D latent_dim from decoder input_shape={raw_shape!r}.")


def infer_image_shape(model) -> Tuple[int, int, int]:
    """Infers (H, W, C) image shape from a Keras encoder input or decoder output shape.

    Raises ValueError for unsupported flat/non-4D shapes instead of silently assuming MNIST.
    """
    raw_out = getattr(model, "output_shape", None)
    out_shape = _unwrap_single_shape(raw_out)
    if isinstance(out_shape, (list, tuple)) and len(out_shape) == 4 and all(isinstance(d, int) and d > 0 for d in out_shape[1:]):
        return (int(out_shape[1]), int(out_shape[2]), int(out_shape[3]))

    raw_in = getattr(model, "input_shape", None)
    in_shape = _unwrap_single_shape(raw_in)
    if isinstance(in_shape, (list, tuple)) and len(in_shape) == 4 and all(isinstance(d, int) and d > 0 for d in in_shape[1:]):
        return (int(in_shape[1]), int(in_shape[2]), int(in_shape[3]))

    raise ValueError(
        f"Could not infer a 3D image shape (H, W, C) from model "
        f"(input_shape={raw_in!r}, output_shape={raw_out!r})."
    )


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
    images_f = np.asarray(images, dtype=np.float32)
    if images_f.ndim != 4:
        raise ValueError(f"reconstruct_images expects a 4D array (N, H, W, C), got shape {images_f.shape}.")
    expected_img_shape = infer_image_shape(encoder)
    if tuple(images_f.shape[1:]) != expected_img_shape:
        raise ValueError(
            f"Input image shape {tuple(images_f.shape[1:])} does not match encoder expected shape {expected_img_shape}."
        )
    z_mean, z_log_var, _z = encoder(images_f, training=False)
    z_mean_np = np.asarray(z_mean, dtype=np.float32)
    z_log_var_np = np.asarray(z_log_var, dtype=np.float32)
    expected_ld = infer_latent_dim(decoder)
    if z_mean_np.shape[-1] != expected_ld:
        raise ValueError(
            f"Encoder latent_dim ({z_mean_np.shape[-1]}) does not match decoder input_dim ({expected_ld})."
        )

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
    latent_dim: int | None = None,
    stddev: float = 1.0,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generates images from an isotropic Gaussian prior N(0, stddev^2 I)."""
    if num_samples <= 0:
        raise ValueError(f"num_samples must be positive, got {num_samples}.")
    if isinstance(stddev, bool) or not np.isfinite(stddev) or stddev < 0:
        raise ValueError(f"stddev must be finite and >= 0, got {stddev!r}.")
    inferred_dim = infer_latent_dim(decoder)
    if latent_dim is None:
        resolved_dim = inferred_dim
    else:
        if latent_dim != inferred_dim:
            raise ValueError(
                f"Requested latent_dim={latent_dim} does not match decoder input dimension ({inferred_dim})."
            )
        resolved_dim = int(latent_dim)

    rng = np.random.default_rng(seed)
    latents = rng.normal(loc=0.0, scale=stddev, size=(num_samples, resolved_dim)).astype(np.float32)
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
    if samples_per_class <= 0:
        raise ValueError(f"samples_per_class must be positive, got {samples_per_class}.")
    if noise_stddev < 0 or not np.isfinite(noise_stddev):
        raise ValueError(f"noise_stddev must be finite and >= 0, got {noise_stddev}.")
    if legacy_pool_cap <= 0:
        raise ValueError(f"legacy_pool_cap must be positive, got {legacy_pool_cap}.")
    expected_ld = infer_latent_dim(decoder)
    img_shape = infer_image_shape(decoder)

    rng = np.random.default_rng(seed)
    images_out = []
    labels_out = []
    classes = target_classes if target_classes is not None else list(range(num_classes))

    for digit in classes:
        pool = class_latents.get(digit)
        if pool is None or len(pool) == 0:
            continue
        if pool.ndim != 2 or pool.shape[1] != expected_ld:
            raise ValueError(
                f"Cached latent pool for class {digit} has shape {pool.shape}, "
                f"expected (N, {expected_ld})."
            )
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
        return np.empty((0, *img_shape), dtype=np.float32), np.empty((0,), dtype=np.int64)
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
    if samples_per_class <= 0:
        raise ValueError(f"samples_per_class must be positive, got {samples_per_class}.")
    if noise_stddev < 0 or not np.isfinite(noise_stddev):
        raise ValueError(f"noise_stddev must be finite and >= 0, got {noise_stddev}.")
    if legacy_pool_cap <= 0:
        raise ValueError(f"legacy_pool_cap must be positive, got {legacy_pool_cap}.")
    expected_ld = infer_latent_dim(decoder)
    img_shape = infer_image_shape(decoder)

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
        if z_mean_np.shape[-1] != expected_ld:
            raise ValueError(
                f"Encoder latent_dim ({z_mean_np.shape[-1]}) does not match decoder input_dim ({expected_ld})."
            )

        idx = rng.integers(0, len(z_mean_np), size=samples_per_class)
        selected = z_mean_np[idx]
        noise = rng.normal(0.0, noise_stddev, size=selected.shape).astype(np.float32)
        perturbed = selected + noise
        generated = np.asarray(decoder(perturbed, training=False), dtype=np.float32)

        images_out.append(generated)
        labels_out.append(np.full(samples_per_class, digit, dtype=np.int64))

    if not images_out:
        return np.empty((0, *img_shape), dtype=np.float32), np.empty((0,), dtype=np.int64)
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
    if mode not in ("linear", "slerp"):
        raise ValueError(f"Unsupported interpolation mode={mode!r}. Expected 'linear' or 'slerp'.")
    if steps < 2:
        raise ValueError(f"steps must be >= 2, got {steps}.")
    img_shape = infer_image_shape(encoder)
    dec_img_shape = infer_image_shape(decoder)
    if img_shape != dec_img_shape:
        raise ValueError(f"Encoder image shape {img_shape} does not match decoder output shape {dec_img_shape}.")
    expected_ld = infer_latent_dim(decoder)

    arr_a = np.asarray(image_a, dtype=np.float32)
    arr_b = np.asarray(image_b, dtype=np.float32)
    expected_elems = int(np.prod(img_shape))
    if arr_a.size != expected_elems or arr_b.size != expected_elems:
        raise ValueError(
            f"Interpolation image sizes ({arr_a.size}, {arr_b.size}) do not match expected shape {img_shape} ({expected_elems} elements)."
        )
    a = arr_a.reshape(1, *img_shape)
    b = arr_b.reshape(1, *img_shape)
    za, _, _ = encoder(a, training=False)
    zb, _, _ = encoder(b, training=False)
    za = np.asarray(za[0], dtype=np.float32)
    zb = np.asarray(zb[0], dtype=np.float32)
    if za.shape[-1] != expected_ld or zb.shape[-1] != expected_ld:
        raise ValueError(
            f"Encoder latent_dim ({za.shape[-1]}) does not match decoder input_dim ({expected_ld})."
        )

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
    if steps < 2:
        raise ValueError(f"steps must be >= 2, got {steps}.")
    expected_ld = infer_latent_dim(decoder)
    vec = np.asarray(base_latent, dtype=np.float32).reshape(1, -1)
    if vec.shape[1] != expected_ld:
        raise ValueError(f"base_latent dimension ({vec.shape[1]}) does not match decoder ({expected_ld}).")
    if not (0 <= dim < expected_ld):
        raise ValueError(f"Latent dimension index dim={dim} out of range [0, {expected_ld - 1}].")

    values = np.linspace(min_val, max_val, steps, dtype=np.float32)
    batch = np.repeat(vec, steps, axis=0)
    batch[:, dim] = values
    imgs = np.asarray(decoder(batch, training=False), dtype=np.float32)
    return imgs, values
