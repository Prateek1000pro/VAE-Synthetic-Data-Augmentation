"""Quantitative VAE generative quality metrics (reconstruction, diversity, memorization, KL)."""

from __future__ import annotations

from typing import Dict, Any
import numpy as np
from scipy.linalg import sqrtm


def compute_mse(orig: np.ndarray, recon: np.ndarray) -> np.ndarray:
    """Per-sample MSE for images in [0, 1]."""
    o = np.asarray(orig, dtype=np.float32)
    r = np.asarray(recon, dtype=np.float32)
    axes = tuple(range(1, o.ndim))
    return np.mean((o - r) ** 2, axis=axes)


def compute_bce(orig: np.ndarray, recon: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    """Per-sample spatial-summed binary cross-entropy (matches VAE training loss scale)."""
    o = np.clip(np.asarray(orig, dtype=np.float32), 0.0, 1.0)
    r = np.clip(np.asarray(recon, dtype=np.float32), eps, 1.0 - eps)
    bce_map = -(o * np.log(r) + (1.0 - o) * np.log(1.0 - r))
    axes = tuple(range(1, o.ndim))
    return np.sum(bce_map, axis=axes)


def compute_psnr(orig: np.ndarray, recon: np.ndarray, data_range: float = 1.0) -> np.ndarray:
    """Per-sample PSNR in dB (returns np.inf for exact matches)."""
    mse = compute_mse(orig, recon)
    with np.errstate(divide="ignore"):
        psnr = np.where(mse == 0.0, np.inf, 10.0 * np.log10((data_range ** 2) / mse))
    return psnr


def compute_ssim_batch(
    orig: np.ndarray,
    recon: np.ndarray,
    data_range: float = 1.0,
    k1: float = 0.01,
    k2: float = 0.03,
) -> np.ndarray:
    """Fast global-window vectorized SSIM per image for 28x28 grayscale images."""
    o = np.asarray(orig, dtype=np.float64).reshape(len(orig), -1)
    r = np.asarray(recon, dtype=np.float64).reshape(len(recon), -1)
    c1 = (k1 * data_range) ** 2
    c2 = (k2 * data_range) ** 2

    mu_x = o.mean(axis=1)
    mu_y = r.mean(axis=1)
    var_x = o.var(axis=1)
    var_y = r.var(axis=1)
    cov_xy = ((o - mu_x[:, None]) * (r - mu_y[:, None])).mean(axis=1)

    num = (2.0 * mu_x * mu_y + c1) * (2.0 * cov_xy + c2)
    den = (mu_x ** 2 + mu_y ** 2 + c1) * (var_x + var_y + c2)
    return num / (den + 1e-12)


def summarize_reconstruction_quality(
    orig: np.ndarray,
    recon: np.ndarray,
    labels: np.ndarray | None = None,
) -> Dict[str, Any]:
    """Aggregates overall and optional per-class reconstruction metrics."""
    mse = compute_mse(orig, recon)
    bce = compute_bce(orig, recon)
    psnr = compute_psnr(orig, recon)
    ssim = compute_ssim_batch(orig, recon)
    finite_psnr = psnr[np.isfinite(psnr)]

    summary: Dict[str, Any] = {
        "num_samples": int(len(orig)),
        "mse_mean": float(np.mean(mse)),
        "mse_std": float(np.std(mse)),
        "bce_sum_mean": float(np.mean(bce)),
        "psnr_mean_db": float(np.mean(finite_psnr)) if len(finite_psnr) else float("inf"),
        "ssim_mean": float(np.mean(ssim)),
        "ssim_std": float(np.std(ssim)),
        "per_class": {},
    }

    if labels is not None:
        lbl = np.asarray(labels, dtype=np.int64)
        for d in sorted(np.unique(lbl).tolist()):
            mask = lbl == d
            fp = psnr[mask]
            fp = fp[np.isfinite(fp)]
            summary["per_class"][str(d)] = {
                "count": int(mask.sum()),
                "mse_mean": float(np.mean(mse[mask])),
                "psnr_mean_db": float(np.mean(fp)) if len(fp) else float("inf"),
                "ssim_mean": float(np.mean(ssim[mask])),
            }
    return summary


def compute_kl_per_dimension(z_mean: np.ndarray, z_log_var: np.ndarray, active_threshold: float = 0.01) -> Dict[str, Any]:
    """Diagnoses posterior collapse via per-dimension mean KL divergence and active unit count."""
    mu = np.asarray(z_mean, dtype=np.float64)
    lv = np.asarray(z_log_var, dtype=np.float64)
    kl_dim = -0.5 * np.mean(1.0 + lv - np.square(mu) - np.exp(lv), axis=0)
    mu_var = np.var(mu, axis=0)
    active_units = int(np.sum(mu_var > active_threshold))
    return {
        "kl_per_dim": [float(v) for v in kl_dim],
        "kl_total_mean": float(np.sum(kl_dim)),
        "mean_var_per_dim": [float(v) for v in mu_var],
        "active_units": active_units,
        "total_dims": int(mu.shape[1]),
        "collapsed_dims": [int(i) for i, v in enumerate(mu_var) if v <= active_threshold],
    }


def compute_pixel_diversity(images: np.ndarray, labels: np.ndarray | None = None) -> Dict[str, Any]:
    """Measures pixel-space variance (diversity proxy) overall and per class."""
    flat = np.asarray(images, dtype=np.float32).reshape(len(images), -1)
    result: Dict[str, Any] = {
        "mean_pixel_std": float(np.mean(np.std(flat, axis=0))),
        "mean_l2_from_centroid": float(np.mean(np.linalg.norm(flat - flat.mean(axis=0, keepdims=True), axis=1))),
        "per_class": {},
    }
    if labels is not None:
        lbl = np.asarray(labels, dtype=np.int64)
        for d in sorted(np.unique(lbl).tolist()):
            sub = flat[lbl == d]
            if len(sub) > 0:
                centroid = sub.mean(axis=0, keepdims=True)
                result["per_class"][str(d)] = {
                    "count": int(len(sub)),
                    "mean_pixel_std": float(np.mean(np.std(sub, axis=0))),
                    "mean_l2_from_centroid": float(np.mean(np.linalg.norm(sub - centroid, axis=1))),
                }
    return result


def compute_nearest_neighbor_distances(
    synthetic_images: np.ndarray,
    real_images: np.ndarray,
    max_synthetic: int = 1000,
    batch_size: int = 200,
    seed: int = 42,
) -> Dict[str, Any]:
    """Computes L2 distance from synthetic digits to their closest real training digit.

    Low distances near 0 indicate potential memorization/copying; high distances
    may indicate off-manifold artifacts.
    """
    rng = np.random.default_rng(seed)
    syn = np.asarray(synthetic_images, dtype=np.float32).reshape(len(synthetic_images), -1)
    real = np.asarray(real_images, dtype=np.float32).reshape(len(real_images), -1)

    if len(syn) > max_synthetic:
        idx = rng.choice(len(syn), size=max_synthetic, replace=False)
        syn = syn[idx]

    real_sq = np.sum(real * real, axis=1)
    nn_dists = []
    nn_indices = []

    for start in range(0, len(syn), batch_size):
        chunk = syn[start : start + batch_size]
        chunk_sq = np.sum(chunk * chunk, axis=1, keepdims=True)
        d2 = np.maximum(chunk_sq + real_sq[None, :] - 2.0 * (chunk @ real.T), 0.0)
        best_idx = np.argmin(d2, axis=1)
        best_dist = np.sqrt(d2[np.arange(len(chunk)), best_idx])
        nn_indices.append(best_idx)
        nn_dists.append(best_dist)

    dists = np.concatenate(nn_dists)
    return {
        "num_evaluated": int(len(dists)),
        "mean_l2": float(np.mean(dists)),
        "std_l2": float(np.std(dists)),
        "min_l2": float(np.min(dists)),
        "median_l2": float(np.median(dists)),
        "p05_l2": float(np.percentile(dists, 5)),
        "p95_l2": float(np.percentile(dists, 95)),
        "exact_copy_count": int(np.sum(dists < 1e-4)),
        "distances": dists.tolist(),
        "nearest_real_indices": np.concatenate(nn_indices).tolist(),
    }


def compute_frechet_distance(real_features: np.ndarray, synthetic_features: np.ndarray, eps: float = 1e-6) -> float:
    """Computes Fréchet distance between two Gaussian feature distributions (MNIST-FID).

    Adds tiny diagonal jitter ``eps * I`` to stabilize singular covariances (e.g. ReLU features).
    Avoids deprecated SciPy ``sqrtm(..., disp=False)`` argument (removed in SciPy 1.18).
    """
    x = np.asarray(real_features, dtype=np.float64)
    y = np.asarray(synthetic_features, dtype=np.float64)
    if x.ndim != 2 or y.ndim != 2 or x.shape[1] != y.shape[1]:
        raise ValueError(f"Expected 2D feature arrays with matching columns, got {x.shape} and {y.shape}.")
    if len(x) < 2 or len(y) < 2:
        raise ValueError(
            f"compute_frechet_distance requires at least 2 samples per input to estimate covariance, "
            f"got len(real)={len(x)}, len(synthetic)={len(y)}."
        )
    if eps < 0:
        raise ValueError(f"eps must be >= 0, got {eps}.")

    mu1, mu2 = x.mean(axis=0), y.mean(axis=0)
    sigma1 = np.cov(x, rowvar=False) + np.eye(x.shape[1]) * eps
    sigma2 = np.cov(y, rowvar=False) + np.eye(y.shape[1]) * eps
    diff = mu1 - mu2

    covmean = np.asarray(sqrtm(sigma1 @ sigma2))
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    fid = float(diff @ diff + np.trace(sigma1 + sigma2 - 2.0 * covmean))
    return max(0.0, fid)
