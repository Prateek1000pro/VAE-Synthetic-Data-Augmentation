"""Computes read-only Phase 3 generative quality & latent space analytics.

Saves cached JSON/NPZ outputs strictly under registry/analyses/ without modifying outputs/.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from vae_aug.config import resolve_safe_keras_home  # noqa: E402

# Ensure Keras uses a safe per-user cache directory unless KERAS_HOME is explicitly configured
os.environ.setdefault("KERAS_HOME", str(resolve_safe_keras_home()))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from vae_aug.data.dataset import create_stratified_splits, load_mnist_normalized  # noqa: E402
from vae_aug.evaluation.generative import (  # noqa: E402
    compute_frechet_distance,
    compute_kl_per_dimension,
    compute_nearest_neighbor_distances,
    compute_pixel_diversity,
    summarize_reconstruction_quality,
)
from vae_aug.evaluation.latent import compute_latent_cluster_metrics, compute_latent_projection  # noqa: E402
from vae_aug.generation.sampler import reconstruct_images  # noqa: E402
from vae_aug.models.vae import load_legacy_keras_model  # noqa: E402


def main() -> None:
    analyses_dir = ROOT / "registry" / "analyses"
    analyses_dir.mkdir(parents=True, exist_ok=True)

    print("Loading MNIST dataset (read-only)...")
    (x_tr_full, y_tr_full), (x_te_full, y_te_full) = load_mnist_normalized()
    splits = create_stratified_splits(x_tr_full, y_tr_full, x_te_full, y_te_full, val_size=6000, random_seed=42)
    x_train, y_train = splits["x_train"], splits["y_train"]
    x_val, y_val = splits["x_val"], splits["y_val"]
    x_test, y_test = splits["x_test"], splits["y_test"]

    corr_models = ROOT / "outputs" / "corrected_experiment" / "models"
    print("Loading corrected VAE encoder/decoder & baseline CNN (read-only)...")
    encoder = load_legacy_keras_model(str(corr_models / "vae_encoder.keras"))
    decoder = load_legacy_keras_model(str(corr_models / "vae_decoder.keras"))
    cnn = load_legacy_keras_model(str(corr_models / "baseline_cnn.keras"))

    # 1. Deterministic mean reconstructions on 2,000 validation images
    rng = np.random.default_rng(42)
    val_idx = rng.choice(len(x_val), size=2000, replace=False)
    x_sub, y_sub = x_val[val_idx], y_val[val_idx]
    recon_mean, z_mean, z_log_var = reconstruct_images(encoder, decoder, x_sub, use_mean=True, seed=42)
    recon_metrics = summarize_reconstruction_quality(x_sub, recon_mean, labels=y_sub)
    kl_diag = compute_kl_per_dimension(z_mean, z_log_var)

    # 2. Latent space projections (PCA & t-SNE on 2,000 val samples)
    pca_2d, pca_meta = compute_latent_projection(z_mean, method="pca", random_state=42)
    tsne_2d, tsne_meta = compute_latent_projection(z_mean, method="tsne", random_state=42, perplexity=30.0)
    cluster_diag = compute_latent_cluster_metrics(z_mean, y_sub, max_samples=2000, seed=42)

    np.savez_compressed(
        analyses_dir / "corrected_val_latent_cache.npz",
        z_mean=z_mean,
        z_log_var=z_log_var,
        labels=y_sub,
        pca_2d=pca_2d,
        tsne_2d=tsne_2d,
    )

    # 3. Synthetic quality, diversity, memorization & MNIST feature FID
    syn_imgs = np.load(ROOT / "outputs" / "corrected_experiment" / "data" / "synthetic_images.npy")
    syn_lbls = np.load(ROOT / "outputs" / "corrected_experiment" / "data" / "synthetic_labels.npy")
    filt_imgs = np.load(ROOT / "outputs" / "filtered_experiment" / "data" / "accepted_synthetic_images.npy")
    filt_lbls = np.load(ROOT / "outputs" / "filtered_experiment" / "data" / "accepted_synthetic_labels.npy")

    real_div = compute_pixel_diversity(x_val, labels=y_val)
    syn_div = compute_pixel_diversity(syn_imgs, labels=syn_lbls)
    filt_div = compute_pixel_diversity(filt_imgs, labels=filt_lbls)

    nn_unfiltered = compute_nearest_neighbor_distances(syn_imgs, x_train, max_synthetic=500, seed=42)
    nn_unfiltered_summary = {k: v for k, v in nn_unfiltered.items() if k not in ("distances", "nearest_real_indices")}

    # Extract penultimate 128-d CNN embeddings for MNIST-FID
    import tensorflow as tf

    feat_layer = cnn.layers[-3]  # Dense(128, relu)
    feat_model = tf.keras.Model(inputs=cnn.inputs[0], outputs=feat_layer.output)
    real_feats = feat_model.predict(x_test[:2000], batch_size=256, verbose=0)
    syn_feats = feat_model.predict(syn_imgs[:2000], batch_size=256, verbose=0)
    filt_feats = feat_model.predict(filt_imgs[:2000], batch_size=256, verbose=0)
    fid_unfiltered = compute_frechet_distance(real_feats, syn_feats)
    fid_filtered = compute_frechet_distance(real_feats, filt_feats)

    report = {
        "source_experiment": "outputs/corrected_experiment & outputs/filtered_experiment (read-only)",
        "eval_split": "2,000 stratified validation images (reconstructions & latent); 2,000 test images (MNIST-FID reference)",
        "reconstruction_quality_z_mean": recon_metrics,
        "kl_posterior_collapse": kl_diag,
        "latent_projections": {"pca": pca_meta, "tsne": tsne_meta},
        "latent_cluster_metrics": cluster_diag,
        "pixel_diversity": {"real_val": real_div, "synthetic_unfiltered": syn_div, "synthetic_filtered": filt_div},
        "memorization_nn_l2_unfiltered": nn_unfiltered_summary,
        "mnist_feature_fid": {"unfiltered_vae_vs_test": fid_unfiltered, "filtered_vae_vs_test": fid_filtered},
    }
    out_json = analyses_dir / "generative_quality_report.json"
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)

    print(f"Saved generative quality report: {out_json}")
    print(f"  MSE={recon_metrics['mse_mean']:.5f}  PSNR={recon_metrics['psnr_mean_db']:.2f} dB  SSIM={recon_metrics['ssim_mean']:.4f}")
    print(f"  Active latent units: {kl_diag['active_units']}/{kl_diag['total_dims']}  Total KL: {kl_diag['kl_total_mean']:.2f}")
    print(f"  Silhouette: {cluster_diag['silhouette_score']:.4f}")
    print(f"  NN L2 (median): {nn_unfiltered_summary['median_l2']:.3f}  Exact copies: {nn_unfiltered_summary['exact_copy_count']}")
    print(f"  MNIST-FID unfiltered: {fid_unfiltered:.2f}  filtered: {fid_filtered:.2f}")


if __name__ == "__main__":
    main()
