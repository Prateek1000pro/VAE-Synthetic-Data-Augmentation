"""Unit tests for data splitting, determinism, filtering, statistics, generative metrics, and registry."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

from vae_aug.data.dataset import create_stratified_splits
from vae_aug.evaluation.classification import compute_classification_metrics, top_confusion_pairs
from vae_aug.evaluation.generative import (
    compute_kl_per_dimension,
    compute_mse,
    compute_nearest_neighbor_distances,
    compute_psnr,
    compute_ssim_batch,
)
from vae_aug.evaluation.latent import compute_latent_projection
from vae_aug.evaluation.statistics import (
    aggregate_multiseed_scores,
    apply_holm_bonferroni,
    paired_bootstrap_accuracy_delta_ci,
    run_mcnemar_test,
)
from vae_aug.generation.filtering import apply_filter_metadata, sweep_confidence_thresholds
from vae_aug.registry.manager import build_legacy_registry_index

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_stratified_split_zero_overlap_and_dtypes():
    rng = np.random.default_rng(0)
    x_tr = rng.random((200, 28, 28, 1), dtype=np.float32)
    y_tr = np.repeat(np.arange(10, dtype=np.int64), 20)
    x_te = rng.random((50, 28, 28, 1), dtype=np.float32)
    y_te = np.repeat(np.arange(10, dtype=np.int64), 5)

    res = create_stratified_splits(x_tr, y_tr, x_te, y_te, val_size=50, random_seed=42)
    assert len(set(res["train_indices"]).intersection(set(res["val_indices"]))) == 0
    assert res["y_train"].dtype == np.int64
    assert res["y_val"].dtype == np.int64
    assert res["y_test"].dtype == np.int64
    assert len(res["x_train"]) == 150
    assert len(res["x_val"]) == 50
    assert len(res["metadata"]["train_index_sha256_prefix"]) == 16


def test_statistics_mcnemar_holm_bootstrap_multiseed():
    y_true = np.array([0] * 100)
    p_a = np.array([0] * 90 + [1] * 10)
    p_b = np.array([0] * 85 + [1] * 5 + [0] * 5 + [1] * 5)

    res = run_mcnemar_test(p_a, p_b, y_true, exact=True, alpha=0.05)
    assert res["breakdown"]["baseline_only"] == 5
    assert res["breakdown"]["augmented_only"] == 5
    assert np.isclose(res["pvalue"], 1.0)

    adj, rej = apply_holm_bonferroni([0.01, 0.04, 0.20], alpha=0.05)
    assert adj[0] == 0.03 and rej[0] is True
    assert adj[1] == 0.08 and rej[1] is False

    boot = paired_bootstrap_accuracy_delta_ci(p_a, p_b, y_true, n_bootstrap=200, seed=42)
    assert boot["ci_low_pp"] <= boot["observed_delta_pp"] <= boot["ci_high_pp"]

    agg = aggregate_multiseed_scores([99.0, 99.1, 98.9])
    assert agg["n_seeds"] == 3
    assert np.isclose(agg["mean"], 99.0)


def test_generative_metrics_sanity():
    rng = np.random.default_rng(7)
    imgs = rng.random((12, 28, 28, 1), dtype=np.float32)
    assert np.allclose(compute_mse(imgs, imgs), 0.0)
    assert np.all(np.isinf(compute_psnr(imgs, imgs)))
    assert np.allclose(compute_ssim_batch(imgs, imgs), 1.0, atol=1e-6)

    noisy = np.clip(imgs + 0.1, 0.0, 1.0)
    assert np.mean(compute_mse(imgs, noisy)) > 0.0
    assert np.mean(compute_ssim_batch(imgs, noisy)) < 1.0

    nn = compute_nearest_neighbor_distances(imgs[:4], imgs, max_synthetic=4)
    assert nn["exact_copy_count"] == 4

    z_mean = rng.normal(0.0, 1.0, size=(100, 16)).astype(np.float32)
    z_log_var = np.zeros((100, 16), dtype=np.float32)
    kl = compute_kl_per_dimension(z_mean, z_log_var)
    assert kl["total_dims"] == 16
    assert kl["active_units"] == 16

    emb, meta = compute_latent_projection(z_mean, method="pca", random_state=42)
    assert emb.shape == (100, 2)
    assert 0.0 < meta["total_explained_variance"] <= 1.0


def test_filtering_metadata_matches_experiment_a():
    meta_path = REPO_ROOT / "outputs" / "filtered_experiment" / "data" / "candidate_metadata.csv"
    df = pd.read_csv(meta_path)
    out_df, summary = apply_filter_metadata(df, confidence_threshold=0.80, require_label_match=True)
    assert summary["total_candidates"] == 5000
    assert summary["total_accepted"] == 3985
    assert np.isclose(summary["retention_rate_pct"], 79.7)
    assert out_df["accepted"].sum() == 3985

    _, bal_summary = apply_filter_metadata(df, confidence_threshold=0.80, balance_per_class=True)
    counts = [v["accepted"] for v in bal_summary["per_class"].values()]
    assert len(set(counts)) == 1  # every class balanced equally

    sweep = sweep_confidence_thresholds(df)
    assert len(sweep) > 5


def test_registry_indexes_all_historical_experiments():
    idx = build_legacy_registry_index(repo_root=REPO_ROOT)
    run_ids = {r["run_id"] for r in idx["runs"]}
    assert "legacy_v1_archived" in run_ids
    assert "corrected_v2_seed42" in run_ids
    assert "exp_a_filtered_seed42" in run_ids
    assert "exp_b_5way_seed42" in run_ids

    legacy = next(r for r in idx["runs"] if r["run_id"] == "legacy_v1_archived")
    assert legacy["integrity_badge"] == "LEGACY_CONFOUNDED"

    m = compute_classification_metrics(np.array([0, 1, 2]), np.array([0, 2, 2]), num_classes=3)
    pairs = top_confusion_pairs(np.array(m["confusion_matrix"]))
    assert pairs[0] == {"true": 1, "predicted": 2, "count": 1}


def test_baseline_manifest_exists_and_intact():
    mf_path = REPO_ROOT / "registry" / "baseline_manifest.json"
    assert mf_path.is_file()
    mf = json.loads(mf_path.read_text(encoding="utf-8"))
    assert len(mf["files"]) >= 180
