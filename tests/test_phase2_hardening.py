"""Phase 2 hardening tests: cached generation, v1.1 manifest schema, per-seed isolation, UI checks."""

from __future__ import annotations

import glob
import json
from pathlib import Path
import numpy as np
import pandas as pd

from artifact_utils import (
    CORRECTED_VAE_FILES,
    EXP_A_CANDIDATE_FILES,
    requires_artifacts,
)
from vae_aug.config import PlatformConfig, load_platform_config
from vae_aug.generation.sampler import encode_per_class_latents, generate_from_cached_latents
from vae_aug.models.vae import build_vae
from vae_aug.pipelines import runner as runner_mod
from vae_aug.registry.manager import (
    build_legacy_registry_index,
    find_run_candidate_paths,
    find_run_vae_paths,
    get_run_label,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_cached_latent_generation_responds_to_all_parameters():
    _, enc, dec = build_vae(latent_dim=8)
    rng = np.random.default_rng(10)
    x = rng.random((60, 28, 28, 1), dtype=np.float32)
    y = np.repeat(np.arange(3, dtype=np.int64), 20)

    class_latents = encode_per_class_latents(enc, x, y, num_classes=3, batch_size=32)
    assert set(class_latents.keys()) == {0, 1, 2}
    assert class_latents[0].shape == (20, 8)

    base_i, base_l = generate_from_cached_latents(dec, class_latents, samples_per_class=4, noise_stddev=0.5, seed=42, target_classes=[0, 2])
    assert base_i.shape == (8, 28, 28, 1) and set(base_l.tolist()) == {0, 2}

    # Identical params -> bit-exact match
    same_i, _ = generate_from_cached_latents(dec, class_latents, samples_per_class=4, noise_stddev=0.5, seed=42, target_classes=[0, 2])
    assert np.array_equal(base_i, same_i)

    # Changed seed -> different images
    s_i, _ = generate_from_cached_latents(dec, class_latents, samples_per_class=4, noise_stddev=0.5, seed=99, target_classes=[0, 2])
    assert not np.allclose(base_i, s_i)

    # Changed noise -> different images
    n_i, _ = generate_from_cached_latents(dec, class_latents, samples_per_class=4, noise_stddev=1.2, seed=42, target_classes=[0, 2])
    assert not np.allclose(base_i, n_i)

    # Changed digits / per_class -> updated shape & labels
    d_i, d_l = generate_from_cached_latents(dec, class_latents, samples_per_class=3, noise_stddev=0.5, seed=42, target_classes=[1])
    assert d_i.shape == (3, 28, 28, 1) and d_l.tolist() == [1, 1, 1]

    # Legacy cap mode strictly caps source pool
    cap_i, _ = generate_from_cached_latents(dec, class_latents, samples_per_class=4, noise_stddev=0.5, seed=42, use_full_pool=False, legacy_pool_cap=3, target_classes=[0, 2])
    assert not np.allclose(base_i, cap_i)


def test_runner_v11_manifest_and_per_seed_isolation(tmp_path: Path, monkeypatch):
    rng = np.random.default_rng(7)
    x_tr = rng.random((120, 28, 28, 1), dtype=np.float32)
    y_tr = np.repeat(np.arange(10, dtype=np.int64), 12)
    x_te = rng.random((40, 28, 28, 1), dtype=np.float32)
    y_te = np.repeat(np.arange(10, dtype=np.int64), 4)

    monkeypatch.setattr(runner_mod, "load_mnist_normalized", lambda: ((x_tr, y_tr), (x_te, y_te)))

    cfg = load_platform_config()
    # Adjust tiny val_size for synthetic test
    small_cfg = PlatformConfig(
        random_seed=42,
        enable_op_determinism=True,
        paths=cfg.paths,
        dataset=type(cfg.dataset)(image_shape=(28, 28, 1), num_classes=10, val_size=20, stratified=True),
        vae=type(cfg.vae)(latent_dim=8, beta=1.0, epochs=1, batch_size=32, learning_rate=0.001, shuffle=True),
        sampling=type(cfg.sampling)(synthetic_per_class=2, noise_mean=0.0, noise_stddev=0.5, use_full_pool=True, legacy_pool_cap_per_class=2, interpolation_steps=5),
        filtering=type(cfg.filtering)(confidence_threshold=0.1, require_label_match=False, balance_per_class=False),
        cnn=type(cfg.cnn)(epochs=1, batch_size=32, dropout_rate=0.1, optimizer="adam", loss="sparse_categorical_crossentropy", use_best_val_checkpoint=False, step_matched=True),
        traditional_aug=cfg.traditional_aug,
        statistics=type(cfg.statistics)(mcnemar_exact=True, significance_alpha=0.05, bootstrap_samples=50),
    )

    res = runner_mod.run_controlled_experiment(
        cfg=small_cfg,
        seeds=[42, 43],
        variants=["A", "C"],
        run_prefix="p2test",
        runs_dir=tmp_path / "runs",
        smoke_test=False,
    )
    mf = res["manifest"]
    assert mf["schema_version"] in ("1.1", "1.2")
    assert mf["is_archived"] is False
    assert "mcnemar_rows" in mf and len(mf["mcnemar_rows"]) == 1
    assert "data_files" in mf and "all_candidate_images" in mf["data_files"]
    assert "multiseed_paired_tests" in mf and "C_vs_A" in mf["multiseed_paired_tests"]
    assert set(mf["per_seed_results"].keys()) == {"42", "43"}

    # Confirm BOTH seeds have separate model & data files on disk
    for s in ("42", "43"):
        s_dir = res["run_dir"] / "seeds" / f"seed_{s}"
        assert (s_dir / "models" / "variant_a.keras").is_file()
        assert (s_dir / "models" / "variant_c.keras").is_file()
        assert (s_dir / "models" / "vae_encoder.keras").is_file()
        assert (s_dir / "data" / "variant_a_preds.npy").is_file()
        assert (s_dir / "data" / "candidate_metadata.csv").is_file()
        assert len(mf["per_seed_results"][s]["mcnemar_rows"]) == 1


def test_registry_selector_helpers_and_archive_labels():
    idx = build_legacy_registry_index(repo_root=REPO_ROOT)
    by_id = {r["run_id"]: r for r in idx["runs"]}
    assert "[ARCHIVED · CONFOUNDED]" in get_run_label(by_id["legacy_v1_archived"])
    assert "[ARCHIVED]" in get_run_label(by_id["corrected_v2_seed42"])
    assert get_run_label({"run_id": "x", "display_name": "New", "read_only": False, "integrity_badge": "MULTI_SEED_VERIFIED"}).startswith("[NEW · MULTI-SEED]")


@requires_artifacts(*CORRECTED_VAE_FILES, *EXP_A_CANDIDATE_FILES)
def test_registry_selector_finds_local_run_artifacts():
    idx = build_legacy_registry_index(repo_root=REPO_ROOT)
    by_id = {r["run_id"]: r for r in idx["runs"]}
    assert find_run_vae_paths(by_id["corrected_v2_seed42"], repo_root=REPO_ROOT) is not None
    assert find_run_candidate_paths(by_id["exp_a_filtered_seed42"], repo_root=REPO_ROOT) is not None


def test_vectorized_confusion_matrix_matches_iterrows():
    meta_path = REPO_ROOT / "outputs" / "filtered_experiment" / "data" / "candidate_metadata.csv"
    df = pd.read_csv(meta_path)
    cm_vec = np.zeros((10, 10), dtype=np.int64)
    np.add.at(cm_vec, (df["assigned_label"].to_numpy(dtype=np.int64), df["predicted_label"].to_numpy(dtype=np.int64)), 1)

    cm_loop = np.zeros((10, 10), dtype=np.int64)
    for _, row in df.head(500).iterrows():
        cm_loop[int(row["assigned_label"]), int(row["predicted_label"])] += 1
    cm_vec_500 = np.zeros((10, 10), dtype=np.int64)
    np.add.at(cm_vec_500, (df.head(500)["assigned_label"].to_numpy(dtype=np.int64), df.head(500)["predicted_label"].to_numpy(dtype=np.int64)), 1)
    assert np.array_equal(cm_vec_500, cm_loop)
    assert cm_vec.sum() == len(df)


def test_no_deprecated_use_container_width_in_app():
    hits = []
    for p in sorted(glob.glob(str(REPO_ROOT / "app" / "**" / "*.py"), recursive=True)):
        txt = Path(p).read_text(encoding="utf-8")
        if "use_container_width" in txt:
            hits.append(p)
    assert hits == [], f"Deprecated use_container_width found in: {hits}"
