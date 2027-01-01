"""Phase 3.1 isolated contract-hardening tests."""

from __future__ import annotations

import json
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from scipy.linalg import sqrtm

from artifact_utils import CORRECTED_VAE_FILES, requires_artifacts
from vae_aug.config import (
    CNNConfig,
    DatasetConfig,
    FilteringConfig,
    SamplingConfig,
    StatsConfig,
    TraditionalAugConfig,
    VAEConfig,
    load_platform_config,
)
from vae_aug.data.augmentation import build_deterministic_dataset
from vae_aug.evaluation.generative import compute_frechet_distance
from vae_aug.generation.filtering import apply_filter_metadata
from vae_aug.generation.sampler import (
    generate_class_conditioned_samples,
    generate_from_cached_latents,
    infer_image_shape,
    infer_latent_dim,
    interpolate_latents,
    reconstruct_images,
    sample_from_prior,
    traverse_latent_dimension,
)
from vae_aug.models.vae import build_vae, load_legacy_keras_model
from vae_aug.pipelines import runner as runner_mod

REPO_ROOT = Path(__file__).resolve().parents[1]


# --- M2: Configuration Validation ---
def test_config_rejects_invalid_values():
    with pytest.raises(ValueError):
        VAEConfig(epochs=0)
    with pytest.raises(ValueError):
        VAEConfig(epochs=-5)
    with pytest.raises(ValueError):
        VAEConfig(latent_dim=0)
    with pytest.raises(ValueError):
        VAEConfig(beta=-0.1)
    with pytest.raises(ValueError):
        VAEConfig(batch_size=0)
    with pytest.raises(ValueError):
        VAEConfig(learning_rate=0.0)
    with pytest.raises(ValueError):
        FilteringConfig(confidence_threshold=1.5)
    with pytest.raises(ValueError):
        FilteringConfig(confidence_threshold=-0.1)
    with pytest.raises(ValueError):
        DatasetConfig(val_size=0)
    with pytest.raises(ValueError):
        DatasetConfig(image_shape=(28, 0, 1))
    with pytest.raises(ValueError):
        DatasetConfig(num_classes=1)
    with pytest.raises(ValueError):
        CNNConfig(epochs=0)
    with pytest.raises(ValueError):
        CNNConfig(dropout_rate=1.0)
    with pytest.raises(ValueError):
        SamplingConfig(noise_stddev=-0.5)
    with pytest.raises(ValueError):
        StatsConfig(significance_alpha=1.0)
    # Valid default config stays compatible
    cfg = load_platform_config()
    assert cfg.vae.latent_dim == 16 and cfg.filtering.confidence_threshold == 0.80


# --- H2: Filtering Validation ---
def test_filtering_strict_entropy_and_threshold_validation():
    exp_a_csv = REPO_ROOT / "outputs" / "filtered_experiment" / "data" / "candidate_metadata.csv"
    df_legacy = pd.read_csv(exp_a_csv)

    # Historical behavior preserved when max_entropy is None
    _, summary = apply_filter_metadata(df_legacy, confidence_threshold=0.80)
    assert summary["total_accepted"] == 3985

    # Missing predictive_entropy MUST raise when max_entropy is supplied
    with pytest.raises(ValueError, match="predictive_entropy"):
        apply_filter_metadata(df_legacy, confidence_threshold=0.80, max_entropy=0.5)

    # Invalid threshold ranges
    with pytest.raises(ValueError, match="confidence_threshold"):
        apply_filter_metadata(df_legacy, confidence_threshold=1.2)
    with pytest.raises(ValueError, match="confidence_threshold"):
        apply_filter_metadata(df_legacy, confidence_threshold=-0.05)

    # Negative entropy threshold
    df_with_ent = df_legacy.copy()
    df_with_ent["predictive_entropy"] = 0.25
    with pytest.raises(ValueError, match="max_entropy"):
        apply_filter_metadata(df_with_ent, confidence_threshold=0.80, max_entropy=-0.1)

    # Duplicate / NaN candidate_index rejected
    df_dup = df_legacy.head(5).copy()
    df_dup.loc[1, "candidate_index"] = 0
    with pytest.raises(ValueError, match="duplicate"):
        apply_filter_metadata(df_dup, confidence_threshold=0.80)

    df_nan = df_legacy.head(5).copy()
    df_nan["candidate_index"] = df_nan["candidate_index"].astype(float)
    df_nan.loc[0, "candidate_index"] = np.nan
    with pytest.raises(ValueError, match="missing"):
        apply_filter_metadata(df_nan, confidence_threshold=0.80)


# --- M7: Fréchet Distance (no deprecated disp=False, numerical parity) ---
def test_frechet_distance_parity_and_no_disp_deprecation():
    rng = np.random.default_rng(12)
    x = rng.normal(0.0, 1.0, size=(60, 16))
    y = rng.normal(0.25, 1.1, size=(60, 16))
    eps = 1e-6

    # Reference formula (old logic)
    mu1, mu2 = x.mean(axis=0), y.mean(axis=0)
    s1 = np.cov(x, rowvar=False) + np.eye(16) * eps
    s2 = np.cov(y, rowvar=False) + np.eye(16) * eps
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        cm, _ = sqrtm(s1 @ s2, disp=False)
    cm = cm.real if np.iscomplexobj(cm) else cm
    expected = max(0.0, float((mu1 - mu2) @ (mu1 - mu2) + np.trace(s1 + s2 - 2.0 * cm)))

    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter("always", DeprecationWarning)
        actual = compute_frechet_distance(x, y, eps=eps)
    disp_warns = [w for w in ws if "disp" in str(w.message)]
    assert disp_warns == []
    assert np.isclose(actual, expected, atol=1e-10)

    # Identical distributions -> ~0
    assert compute_frechet_distance(x, x) < 1e-4

    # Singular rank-deficient features stay finite & non-negative
    xs = np.maximum(rng.normal(0.0, 1.0, size=(40, 12)), 0.0)
    xs[:, 0] = 0.0
    ys = np.maximum(rng.normal(0.1, 1.0, size=(40, 12)), 0.0)
    ys[:, 0] = 0.0
    fid_s = compute_frechet_distance(xs, ys)
    assert np.isfinite(fid_s) and fid_s >= 0.0

    # Dimension mismatch rejected
    with pytest.raises(ValueError):
        compute_frechet_distance(x, y[:, :8])


# --- H1: Runner Validation, Seed Protection, Interrupted Run Handling ---
def test_runner_rejects_invalid_variants_and_seeds(tmp_path: Path):
    cfg = load_platform_config()
    with pytest.raises(ValueError, match="Unsupported variant"):
        runner_mod.run_controlled_experiment(cfg, seeds=[42], variants=["A", "Z"], runs_dir=tmp_path)
    with pytest.raises(ValueError, match="Duplicate variants"):
        runner_mod.run_controlled_experiment(cfg, seeds=[42], variants=["A", "A"], runs_dir=tmp_path)
    with pytest.raises(ValueError, match="empty"):
        runner_mod.run_controlled_experiment(cfg, seeds=[], variants=["A"], runs_dir=tmp_path)
    with pytest.raises(ValueError, match="Duplicate seeds"):
        runner_mod.run_controlled_experiment(cfg, seeds=[42, 42], variants=["A"], runs_dir=tmp_path)
    with pytest.raises(ValueError, match="variants must not be empty"):
        runner_mod.run_controlled_experiment(cfg, seeds=[42], variants=[], runs_dir=tmp_path)
    # Invalid calls must leave zero orphaned run directories
    assert list(tmp_path.iterdir()) == []


def test_runner_interrupted_run_writes_failed_manifest(tmp_path: Path, monkeypatch):
    def _boom():
        raise RuntimeError("simulated dataset failure")

    monkeypatch.setattr(runner_mod, "load_mnist_normalized", _boom)
    cfg = load_platform_config()
    with pytest.raises(RuntimeError, match="simulated dataset failure"):
        runner_mod.run_controlled_experiment(cfg, seeds=[42], variants=["A"], runs_dir=tmp_path, smoke_test=True)

    run_dirs = [p for p in tmp_path.iterdir() if p.is_dir()]
    assert len(run_dirs) == 1
    assert not (run_dirs[0] / "manifest.json").exists()
    failed = json.loads((run_dirs[0] / "failed_manifest.json").read_text(encoding="utf-8"))
    assert failed["status"] == "FAILED"
    assert failed["integrity_badge"] == "FAILED_RUN"
    assert failed["error"]["type"] == "RuntimeError"


def test_runner_existing_seed_dir_protection(tmp_path: Path, monkeypatch):
    rng = np.random.default_rng(1)
    x_tr = rng.random((40, 28, 28, 1), dtype=np.float32)
    y_tr = np.repeat(np.arange(10, dtype=np.int64), 4)
    x_te = rng.random((20, 28, 28, 1), dtype=np.float32)
    y_te = np.repeat(np.arange(10, dtype=np.int64), 2)
    monkeypatch.setattr(runner_mod, "load_mnist_normalized", lambda: ((x_tr, y_tr), (x_te, y_te)))

    fixed_run = tmp_path / "fixed_run"
    (fixed_run / "seeds" / "seed_42").mkdir(parents=True)
    monkeypatch.setattr(runner_mod, "create_new_run_dir", lambda *_a, **_kw: fixed_run)

    cfg = load_platform_config()
    small_cfg = type(cfg)(
        random_seed=42,
        enable_op_determinism=True,
        paths=cfg.paths,
        dataset=DatasetConfig(image_shape=(28, 28, 1), num_classes=10, val_size=10, stratified=True),
        vae=VAEConfig(latent_dim=8, epochs=1, batch_size=16),
        sampling=SamplingConfig(synthetic_per_class=1),
        filtering=FilteringConfig(confidence_threshold=0.5),
        cnn=CNNConfig(epochs=1, batch_size=16),
        traditional_aug=cfg.traditional_aug,
        statistics=StatsConfig(bootstrap_samples=20),
    )
    with pytest.raises(FileExistsError, match="will not be overwritten"):
        runner_mod.run_controlled_experiment(small_cfg, seeds=[42], variants=["A"], runs_dir=tmp_path)


def test_runner_dataset_fit_emits_no_shuffle_warning(tmp_path: Path, monkeypatch):
    rng = np.random.default_rng(3)
    x_tr = rng.random((60, 28, 28, 1), dtype=np.float32)
    y_tr = np.repeat(np.arange(10, dtype=np.int64), 6)
    x_te = rng.random((20, 28, 28, 1), dtype=np.float32)
    y_te = np.repeat(np.arange(10, dtype=np.int64), 2)
    monkeypatch.setattr(runner_mod, "load_mnist_normalized", lambda: ((x_tr, y_tr), (x_te, y_te)))

    cfg = load_platform_config()
    small_cfg = type(cfg)(
        random_seed=42,
        enable_op_determinism=True,
        paths=cfg.paths,
        dataset=DatasetConfig(image_shape=(28, 28, 1), num_classes=10, val_size=20, stratified=True),
        vae=VAEConfig(latent_dim=8, epochs=1, batch_size=16),
        sampling=SamplingConfig(synthetic_per_class=2),
        filtering=FilteringConfig(confidence_threshold=0.5),
        cnn=CNNConfig(epochs=1, batch_size=16),
        traditional_aug=cfg.traditional_aug,
        statistics=StatsConfig(bootstrap_samples=20),
    )
    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter("always", UserWarning)
        res = runner_mod.run_controlled_experiment(small_cfg, seeds=[42], variants=["A", "B"], runs_dir=tmp_path)
    shuffle_warns = [w for w in ws if "shuffle=True" in str(w.message)]
    assert shuffle_warns == []
    assert res["manifest"]["status"] == "COMPLETED"


# --- L1: Dynamic Latent Dimensions & Legacy MNIST 16D Compatibility ---
def test_sampler_dynamic_latent_dim_and_validation():
    _, enc8, dec8 = build_vae(latent_dim=8)
    _, enc16, dec16 = build_vae(latent_dim=16)

    assert infer_latent_dim(dec8) == 8
    assert infer_latent_dim(dec16) == 16

    # Automatic latent_dim inference
    imgs8, lat8 = sample_from_prior(dec8, num_samples=3, latent_dim=None, seed=42)
    assert imgs8.shape == (3, 28, 28, 1) and lat8.shape == (3, 8)

    # Mismatched explicit latent_dim or encoder/decoder rejected
    with pytest.raises(ValueError, match="does not match"):
        sample_from_prior(dec8, num_samples=3, latent_dim=16)
    with pytest.raises(ValueError, match="does not match"):
        generate_class_conditioned_samples(enc16, dec8, np.zeros((4, 28, 28, 1), dtype=np.float32), np.zeros(4, dtype=np.int64), samples_per_class=2, num_classes=1)
    with pytest.raises(ValueError, match="expected \\(N, 8\\)"):
        generate_from_cached_latents(dec8, {0: np.zeros((3, 16), dtype=np.float32)}, samples_per_class=2, num_classes=1)
    with pytest.raises(ValueError, match="out of range"):
        traverse_latent_dimension(dec8, np.zeros(8, dtype=np.float32), dim=8)

    # Interpolation & traversal work cleanly on 8D VAE
    x = np.random.default_rng(0).random((2, 28, 28, 1), dtype=np.float32)
    inter, _ = interpolate_latents(enc8, dec8, x[0], x[1], steps=4)
    assert inter.shape == (4, 28, 28, 1)


@requires_artifacts(*CORRECTED_VAE_FILES)
def test_sampler_legacy_16d_mnist_checkpoint_compatibility():
    # Existing legacy 16D MNIST checkpoint compatibility (read-only)
    enc_leg = load_legacy_keras_model(str(REPO_ROOT / "outputs" / "corrected_experiment" / "models" / "vae_encoder.keras"))
    dec_leg = load_legacy_keras_model(str(REPO_ROOT / "outputs" / "corrected_experiment" / "models" / "vae_decoder.keras"))
    assert infer_latent_dim(dec_leg) == 16
    l_imgs, l_lat = sample_from_prior(dec_leg, num_samples=2, latent_dim=None, seed=42)
    assert l_imgs.shape == (2, 28, 28, 1) and l_lat.shape == (2, 16)
    assert enc_leg is not None


# ==============================================================================
# PHASE 3.1.2 — TARGETED RELIABILITY CORRECTION TESTS
# ==============================================================================


def _make_small_runner_env(monkeypatch):
    rng = np.random.default_rng(7)
    x_tr = rng.random((60, 28, 28, 1), dtype=np.float32)
    y_tr = np.repeat(np.arange(10, dtype=np.int64), 6)
    x_te = rng.random((20, 28, 28, 1), dtype=np.float32)
    y_te = np.repeat(np.arange(10, dtype=np.int64), 2)
    monkeypatch.setattr(runner_mod, "load_mnist_normalized", lambda: ((x_tr, y_tr), (x_te, y_te)))
    cfg = load_platform_config()
    return type(cfg)(
        random_seed=42,
        enable_op_determinism=True,
        paths=cfg.paths,
        dataset=DatasetConfig(image_shape=(28, 28, 1), num_classes=10, val_size=20, stratified=True),
        vae=VAEConfig(latent_dim=8, epochs=1, batch_size=16),
        sampling=SamplingConfig(synthetic_per_class=2),
        filtering=FilteringConfig(confidence_threshold=0.5),
        cnn=CNNConfig(epochs=1, batch_size=16),
        traditional_aug=cfg.traditional_aug,
        statistics=StatsConfig(bootstrap_samples=20),
    )


# --- R-H1 / R-H2: Runner Failure Safety & Atomic Manifest Lifecycle ---
def test_atomic_json_write_cleans_up_temp_files(tmp_path: Path, monkeypatch):
    target = tmp_path / "manifest.json"
    runner_mod._write_json_atomic(target, {"status": "COMPLETED", "value": 123})
    assert json.loads(target.read_text(encoding="utf-8")) == {"status": "COMPLETED", "value": 123}
    assert list(tmp_path.glob("*.tmp")) == []

    def _fail_replace(_src, _dst):
        raise OSError("simulated replace failure")

    monkeypatch.setattr(runner_mod.os, "replace", _fail_replace)
    with pytest.raises(OSError, match="simulated replace failure"):
        runner_mod._write_json_atomic(tmp_path / "other.json", {"status": "FAILED"})
    assert list(tmp_path.glob("*.tmp")) == []
    assert not (tmp_path / "other.json").exists()


def test_runner_auto_index_true_false_and_index_failure(tmp_path: Path, monkeypatch):
    small_cfg = _make_small_runner_env(monkeypatch)
    index_calls = []

    def _record_index(repo_root=None):
        index_calls.append(repo_root)

    monkeypatch.setattr(runner_mod, "write_registry_index", _record_index)

    # auto_index=False -> write_registry_index NOT called
    res_no_idx = runner_mod.run_controlled_experiment(
        small_cfg, seeds=[42], variants=["A"], runs_dir=tmp_path, auto_index=False
    )
    assert index_calls == []
    assert res_no_idx["manifest"]["status"] == "COMPLETED"
    assert (res_no_idx["run_dir"] / "manifest.json").exists()
    assert not (res_no_idx["run_dir"] / "failed_manifest.json").exists()
    assert "index_error" not in res_no_idx

    # auto_index=True -> write_registry_index called once
    res_idx = runner_mod.run_controlled_experiment(
        small_cfg, seeds=[42], variants=["A"], runs_dir=tmp_path, auto_index=True
    )
    assert len(index_calls) == 1
    assert res_idx["manifest"]["status"] == "COMPLETED"
    assert not (res_idx["run_dir"] / "failed_manifest.json").exists()
    assert "index_error" not in res_idx

    # auto_index failure MUST NOT turn COMPLETED run into FAILED
    def _boom_index(repo_root=None):
        raise RuntimeError("index disk full")

    monkeypatch.setattr(runner_mod, "write_registry_index", _boom_index)
    res_idx_err = runner_mod.run_controlled_experiment(
        small_cfg, seeds=[42], variants=["A"], runs_dir=tmp_path, auto_index=True
    )
    assert res_idx_err["manifest"]["status"] == "COMPLETED"
    assert (res_idx_err["run_dir"] / "manifest.json").exists()
    assert not (res_idx_err["run_dir"] / "failed_manifest.json").exists()
    assert "RuntimeError: index disk full" in res_idx_err["index_error"]


def test_runner_completion_notification_failure_keeps_completed(tmp_path: Path, monkeypatch):
    small_cfg = _make_small_runner_env(monkeypatch)

    def _bad_cb(msg: str, _pct: float):
        if msg == "Complete!":
            raise RuntimeError("UI websocket closed")

    res = runner_mod.run_controlled_experiment(
        small_cfg, seeds=[42], variants=["A"], runs_dir=tmp_path, progress_cb=_bad_cb
    )
    assert res["manifest"]["status"] == "COMPLETED"
    assert (res["run_dir"] / "manifest.json").exists()
    assert not (res["run_dir"] / "failed_manifest.json").exists()


def test_runner_keyboard_interrupt_and_system_exit(tmp_path: Path, monkeypatch):
    cfg = load_platform_config()

    # KeyboardInterrupt writes INTERRUPTED manifest and re-raises
    def _kb():
        raise KeyboardInterrupt("user cancelled")

    monkeypatch.setattr(runner_mod, "load_mnist_normalized", _kb)
    kb_dir = tmp_path / "kb"
    kb_dir.mkdir()
    with pytest.raises(KeyboardInterrupt):
        runner_mod.run_controlled_experiment(cfg, seeds=[42], variants=["A"], runs_dir=kb_dir, smoke_test=True)
    run_dirs = [p for p in kb_dir.iterdir() if p.is_dir()]
    assert len(run_dirs) == 1
    assert not (run_dirs[0] / "manifest.json").exists()
    failed = json.loads((run_dirs[0] / "failed_manifest.json").read_text(encoding="utf-8"))
    assert failed["status"] == "INTERRUPTED"
    assert failed["integrity_badge"] == "INTERRUPTED_RUN"

    # SystemExit propagates untouched without writing failed_manifest.json
    def _sysexit():
        raise SystemExit(3)

    monkeypatch.setattr(runner_mod, "load_mnist_normalized", _sysexit)
    se_dir = tmp_path / "se"
    se_dir.mkdir()
    with pytest.raises(SystemExit) as exc_info:
        runner_mod.run_controlled_experiment(cfg, seeds=[42], variants=["A"], runs_dir=se_dir, smoke_test=True)
    assert exc_info.value.code == 3
    se_runs = [p for p in se_dir.iterdir() if p.is_dir()]
    assert len(se_runs) == 1
    assert not (se_runs[0] / "manifest.json").exists()
    assert not (se_runs[0] / "failed_manifest.json").exists()


def test_runner_invalid_val_size_and_failure_manifest_write_error(tmp_path: Path, monkeypatch):
    small_cfg = _make_small_runner_env(monkeypatch)
    bad_val_cfg = type(small_cfg)(
        random_seed=42,
        enable_op_determinism=True,
        paths=small_cfg.paths,
        dataset=DatasetConfig(image_shape=(28, 28, 1), num_classes=10, val_size=60, stratified=True),
        vae=small_cfg.vae,
        sampling=small_cfg.sampling,
        filtering=small_cfg.filtering,
        cnn=small_cfg.cnn,
        traditional_aug=small_cfg.traditional_aug,
        statistics=small_cfg.statistics,
    )
    with pytest.raises(ValueError, match="strictly smaller"):
        runner_mod.run_controlled_experiment(bad_val_cfg, seeds=[42], variants=["A"], runs_dir=tmp_path)
    run_dirs = [p for p in tmp_path.iterdir() if p.is_dir()]
    assert len(run_dirs) == 1
    assert not (run_dirs[0] / "manifest.json").exists()
    assert (run_dirs[0] / "failed_manifest.json").exists()

    # Original exception MUST NOT be masked if writing failed_manifest.json raises OSError
    def _boom_data():
        raise RuntimeError("primary failure")

    def _boom_write(_path, _payload):
        raise OSError("disk read-only")

    monkeypatch.setattr(runner_mod, "load_mnist_normalized", _boom_data)
    monkeypatch.setattr(runner_mod, "_write_json_atomic", _boom_write)
    with pytest.raises(RuntimeError, match="primary failure"):
        runner_mod.run_controlled_experiment(small_cfg, seeds=[42], variants=["A"], runs_dir=tmp_path, smoke_test=True)


def test_runner_existing_completed_manifest_protected(tmp_path: Path, monkeypatch):
    small_cfg = _make_small_runner_env(monkeypatch)
    fixed_run = tmp_path / "already_done"
    fixed_run.mkdir(parents=True)
    completed = fixed_run / "manifest.json"
    completed.write_text(json.dumps({"status": "COMPLETED"}), encoding="utf-8")
    monkeypatch.setattr(runner_mod, "create_new_run_dir", lambda *_a, **_kw: fixed_run)

    with pytest.raises(FileExistsError, match="Completed manifest already exists"):
        runner_mod.run_controlled_experiment(small_cfg, seeds=[42], variants=["A"], runs_dir=tmp_path)
    assert not (fixed_run / "failed_manifest.json").exists()
    assert json.loads(completed.read_text(encoding="utf-8"))["status"] == "COMPLETED"


def test_deterministic_dataset_shuffle_order():
    x = np.arange(10, dtype=np.float32).reshape(10, 1, 1, 1)
    y = np.arange(10, dtype=np.int64)
    ds1 = build_deterministic_dataset(x, y, batch_size=10, seed=42)
    ds2 = build_deterministic_dataset(x, y, batch_size=10, seed=42)
    order1 = np.concatenate([yb.numpy() for _, yb in ds1]).tolist()
    order2 = np.concatenate([yb.numpy() for _, yb in ds2]).tolist()
    assert order1 == order2
    assert sorted(order1) == list(range(10))
    assert order1 != list(range(10))


# --- R-M1: Non-Finite Config, TraditionalAugConfig & YAML Loading ---
@pytest.mark.parametrize("bad_val", [float("nan"), float("inf"), float("-inf")])
def test_config_rejects_non_finite_values(bad_val: float):
    with pytest.raises(ValueError, match="finite"):
        VAEConfig(beta=bad_val)
    with pytest.raises(ValueError, match="finite"):
        VAEConfig(learning_rate=bad_val)
    with pytest.raises(ValueError, match="finite"):
        SamplingConfig(noise_mean=bad_val)
    with pytest.raises(ValueError, match="finite"):
        SamplingConfig(noise_stddev=bad_val)
    with pytest.raises(ValueError, match="finite"):
        FilteringConfig(confidence_threshold=bad_val)
    with pytest.raises(ValueError, match="finite"):
        CNNConfig(dropout_rate=bad_val)
    with pytest.raises(ValueError, match="finite"):
        StatsConfig(significance_alpha=bad_val)
    with pytest.raises(ValueError, match="finite"):
        TraditionalAugConfig(rotation_factor=bad_val)
    with pytest.raises(ValueError, match="finite"):
        TraditionalAugConfig(translation_height_factor=bad_val)
    with pytest.raises(ValueError, match="finite"):
        TraditionalAugConfig(translation_width_factor=bad_val)
    with pytest.raises(ValueError, match="finite"):
        TraditionalAugConfig(zoom_factor=(bad_val, 0.05))
    with pytest.raises(ValueError, match="finite"):
        TraditionalAugConfig(zoom_factor=(-0.05, bad_val))
    with pytest.raises(ValueError, match="finite"):
        TraditionalAugConfig(fill_value=bad_val)


def test_traditional_aug_and_yaml_config_validation(tmp_path: Path):
    with pytest.raises(ValueError, match="rotation_factor"):
        TraditionalAugConfig(rotation_factor=-0.1)
    with pytest.raises(ValueError, match="translation"):
        TraditionalAugConfig(translation_height_factor=-0.01)
    with pytest.raises(ValueError, match="translation"):
        TraditionalAugConfig(translation_width_factor=-0.01)
    with pytest.raises(ValueError, match="pair"):
        TraditionalAugConfig(zoom_factor=(0.1,))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="inverted"):
        TraditionalAugConfig(zoom_factor=(0.2, -0.1))
    with pytest.raises(ValueError, match="fill_mode"):
        TraditionalAugConfig(fill_mode="invalid_mode")

    # Invalid YAML raises ValueError via load_platform_config
    bad_dir = tmp_path / "bad_cfg"
    bad_dir.mkdir()
    (bad_dir / "vae.yaml").write_text("vae:\n  latent_dim: 16\n  beta: .nan\n", encoding="utf-8")
    with pytest.raises(ValueError, match="finite"):
        load_platform_config(configs_dir=bad_dir)

    # Valid existing YAML configs remain compatible
    cfg = load_platform_config()
    assert cfg.traditional_aug.fill_mode in ("constant", "reflect", "wrap", "nearest")
    assert cfg.traditional_aug.zoom_factor[0] <= cfg.traditional_aug.zoom_factor[1]


# --- R-M2 / R-M3: Sampler Shape, Mode, Pool Cap & Reconstruction Validation ---
def test_sampler_shape_inference_interpolation_and_reconstruction_validation():
    class DummyListLatent:
        input_shape = [(None, 16)]

    assert infer_latent_dim(DummyListLatent()) == 16

    class DummyFlat:
        input_shape = (None, 784)
        output_shape = (None, 10)

    with pytest.raises(ValueError, match="3D image shape"):
        infer_image_shape(DummyFlat())

    _, enc8, dec8 = build_vae(latent_dim=8)
    x = np.random.default_rng(1).random((2, 28, 28, 1), dtype=np.float32)

    with pytest.raises(ValueError, match="Unsupported interpolation mode"):
        interpolate_latents(enc8, dec8, x[0], x[1], steps=4, mode="bogus")

    with pytest.raises(ValueError, match="do not match expected shape"):
        interpolate_latents(enc8, dec8, np.zeros((14, 14, 1), dtype=np.float32), x[1], steps=4)

    with pytest.raises(ValueError, match="legacy_pool_cap"):
        generate_from_cached_latents(dec8, {0: np.zeros((3, 8), dtype=np.float32)}, samples_per_class=2, num_classes=1, legacy_pool_cap=0)

    with pytest.raises(ValueError, match="legacy_pool_cap"):
        generate_class_conditioned_samples(enc8, dec8, x, np.zeros(2, dtype=np.int64), samples_per_class=1, num_classes=1, legacy_pool_cap=-1)

    with pytest.raises(ValueError, match="4D array"):
        reconstruct_images(enc8, dec8, x[0])

    with pytest.raises(ValueError, match="does not match encoder expected shape"):
        reconstruct_images(enc8, dec8, np.zeros((2, 16, 16, 1), dtype=np.float32))


# --- R-M4: Filtering Boundaries, Column/Value Validation & Entropy Rejection ---
def test_filtering_boundaries_data_validation_and_entropy_rejection():
    df = pd.DataFrame(
        {
            "candidate_index": [0, 1, 2, 3],
            "assigned_label": [0, 1, 2, 3],
            "assigned_confidence": [0.95, 0.85, 0.50, 1.00],
            "label_matches": [True, True, True, False],
            "predictive_entropy": [0.10, 0.60, 0.20, 0.00],
        }
    )

    # Boundary values: confidence_threshold = 0.0, 1.0, max_entropy = 0.0
    _, s0 = apply_filter_metadata(df, confidence_threshold=0.0, require_label_match=False)
    assert s0["total_accepted"] == 4
    _, s1 = apply_filter_metadata(df, confidence_threshold=1.0, require_label_match=False)
    assert s1["total_accepted"] == 1
    _, se0 = apply_filter_metadata(df, confidence_threshold=0.0, require_label_match=False, max_entropy=0.0)
    assert se0["total_accepted"] == 1

    # Actual max_entropy rejection (row 1 has entropy 0.60 > 0.30)
    out_ent, s_ent = apply_filter_metadata(df, confidence_threshold=0.80, require_label_match=True, max_entropy=0.30)
    assert s_ent["total_accepted"] == 1
    assert out_ent["accepted"].tolist() == [True, False, False, False]

    # Empty DataFrame with valid columns succeeds
    empty_df = df.iloc[0:0].copy()
    out_empty, s_empty = apply_filter_metadata(empty_df, confidence_threshold=0.80, max_entropy=0.5)
    assert len(out_empty) == 0 and s_empty["total_accepted"] == 0

    # Missing label_matches raises when require_label_match=True, allowed when False
    df_no_lm = df.drop(columns=["label_matches"])
    with pytest.raises(ValueError, match="label_matches"):
        apply_filter_metadata(df_no_lm, confidence_threshold=0.80, require_label_match=True)
    _, s_no_lm = apply_filter_metadata(df_no_lm, confidence_threshold=0.80, require_label_match=False)
    assert s_no_lm["total_accepted"] == 3

    # Negative candidate_index rejected
    df_neg = df.copy()
    df_neg.loc[0, "candidate_index"] = -1
    with pytest.raises(ValueError, match="negative"):
        apply_filter_metadata(df_neg, confidence_threshold=0.80)

    # Invalid assigned_label (NaN, float dtype, out-of-range)
    df_lbl_nan = df.copy()
    df_lbl_nan["assigned_label"] = df_lbl_nan["assigned_label"].astype(float)
    df_lbl_nan.loc[0, "assigned_label"] = np.nan
    with pytest.raises(ValueError, match="assigned_label"):
        apply_filter_metadata(df_lbl_nan, confidence_threshold=0.80)

    df_lbl_flt = df.copy()
    df_lbl_flt["assigned_label"] = df_lbl_flt["assigned_label"].astype(float)
    with pytest.raises(ValueError, match="integer dtype"):
        apply_filter_metadata(df_lbl_flt, confidence_threshold=0.80)

    df_lbl_oob = df.copy()
    df_lbl_oob.loc[0, "assigned_label"] = 10
    with pytest.raises(ValueError, match="within"):
        apply_filter_metadata(df_lbl_oob, confidence_threshold=0.80, num_classes=10)

    # Invalid assigned_confidence (NaN, Inf, out-of-range)
    for bad_conf in [np.nan, np.inf, -0.01, 1.01]:
        df_c = df.copy()
        df_c.loc[0, "assigned_confidence"] = bad_conf
        with pytest.raises(ValueError, match="assigned_confidence"):
            apply_filter_metadata(df_c, confidence_threshold=0.80)


# --- R-L1: Fréchet Distance Minimum Sample Validation ---
def test_frechet_distance_rejects_insufficient_samples():
    one = np.zeros((1, 8), dtype=np.float64)
    two = np.ones((2, 8), dtype=np.float64)
    empty = np.empty((0, 8), dtype=np.float64)

    with pytest.raises(ValueError, match="at least 2 samples"):
        compute_frechet_distance(one, two)
    with pytest.raises(ValueError, match="at least 2 samples"):
        compute_frechet_distance(two, one)
    with pytest.raises(ValueError, match="at least 2 samples"):
        compute_frechet_distance(empty, two)
    with pytest.raises(ValueError, match="at least 2 samples"):
        compute_frechet_distance(two, empty)


# --- Phase 3.1.3: sample_from_prior stddev finiteness & boundary checks ---
@pytest.mark.parametrize("bad_stddev", [float("nan"), float("inf"), float("-inf"), -0.1])
def test_sample_from_prior_rejects_invalid_stddev(bad_stddev: float):
    _, _enc8, dec8 = build_vae(latent_dim=8)
    with pytest.raises(ValueError, match="stddev must be finite and >= 0"):
        sample_from_prior(dec8, num_samples=2, latent_dim=8, stddev=bad_stddev)


def test_sample_from_prior_allows_zero_and_positive_stddev():
    _, _enc8, dec8 = build_vae(latent_dim=8)
    imgs_zero, lat_zero = sample_from_prior(dec8, num_samples=3, latent_dim=8, stddev=0.0, seed=7)
    assert imgs_zero.shape == (3, 28, 28, 1) and lat_zero.shape == (3, 8)
    assert np.all(lat_zero == 0.0)
    assert np.allclose(imgs_zero[0], imgs_zero[1], atol=1e-6)

    imgs_pos, lat_pos = sample_from_prior(dec8, num_samples=4, latent_dim=8, stddev=1.0, seed=7)
    assert imgs_pos.shape == (4, 28, 28, 1) and lat_pos.shape == (4, 8)
    assert np.all(np.isfinite(imgs_pos))
    assert float(np.std(lat_pos)) > 0.0
