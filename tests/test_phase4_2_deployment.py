"""Phase 4.2 regression tests: env config, read-only mode, hydration, health, cache bounds, Docker."""

from __future__ import annotations

import hashlib
import inspect
import json
import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from artifact_utils import format_missing_reason, missing_registry_artifact_files

REPO_ROOT = Path(__file__).resolve().parents[1]
_MISSING_REGISTRY_ARTIFACTS = missing_registry_artifact_files(REPO_ROOT)
APP_DIR = REPO_ROOT / "app"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from scripts import cli as cli_mod
from vae_aug.config import (
    PathConfig,
    PlatformConfig,
    TrainingDisabledError,
    assert_training_enabled,
    is_training_enabled,
    load_runtime_env_config,
    parse_env_bool,
)
from vae_aug.health import build_health_report
from vae_aug.pipelines import runner as runner_mod
from vae_aug.registry.hydration import hydrate_artifacts_from_local


# ==============================================================================
# A. ENVIRONMENT CONFIGURATION
# ==============================================================================
def test_runtime_env_config_defaults_and_overrides(tmp_path: Path):
    dev = load_runtime_env_config(environ={})
    assert dev.environment == "development"
    assert dev.enable_training is True
    assert dev.cache_ttl_seconds == 60

    prod = load_runtime_env_config(environ={"VAE_LAB_ENV": "production"})
    assert prod.environment == "production"
    assert prod.enable_training is False

    prod_override = load_runtime_env_config(environ={"VAE_LAB_ENV": "production", "ENABLE_TRAINING": "true"})
    assert prod_override.enable_training is True

    archive_dir = (tmp_path / "archive").resolve()
    custom = load_runtime_env_config(
        environ={
            "VAE_LAB_CACHE_TTL_SECONDS": "120",
            "VAE_LAB_RUNS_DIR": "custom_runs",
            "VAE_LAB_ARTIFACT_SOURCE_DIR": str(archive_dir),
        }
    )
    assert custom.cache_ttl_seconds == 120
    assert custom.runs_dir_override == REPO_ROOT / "custom_runs"
    assert custom.artifact_source_dir == archive_dir


@pytest.mark.parametrize(
    "bad_env",
    [
        {"VAE_LAB_ENV": "staging_invalid"},
        {"ENABLE_TRAINING": "maybe"},
        {"VAE_LAB_CACHE_TTL_SECONDS": "0"},
        {"VAE_LAB_CACHE_TTL_SECONDS": "999999"},
        {"VAE_LAB_CACHE_TTL_SECONDS": "abc"},
        {"VAE_LAB_ARTIFACT_SOURCE_DIR": "https://evil.example/outputs.tar"},
        {"VAE_LAB_RUNS_DIR": "bad\x00path"},
    ],
)
def test_runtime_env_config_rejects_invalid_values(bad_env):
    with pytest.raises(ValueError):
        load_runtime_env_config(environ=bad_env)


def test_parse_env_bool_strict():
    for t in ("1", "true", "TRUE", "yes", "on"):
        assert parse_env_bool("X", t, default=False) is True
    for f in ("0", "false", "FALSE", "no", "off"):
        assert parse_env_bool("X", f, default=True) is False
    assert parse_env_bool("X", None, default=True) is True
    assert parse_env_bool("X", "   ", default=False) is False
    with pytest.raises(ValueError):
        parse_env_bool("X", "2", default=False)


# ==============================================================================
# B. READ-ONLY DEPLOYMENT MODE (BACKEND, CLI, UI)
# ==============================================================================
def test_readonly_mode_blocks_runner_and_cli(tmp_path: Path, monkeypatch, capsys):
    monkeypatch.setenv("VAE_LAB_ENV", "production")
    monkeypatch.delenv("ENABLE_TRAINING", raising=False)
    assert is_training_enabled() is False
    with pytest.raises(TrainingDisabledError):
        assert_training_enabled()

    cfg = PlatformConfig(
        paths=PathConfig(
            repo_root=tmp_path,
            legacy_outputs_dir=tmp_path / "outputs",
            registry_dir=tmp_path / "registry",
            runs_dir=tmp_path / "runs",
            analyses_dir=tmp_path / "registry" / "analyses",
        )
    )
    with pytest.raises(TrainingDisabledError):
        runner_mod.run_controlled_experiment(cfg=cfg, seeds=[42], variants=["A"], smoke_test=True)
    # Must NOT even create runs/ or lockfile when disabled
    assert not (tmp_path / "runs").exists()

    rc = cli_mod.main(["run", "--smoke-test"], repo_root=tmp_path)
    assert rc == 3
    err = capsys.readouterr().err
    assert "read-only mode" in err.lower()


def test_training_enabled_explicitly_passes_gate(monkeypatch):
    monkeypatch.setenv("VAE_LAB_ENV", "production")
    monkeypatch.setenv("ENABLE_TRAINING", "true")
    assert is_training_enabled() is True
    assert_training_enabled()  # Does not raise


def test_page6_shows_readonly_banner_and_disables_submit(monkeypatch):
    monkeypatch.setenv("VAE_LAB_ENV", "production")
    monkeypatch.setenv("ENABLE_TRAINING", "false")
    at = AppTest.from_file(str(APP_DIR / "pages" / "6_Model_Training_Lab.py"), default_timeout=60).run()
    assert len(at.exception) == 0
    md_text = "\n".join(str(m.value) for m in at.markdown)
    assert "Read-Only Deployment Mode" in md_text
    assert at.button[0].disabled is True


# ==============================================================================
# D. RESEARCH ARTIFACT HYDRATION
# ==============================================================================
def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def test_hydrate_artifacts_verifies_hashes_dry_run_and_no_overwrite(tmp_path: Path):
    src = tmp_path / "src_archive"
    dest = tmp_path / "dest_repo"
    (src / "outputs" / "demo").mkdir(parents=True)
    (dest / "outputs" / "demo").mkdir(parents=True)
    (dest / "registry").mkdir(parents=True)

    good_bytes = b"verified-model-bytes"
    existing_bytes = b"already-here"
    bad_bytes = b"corrupted-bytes"

    (src / "outputs" / "demo" / "good.npy").write_bytes(good_bytes)
    (src / "outputs" / "demo" / "existing.npy").write_bytes(b"different-source-should-not-overwrite")
    (src / "outputs" / "demo" / "bad.npy").write_bytes(bad_bytes)
    (dest / "outputs" / "demo" / "existing.npy").write_bytes(existing_bytes)

    manifest = {
        "files": {
            "outputs/demo/good.npy": {"sha256": _sha256_bytes(good_bytes)},
            "outputs/demo/existing.npy": {"sha256": _sha256_bytes(existing_bytes)},
            "outputs/demo/bad.npy": {"sha256": _sha256_bytes(b"expected-clean-bytes")},
            "outputs/demo/missing.npy": {"sha256": _sha256_bytes(b"missing")},
            "outputs/../../escape.npy": {"sha256": _sha256_bytes(b"x")},
        }
    }
    mf_path = dest / "registry" / "baseline_manifest.json"
    mf_path.write_text(json.dumps(manifest), encoding="utf-8")

    # Dry-run copies nothing
    dry = hydrate_artifacts_from_local(src, repo_root=dest, manifest_path=mf_path, dry_run=True)
    assert dry["would_hydrate"] == ["outputs/demo/good.npy"]
    assert not (dest / "outputs" / "demo" / "good.npy").exists()

    # Actual run copies ONLY verified missing file, never overwrites existing, rejects bad hash & traversal
    res = hydrate_artifacts_from_local(src, repo_root=dest, manifest_path=mf_path, dry_run=False)
    assert res["ok"] is False
    assert res["status"] == "partial"
    assert res["hydrated"] == ["outputs/demo/good.npy"]
    assert (dest / "outputs" / "demo" / "good.npy").read_bytes() == good_bytes
    assert res["skipped_existing_verified"] == ["outputs/demo/existing.npy"]
    assert (dest / "outputs" / "demo" / "existing.npy").read_bytes() == existing_bytes
    assert len(res["source_hash_mismatches"]) == 1 and res["source_hash_mismatches"][0]["path"] == "outputs/demo/bad.npy"
    assert not (dest / "outputs" / "demo" / "bad.npy").exists()
    assert res["missing_in_source"] == ["outputs/demo/missing.npy"]
    assert len(res["invalid_paths"]) == 1


def test_hydrate_rejects_remote_urls(tmp_path: Path):
    for url in ("https://example.com/archive.tar.gz", "http://127.0.0.1/a", "s3://bucket/prefix"):
        with pytest.raises(ValueError, match="Remote URL"):
            hydrate_artifacts_from_local(url, repo_root=tmp_path)


# ==============================================================================
# E. CACHE BOUNDS & TTL POLICY
# ==============================================================================
def test_cache_policy_bounds_and_latent_projection_underscore_key():
    import components.shared as shared_mod

    policy = shared_mod.CACHE_POLICY_SUMMARY
    assert policy["get_registry"]["ttl_seconds"] >= 1
    assert policy["get_registry"]["max_entries"] >= 1
    for fn_name, limits in policy.items():
        assert limits["max_entries"] is not None and limits["max_entries"] <= 16
        assert hasattr(shared_mod, fn_name)

    sig = inspect.signature(shared_mod.get_cached_latent_projection)
    assert list(sig.parameters.keys())[0] == "_z_mean"


# ==============================================================================
# F. LIGHTWEIGHT HEALTH CHECKS (NO TF LOAD)
# ==============================================================================
def test_health_report_ready_on_repo_and_degraded_on_empty_dir(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("VAE_LAB_ENV", "production")
    monkeypatch.delenv("ENABLE_TRAINING", raising=False)
    monkeypatch.delenv("VAE_LAB_REGISTRY_DIR", raising=False)
    monkeypatch.delenv("VAE_LAB_ANALYSES_DIR", raising=False)

    # Portable checks on repo root (app stays ok and read-only regardless of artifact hydration)
    rep = build_health_report(repo_root=REPO_ROOT, verify_hashes=False)
    assert rep["app_status"] == "ok"
    assert rep["training_enabled"] is False
    assert rep["feature_availability"]["model_training_lab"]["available"] is False
    assert rep["registry"]["run_count"] == 4
    assert rep["artifact_status"] in ("ready", "degraded")

    # Fresh empty directory -> app ok, artifacts missing
    empty_rep = build_health_report(repo_root=tmp_path, verify_hashes=False)
    assert empty_rep["app_status"] == "ok"
    assert empty_rep["artifact_status"] == "missing"
    assert empty_rep["feature_availability"]["vae_studio"]["available"] is False
    assert empty_rep["feature_availability"]["home_dashboard"]["available"] is False

    # CLI health command succeeds on repo
    rc = cli_mod.main(["health"], repo_root=REPO_ROOT)
    assert rc == 0


@pytest.mark.skipif(
    bool(_MISSING_REGISTRY_ARTIFACTS),
    reason=format_missing_reason(_MISSING_REGISTRY_ARTIFACTS, label="registered artifact(s)"),
)
def test_health_report_ready_with_local_artifacts(monkeypatch):
    monkeypatch.setenv("VAE_LAB_ENV", "production")
    monkeypatch.delenv("ENABLE_TRAINING", raising=False)
    monkeypatch.delenv("VAE_LAB_REGISTRY_DIR", raising=False)
    monkeypatch.delenv("VAE_LAB_ANALYSES_DIR", raising=False)

    rep = build_health_report(repo_root=REPO_ROOT, verify_hashes=False)
    assert rep["app_status"] == "ok"
    assert rep["artifact_status"] == "ready"
    assert rep["feature_availability"]["vae_studio"]["available"] is True


# ==============================================================================
# C. DOCKERFILE & .DOCKERIGNORE STATIC VALIDATION
# ==============================================================================
def test_dockerfile_and_dockerignore_security_and_hygiene():
    df = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
    di = (REPO_ROOT / ".dockerignore").read_text(encoding="utf-8")

    assert "FROM python:3.11.9-slim" in df
    assert "requirements-pinned.txt" in df
    assert "USER vaelab" in df
    assert "ENABLE_TRAINING=false" in df
    assert "VAE_LAB_ENV=production" in df
    assert "HEALTHCHECK" in df and "/_stcore/health" in df

    for excluded in (".git", ".venv", "outputs", "runs", "notebooks", "tests", ".streamlit/secrets.toml"):
        assert excluded in di
    assert "!README.md" in di
