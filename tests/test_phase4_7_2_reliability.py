"""Phase 4.7.2 regression tests: integrity hardening, MNIST cache, CLI safety, Page 8 caching, offline CSS, formatting, and strict seed validation."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import types
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from tests.artifact_utils import format_missing_reason, missing_registry_artifact_files
from vae_aug import health as health_mod
from vae_aug.registry import manager as mgr_mod

REPO_ROOT = Path(__file__).resolve().parents[1]
APP_DIR = REPO_ROOT / "app"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from components.theme import _GLOBAL_CSS  # noqa: E402


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _build_temp_repo(tmp_path: Path, *, include_untracked_data: bool = False):
    reg_dir = tmp_path / "registry"
    reg_dir.mkdir()
    out_dir = tmp_path / "outputs" / "demo"
    out_dir.mkdir(parents=True)

    model_bytes = b"mock-keras-model-bytes"
    data_bytes = b"mock-dataset-bytes"
    model_path = out_dir / "vae_encoder.keras"
    data_path = out_dir / "samples.npy"
    model_path.write_bytes(model_bytes)
    data_path.write_bytes(data_bytes)

    data_files = {"samples": "outputs/demo/samples.npy"}
    if include_untracked_data:
        untracked = out_dir / "extra_untracked.npy"
        untracked.write_bytes(b"untracked-bytes")
        data_files["extra_untracked"] = "outputs/demo/extra_untracked.npy"

    index = {
        "schema_version": "1.0",
        "runs": [
            {
                "run_id": "demo_run",
                "display_name": "Demo Run",
                "source_dir": "outputs/demo",
                "models": [
                    {
                        "role": "vae_encoder",
                        "path": "outputs/demo/vae_encoder.keras",
                        "sha256": _sha256_bytes(model_bytes),
                    }
                ],
                "data_files": data_files,
            }
        ],
    }
    baseline = {
        "schema_version": "1.0",
        "files": {
            "outputs/demo/samples.npy": {
                "sha256": _sha256_bytes(data_bytes),
                "size_bytes": len(data_bytes),
            }
        },
    }
    (reg_dir / "index.json").write_text(json.dumps(index), encoding="utf-8")
    (reg_dir / "baseline_manifest.json").write_text(json.dumps(baseline), encoding="utf-8")
    return reg_dir, model_path, data_path


# ==============================================================================
# 1. P0 — ARTIFACT INTEGRITY HARDENING
# ==============================================================================
def test_health_verifies_models_and_baseline_data_hashes_without_schema_change(tmp_path: Path, monkeypatch):
    reg_dir, _model_p, _data_p = _build_temp_repo(tmp_path, include_untracked_data=True)
    monkeypatch.setenv("VAE_LAB_REGISTRY_DIR", str(reg_dir))
    monkeypatch.setenv("VAE_LAB_ANALYSES_DIR", str(reg_dir / "analyses"))
    monkeypatch.setenv("KERAS_HOME", str(tmp_path / "keras_empty"))

    report = health_mod.build_health_report(repo_root=tmp_path, verify_hashes=True)
    expected_keys = {
        "checked_at_utc",
        "app_status",
        "artifact_status",
        "environment",
        "training_enabled",
        "runtime",
        "registry",
        "missing_models",
        "missing_data",
        "hash_mismatches",
        "hashes_verified",
        "discovery_diagnostics",
        "feature_availability",
    }
    assert expected_keys.issubset(report.keys())
    assert report["artifact_status"] == "ready"
    assert report["hash_mismatches"] == []
    assert report["data_hashes_verified_count"] == 1
    assert report["data_hashes_untracked_count"] == 1
    assert report["mnist_cache"]["status"] == "missing"

    # Confirm index.json schema was NOT altered (data_files values stay plain strings)
    saved_idx = json.loads((reg_dir / "index.json").read_text(encoding="utf-8"))
    for v in saved_idx["runs"][0]["data_files"].values():
        assert isinstance(v, str)


def test_health_detects_tampered_and_missing_data_files(tmp_path: Path, monkeypatch):
    reg_dir, _model_p, data_p = _build_temp_repo(tmp_path)
    monkeypatch.setenv("VAE_LAB_REGISTRY_DIR", str(reg_dir))
    monkeypatch.setenv("VAE_LAB_ANALYSES_DIR", str(reg_dir / "analyses"))
    monkeypatch.setenv("KERAS_HOME", str(tmp_path / "keras_empty"))

    # Tampered data file
    data_p.write_bytes(b"corrupted-bytes")
    rep_tampered = health_mod.build_health_report(repo_root=tmp_path, verify_hashes=True)
    assert rep_tampered["artifact_status"] == "degraded"
    assert len(rep_tampered["hash_mismatches"]) == 1
    assert rep_tampered["hash_mismatches"][0]["path"] == "outputs/demo/samples.npy"
    assert rep_tampered["data_hashes_verified_count"] == 0

    # Missing data file
    data_p.unlink()
    rep_missing = health_mod.build_health_report(repo_root=tmp_path, verify_hashes=True)
    assert rep_missing["artifact_status"] == "degraded"
    assert "outputs/demo/samples.npy" in rep_missing["missing_data"]


def test_health_handles_unreadable_model_and_data_oserror_without_crashing(tmp_path: Path, monkeypatch):
    reg_dir, model_p, data_p = _build_temp_repo(tmp_path)
    monkeypatch.setenv("VAE_LAB_REGISTRY_DIR", str(reg_dir))
    monkeypatch.setenv("VAE_LAB_ANALYSES_DIR", str(reg_dir / "analyses"))
    monkeypatch.setenv("KERAS_HOME", str(tmp_path / "keras_empty"))

    def _boom_hash(fp: Path) -> str:
        raise PermissionError(f"Simulated unreadable file: {fp.name}")

    monkeypatch.setattr(health_mod, "sha256_file", _boom_hash)
    report = health_mod.build_health_report(repo_root=tmp_path, verify_hashes=True)
    assert report["artifact_status"] == "degraded"
    err_paths = {item["path"] for item in report["hash_mismatches"]}
    assert "outputs/demo/vae_encoder.keras" in err_paths
    assert "outputs/demo/samples.npy" in err_paths
    assert all("PermissionError" in item.get("error", "") for item in report["hash_mismatches"])
    assert model_p.is_file() and data_p.is_file()


_MISSING_REG_ARTIFACTS = missing_registry_artifact_files()


@pytest.mark.skipif(
    bool(_MISSING_REG_ARTIFACTS),
    reason=format_missing_reason(_MISSING_REG_ARTIFACTS, label="registry artifact(s)"),
)
def test_health_verifies_all_19_historical_data_files_on_local_repo():
    report = health_mod.build_health_report(repo_root=REPO_ROOT, verify_hashes=True)
    assert report["artifact_status"] == "ready"
    assert report["hash_mismatches"] == []
    assert report["data_hashes_verified_count"] == 19
    assert report["data_hashes_untracked_count"] == 0


# ==============================================================================
# 2. P1 — MNIST OFFLINE CACHE HEALTH REPORTING
# ==============================================================================
def test_health_mnist_cache_states_do_not_degrade_artifact_status(tmp_path: Path, monkeypatch):
    reg_dir, _m, _d = _build_temp_repo(tmp_path)
    monkeypatch.setenv("VAE_LAB_REGISTRY_DIR", str(reg_dir))
    monkeypatch.setenv("VAE_LAB_ANALYSES_DIR", str(reg_dir / "analyses"))

    keras_home = tmp_path / "keras_home"
    monkeypatch.setenv("KERAS_HOME", str(keras_home))

    # Missing
    rep_miss = health_mod.build_health_report(repo_root=tmp_path, verify_hashes=False)
    assert rep_miss["mnist_cache"]["status"] == "missing"
    assert rep_miss["artifact_status"] == "ready"

    # Cached
    ds_dir = keras_home / "datasets"
    ds_dir.mkdir(parents=True)
    npz = ds_dir / "mnist.npz"
    npz.write_bytes(b"0123456789")
    rep_ok = health_mod.build_health_report(repo_root=tmp_path, verify_hashes=False)
    assert rep_ok["mnist_cache"]["status"] == "cached"
    assert rep_ok["mnist_cache"]["size_bytes"] == 10
    assert rep_ok["artifact_status"] == "ready"

    # Inaccessible (directory where file expected -> OSError / not regular file)
    npz.unlink()
    npz.mkdir()
    rep_bad = health_mod.build_health_report(repo_root=tmp_path, verify_hashes=False)
    assert rep_bad["mnist_cache"]["status"] == "inaccessible"
    assert rep_bad["artifact_status"] == "ready"


def test_cli_health_summary_includes_data_hashes_and_mnist_cache(tmp_path: Path, monkeypatch, capsys):
    reg_dir, _m, _d = _build_temp_repo(tmp_path, include_untracked_data=True)
    monkeypatch.setenv("VAE_LAB_REGISTRY_DIR", str(reg_dir))
    monkeypatch.setenv("VAE_LAB_ANALYSES_DIR", str(reg_dir / "analyses"))
    monkeypatch.setenv("KERAS_HOME", str(tmp_path / "keras_empty"))

    cli = _load_module("vae_aug_cli_p472_sum", REPO_ROOT / "scripts" / "cli.py")
    rc = cli.main(["health", "--verify-hashes", "--summary"], repo_root=tmp_path)
    assert rc == 0
    out = capsys.readouterr().out
    assert "Data hashes: 1 verified, 1 untracked" in out
    assert "MNIST cache: MISSING" in out


# ==============================================================================
# 3. P1 — CLI READ-ONLY SAFETY
# ==============================================================================
def test_cli_index_read_only_guard_and_allow_write(tmp_path: Path, monkeypatch, capsys):
    cli = _load_module("vae_aug_cli_p472_idx", REPO_ROOT / "scripts" / "cli.py")
    called = []

    def _mock_write(repo_root=REPO_ROOT):
        dest = Path(repo_root) / "registry" / "index.json"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text('{"runs": []}', encoding="utf-8")
        called.append(dest)
        return dest

    monkeypatch.setattr(cli, "write_registry_index", _mock_write)

    # Blocked in production/read-only mode by default
    monkeypatch.setenv("VAE_LAB_ENV", "production")
    monkeypatch.setenv("ENABLE_TRAINING", "false")
    rc_blocked = cli.main(["index"], repo_root=tmp_path)
    assert rc_blocked == 3
    err = capsys.readouterr().err
    assert "--allow-write" in err
    assert called == []
    assert not (tmp_path / "registry" / "index.json").exists()

    # Allowed in production/read-only mode with explicit --allow-write
    rc_allow = cli.main(["index", "--allow-write"], repo_root=tmp_path)
    assert rc_allow == 0
    assert len(called) == 1

    # Allowed in development mode with training enabled
    monkeypatch.setenv("VAE_LAB_ENV", "development")
    monkeypatch.setenv("ENABLE_TRAINING", "true")
    rc_dev = cli.main(["index"], repo_root=tmp_path)
    assert rc_dev == 0
    assert len(called) == 2


@pytest.mark.parametrize(
    "idx_exc",
    [
        mgr_mod.LockAcquisitionError("busy"),
        OSError("disk full"),
        ValueError("corrupt"),
        RuntimeError("boom"),
    ],
)
def test_cli_run_succeeds_when_post_run_indexing_fails(tmp_path: Path, monkeypatch, capsys, idx_exc):
    cli = _load_module("vae_aug_cli_p472_run", REPO_ROOT / "scripts" / "cli.py")
    monkeypatch.setenv("VAE_LAB_ENV", "development")
    monkeypatch.setenv("ENABLE_TRAINING", "true")

    saved_run_dir = tmp_path / "runs" / "smoke_001"
    saved_run_dir.mkdir(parents=True)
    marker = saved_run_dir / "manifest.json"
    marker.write_text('{"status": "COMPLETED"}', encoding="utf-8")

    fake_runner_mod = types.ModuleType("vae_aug.pipelines.runner")
    fake_runner_mod.run_controlled_experiment = lambda **_kwargs: {
        "summary_df": pd.DataFrame([{"Variant": "A", "Acc": 99.0}]),
        "run_dir": saved_run_dir,
    }
    monkeypatch.setitem(sys.modules, "vae_aug.pipelines.runner", fake_runner_mod)

    def _fail_index(**_kwargs):
        raise idx_exc

    monkeypatch.setattr(cli, "write_registry_index", _fail_index)

    rc = cli.main(["run", "--smoke-test"], repo_root=tmp_path)
    assert rc == 0
    captured = capsys.readouterr()
    assert "completed successfully" in captured.err.lower()
    assert str(saved_run_dir) in captured.err
    assert marker.is_file()


def test_cli_run_propagates_genuine_experiment_failure(tmp_path: Path, monkeypatch):
    cli = _load_module("vae_aug_cli_p472_fail", REPO_ROOT / "scripts" / "cli.py")
    monkeypatch.setenv("VAE_LAB_ENV", "development")
    monkeypatch.setenv("ENABLE_TRAINING", "true")

    fake_runner_mod = types.ModuleType("vae_aug.pipelines.runner")

    def _boom_run(**_kwargs):
        raise RuntimeError("Genuine training failure")

    fake_runner_mod.run_controlled_experiment = _boom_run
    monkeypatch.setitem(sys.modules, "vae_aug.pipelines.runner", fake_runner_mod)

    with pytest.raises(RuntimeError, match="Genuine training failure"):
        cli.main(["run", "--smoke-test"], repo_root=tmp_path)


# ==============================================================================
# 4. P2 — PAGE 8 HEALTH CHECK PERFORMANCE
# ==============================================================================
def test_page8_default_load_and_dropdown_change_do_not_hash(monkeypatch):
    hash_calls: list[Path] = []

    def _spy_hash(fp: Path) -> str:
        hash_calls.append(Path(fp))
        raise AssertionError(f"Page 8 must NOT hash files on default load or dropdown change: {fp}")

    monkeypatch.setattr(health_mod, "sha256_file", _spy_hash)
    at = AppTest.from_file(str(APP_DIR / "pages" / "8_Model_Registry.py"), default_timeout=60).run()
    assert len(at.exception) == 0
    assert hash_calls == []

    # Change Run A dropdown — still zero hashing
    if at.selectbox:
        opts = list(at.selectbox[0].options)
        if len(opts) >= 2:
            at.selectbox[0].select(opts[1])
            at.run()
            assert len(at.exception) == 0
            assert hash_calls == []


def test_page8_explicit_sha256_button_triggers_verified_health_check(monkeypatch):
    calls: list[bool] = []
    orig_build = health_mod.build_health_report

    def _spy_build(repo_root=REPO_ROOT, *, verify_hashes=False):
        calls.append(bool(verify_hashes))
        if verify_hashes:
            return {
                **orig_build(repo_root=repo_root, verify_hashes=False),
                "hashes_verified": True,
                "data_hashes_verified_count": 19,
                "data_hashes_untracked_count": 0,
            }
        return orig_build(repo_root=repo_root, verify_hashes=False)

    monkeypatch.setattr(health_mod, "build_health_report", _spy_build)
    at = AppTest.from_file(str(APP_DIR / "pages" / "8_Model_Registry.py"), default_timeout=60).run()
    assert len(at.exception) == 0
    assert True not in calls

    btn = next(b for b in at.button if b.label == "Run Health Check with SHA-256")
    btn.click().run()
    assert len(at.exception) == 0
    assert True in calls
    md_text = "\n".join(str(m.value) for m in at.markdown)
    assert "Latest Explicit SHA-256 Verification" in md_text
    assert "data hashes verified=19" in md_text


# ==============================================================================
# 5. P2 — FULLY OFFLINE TYPOGRAPHY
# ==============================================================================
def test_theme_css_has_zero_external_fonts_and_preserves_a11y():
    lower_css = _GLOBAL_CSS.lower()
    assert "fonts.googleapis.com" not in lower_css
    assert "fonts.gstatic.com" not in lower_css
    assert "@import" not in lower_css
    assert "https://" not in lower_css
    assert "plus jakarta sans" not in lower_css
    assert "jetbrains mono" not in lower_css
    assert "cascadia mono" in lower_css
    assert ":focus-visible" in _GLOBAL_CSS
    assert "@media (prefers-reduced-motion: reduce)" in _GLOBAL_CSS

    for root in (REPO_ROOT / "app", REPO_ROOT / "src"):
        for py in root.rglob("*.py"):
            src = py.read_text(encoding="utf-8")
            assert "fonts.googleapis.com" not in src, f"External font URL remains in {py}"
            assert "fonts.gstatic.com" not in src, f"External font URL remains in {py}"


# ==============================================================================
# 6. P3 — PAGE 5 & PAGE 7 DISPLAY-ONLY NUMERIC FORMATTING
# ==============================================================================
def test_page5_and_page7_formatters_preserve_raw_numeric_values():
    p5_src = (APP_DIR / "pages" / "5_Class_Wise_Analysis.py").read_text(encoding="utf-8")
    p5_ns: dict = {"pd": pd}
    p5_fn = p5_src.split("def _style_worst_class_df", 1)[1].split("\n\ninit_page", 1)[0]
    exec("def _style_worst_class_df" + p5_fn, p5_ns)

    pc = pd.DataFrame(
        [{"digit": 0, "candidates": 500, "retention_rate_pct": 86.84, "mean_assigned_confidence": 0.882912}]
    )
    pc_orig = pc.copy()
    styler_p5 = p5_ns["_style_worst_class_df"](pc)
    html_p5 = styler_p5.to_html()
    assert "86.8" in html_p5
    assert "0.8829" in html_p5
    pd.testing.assert_frame_equal(pc, pc_orig)

    p7_src = (APP_DIR / "pages" / "7_Experiment_Comparison.py").read_text(encoding="utf-8")
    p7_ns: dict = {"pd": pd}
    p7_fn = p7_src.split("def _style_multiseed_df", 1)[1].split("\n\ninit_page", 1)[0]
    exec("def _style_multiseed_df" + p7_fn, p7_ns)

    ms_df = pd.DataFrame(
        [
            {
                "Comparison": "E vs A",
                "mean_delta": 0.012345,
                "std_delta": 0.005678,
                "raw_p_value": 0.03125,
                "adjusted_p_value": None,
                "first_holm_threshold": 0.0125,
                "min_achievable_pvalue": 0.03125,
            }
        ]
    )
    ms_orig = ms_df.copy()
    styler_p7 = p7_ns["_style_multiseed_df"](ms_df)
    html_p7 = styler_p7.to_html()
    assert "+0.0123" in html_p7
    assert "0.0057" in html_p7
    assert "0.03125" in html_p7
    assert "0.01250" in html_p7
    assert "—" in html_p7
    pd.testing.assert_frame_equal(ms_df, ms_orig)


# ==============================================================================
# 7. P3 — STRICT PAGE 6 SEED VALIDATION & MODE LABEL
# ==============================================================================
def _extract_page6_seed_helpers():
    src = (APP_DIR / "pages" / "6_Model_Training_Lab.py").read_text(encoding="utf-8")
    ns: dict = {"List": list}
    chunk = src.split("def parse_and_validate_seeds", 1)[1].split("\n\ndef execute_training_request", 1)[0]
    exec("def parse_and_validate_seeds" + chunk, ns)
    return ns["parse_and_validate_seeds"], ns["infer_mode_label"]


def test_page6_strict_seed_validation_and_mode_label():
    parse_seeds, infer_mode = _extract_page6_seed_helpers()

    assert parse_seeds("42") == [42]
    assert parse_seeds("42,123") == [42, 123]
    assert parse_seeds("42, 123, 2024") == [42, 123, 2024]

    for bad in ("42,", ",42", "42, ,123", "42,,123", "", "   ", "42, abc", "42, 42"):
        with pytest.raises(ValueError):
            parse_seeds(bad)

    assert infer_mode(True, "42") == "Smoke Test"
    assert infer_mode(True, "42, 123") == "Smoke Test"
    assert infer_mode(False, "42") == "Single-Seed"
    assert infer_mode(False, "42, 123") == "Multi-Seed"
    assert infer_mode(False, "42,") == "Invalid Seeds"
    assert infer_mode(False, "42, , 123") == "Invalid Seeds"
