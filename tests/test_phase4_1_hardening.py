"""Phase 4.1 regression tests: PR-H1..H5, PR-M4, PR-M5, PR-L2..L4."""

from __future__ import annotations

import ast
import json
import logging
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from streamlit.testing.v1 import AppTest

REPO_ROOT = Path(__file__).resolve().parents[1]
APP_DIR = REPO_ROOT / "app"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from components.theme import _sanitize_css_color, render_activity_feed
from scripts import cli as cli_mod
from vae_aug import logging_utils
from vae_aug.config import resolve_safe_keras_home
from vae_aug.models import vae as vae_mod
from vae_aug.pipelines import runner as runner_mod
from vae_aug.registry import manager as mgr_mod
from vae_aug.registry.manager import (
    CrossProcessLock,
    LockAcquisitionError,
    create_new_run_dir,
    validate_run_prefix,
    write_registry_index,
)


# ==============================================================================
# PR-H1: WRITE-PATH SECURITY (run_prefix validation & containment)
# ==============================================================================
@pytest.mark.parametrize(
    "bad_prefix",
    [
        "",
        "   ",
        "../",
        "../../escape",
        "..\\escape",
        "/tmp/abs",
        r"C:\temp\escape",
        "Z:/abs/dir",
        "valid\x00evil",
        "-starts-with-dash",
        "_starts-with-underscore",
        "has spaces",
        "a/b",
        "a" * 49,  # > 48 chars
        "valid\n",
        None,
        123,
    ],
)
def test_validate_run_prefix_and_create_new_run_dir_reject_invalid(tmp_path: Path, bad_prefix):
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir()
    with pytest.raises(ValueError):
        validate_run_prefix(bad_prefix)
    with pytest.raises(ValueError):
        create_new_run_dir(runs_dir, prefix=bad_prefix)  # type: ignore[arg-type]
    assert list(runs_dir.iterdir()) == []


def test_create_new_run_dir_accepts_valid_prefixes_and_smoke_max_len(tmp_path: Path):
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir()
    for pfx, is_smoke in [("a", False), ("lab_exp", False), ("run-01_ABC", True), ("a" * 48, True)]:
        d = create_new_run_dir(runs_dir, prefix=pfx, is_smoke=is_smoke)
        assert d.is_dir()
        assert d.resolve().relative_to(runs_dir.resolve())
        for sub in ("models", "data", "plots", "results"):
            assert (d / sub).is_dir()


def test_create_new_run_dir_rejects_resolved_escape(tmp_path: Path, monkeypatch):
    runs_dir = tmp_path / "runs"
    outside = tmp_path / "outside"
    runs_dir.mkdir()
    outside.mkdir()
    orig_resolve = Path.resolve

    def fake_resolve(self: Path, strict: bool = False) -> Path:
        if self.name.startswith("escape_"):
            return outside / self.name
        return orig_resolve(self, strict=strict)

    monkeypatch.setattr(Path, "resolve", fake_resolve)
    with pytest.raises(ValueError, match="escapes runs root"):
        create_new_run_dir(runs_dir, prefix="escape")
    assert list(outside.iterdir()) == []


def test_cli_rejects_traversal_prefix(tmp_path: Path):
    rc = cli_mod.main(["run", "--prefix", "../../escape", "--smoke-test"], repo_root=tmp_path)
    assert rc == 2


# ==============================================================================
# PR-H2: HTML / CSS INJECTION PREVENTION
# ==============================================================================
def test_sanitize_css_color_allowlist_and_injection_rejection(caplog):
    assert _sanitize_css_color("#abc", "#000") == "#abc"
    assert _sanitize_css_color("#8B5CF6", "#000") == "#8B5CF6"
    assert _sanitize_css_color("#8B5CF6AA", "#000") == "#8B5CF6AA"
    assert _sanitize_css_color("rgb(12, 34, 56)", "#000") == "rgb(12, 34, 56)"
    assert _sanitize_css_color("rgba(139, 92, 246, 0.22)", "#000") == "rgba(139, 92, 246, 0.22)"

    malicious_css = [
        "red; background:url(javascript:alert(1))",
        "expression(alert(1))",
        '#fff" onclick="alert(1)',
        "rgba(0,0,0,0.5);display:none",
        "url(https://evil.example/x.png)",
        "",
        None,
    ]
    with caplog.at_level(logging.WARNING, logger="vae_aug"):
        for bad in malicious_css:
            assert _sanitize_css_color(bad, "#C4B5FD") == "#C4B5FD"
    assert any("Rejected unsafe CSS color" in rec.message for rec in caplog.records)


def test_home_escapes_malicious_manifest_strings(monkeypatch):
    payloads = [
        "<script>alert(1)</script>",
        '<img src=x onerror=alert(1)>',
        '" onmouseover="alert(1)" data-x="',
    ]
    fake_runs = [
        {
            "run_id": f"bad_{i}_{p}",
            "display_name": p,
            "source_dir": f"runs/bad_{i}",
            "integrity_badge": "SINGLE_SEED_PLATFORM",
            "integrity_note": "test",
            "read_only": False,
            "models": [],
            "summary_rows": [],
        }
        for i, p in enumerate(payloads)
    ]
    import components.shared as shared_mod

    shared_mod.get_registry.clear()
    monkeypatch.setattr(
        shared_mod,
        "load_registry_index",
        lambda repo_root=REPO_ROOT, **kw: {"schema_version": "1.0", "runs": fake_runs, "discovery_diagnostics": []},
    )
    try:
        at = AppTest.from_file(str(APP_DIR / "Home.py"), default_timeout=60)
        at.run()
        assert len(at.exception) == 0
        raw_md = "\n".join(str(m.value) for m in at.markdown)
        assert "<script>alert(1)</script>" not in raw_md
        assert "<img src=x onerror=alert(1)>" not in raw_md
        assert "&lt;script&gt;alert(1)&lt;/script&gt;" in raw_md
        assert "&lt;img src=x onerror=alert(1)&gt;" in raw_md
    finally:
        shared_mod.get_registry.clear()


def test_render_activity_feed_sanitizes_css_and_escapes_text(monkeypatch):
    captured: list[str] = []
    import streamlit as st

    monkeypatch.setattr(st, "markdown", lambda body, unsafe_allow_html=False: captured.append(body))
    render_activity_feed([
        {
            "icon": "<script>",
            "bg": "red;background:url(evil)",
            "fg": 'blue" onmouseover="x()',
            "title": "<img src=x onerror=alert(1)>",
            "sub": "<b>sub</b>",
            "tag": "TAG<>",
        }
    ])
    html_out = "\n".join(captured)
    assert "<script>" not in html_out
    assert "<img" not in html_out
    assert "url(evil)" not in html_out
    assert "onmouseover" not in html_out
    assert "rgba(139, 92, 246, 0.22)" in html_out
    assert "#C4B5FD" in html_out


# ==============================================================================
# PR-H3: CI WORKFLOW STRUCTURE VALIDATION
# ==============================================================================
def test_ci_workflow_installs_ui_and_dev_dependencies():
    wf_path = REPO_ROOT / ".github" / "workflows" / "ci.yml"
    wf = yaml.safe_load(wf_path.read_text(encoding="utf-8"))
    steps = wf["jobs"]["test"]["steps"]
    runs = "\n".join(str(s.get("run", "")) for s in steps)
    assert "requirements-pinned.txt" in runs
    assert "pip install -e . --no-deps" in runs
    assert "pip check" in runs
    assert "streamlit" in runs and "plotly" in runs and "umap" in runs
    assert "pytest" in runs


# ==============================================================================
# PR-H4: CROSS-PROCESS LOCKING & CONCURRENT REGISTRY SAFETY
# ==============================================================================
def test_cross_process_lock_blocks_other_process_and_recovers_on_crash(tmp_path: Path):
    lock_path = tmp_path / "runs" / ".training.lock"
    child_code = (
        f"import sys, os, time; sys.path.insert(0, {str(REPO_ROOT / 'src')!r}); "
        f"from pathlib import Path; from vae_aug.registry.manager import CrossProcessLock; "
        f"lk = CrossProcessLock(Path({str(lock_path)!r}), timeout_seconds=0.0); "
        f"lk.acquire(); print('LOCKED', flush=True); "
        f"sys.stdin.readline(); os._exit(1)"  # Simulate abrupt crash without unlock()
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", child_code],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        ready = proc.stdout.readline().strip() if proc.stdout else ""
        assert ready == "LOCKED", f"Child failed to acquire lock: {proc.stderr.read() if proc.stderr else ''}"

        # While child holds lock, parent MUST fail fast with LockAcquisitionError
        with pytest.raises(LockAcquisitionError):
            with CrossProcessLock(lock_path, timeout_seconds=0.0):
                pytest.fail("Should not have acquired lock held by another process")

        # Simulate abrupt crash (os._exit(1) without calling release)
        assert proc.stdin is not None
        proc.stdin.write("crash\n")
        proc.stdin.flush()
        proc.wait(timeout=10)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)

    # OS kernel auto-released lock -> parent acquires cleanly with ZERO manual unlink
    with CrossProcessLock(lock_path, timeout_seconds=1.0):
        assert lock_path.exists()


def test_runner_fails_fast_when_training_lock_held(tmp_path: Path):
    from vae_aug.config import PlatformConfig, PathConfig

    runs_dir = tmp_path / "runs"
    lock_path = runs_dir / ".training.lock"
    cfg = PlatformConfig(
        paths=PathConfig(
            repo_root=tmp_path,
            legacy_outputs_dir=tmp_path / "outputs",
            registry_dir=tmp_path / "registry",
            runs_dir=runs_dir,
            analyses_dir=tmp_path / "registry" / "analyses",
        )
    )
    with CrossProcessLock(lock_path, timeout_seconds=0.0):
        with pytest.raises(LockAcquisitionError):
            runner_mod.run_controlled_experiment(cfg=cfg, seeds=[42], variants=["A"], smoke_test=True)


def test_concurrent_write_registry_index_stays_valid_json(tmp_path: Path):
    reg_path = tmp_path / "registry" / "index.json"
    (tmp_path / "outputs").mkdir()
    errors: list[Exception] = []

    def worker():
        try:
            for _ in range(5):
                write_registry_index(repo_root=tmp_path, registry_path=reg_path, lock_timeout_seconds=10.0)
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)

    assert not errors
    parsed = json.loads(reg_path.read_text(encoding="utf-8"))
    assert parsed["schema_version"] == "1.0"
    assert isinstance(parsed["runs"], list)


# ==============================================================================
# PR-H5: STRUCTURED LOGGING & NO SILENT EXCEPTIONS
# ==============================================================================
def test_logging_utils_idempotent_and_invalid_level_fallback(caplog):
    level, warn = logging_utils.resolve_log_level("debug")
    assert level == logging.DEBUG and warn is None
    level_bad, warn_bad = logging_utils.resolve_log_level("NOT_A_LEVEL")
    assert level_bad == logging.INFO and warn_bad is not None

    logger_a = logging_utils.get_logger("test_mod")
    handler_count_1 = sum(1 for h in logging.getLogger("vae_aug").handlers if getattr(h, "_vaelab_handler", False))
    logger_b = logging_utils.get_logger("test_mod")
    handler_count_2 = sum(1 for h in logging.getLogger("vae_aug").handlers if getattr(h, "_vaelab_handler", False))
    assert logger_a is logger_b
    assert handler_count_1 == 1 and handler_count_2 == 1


def test_runner_logs_failure_manifest_persistence_errors(tmp_path: Path, monkeypatch, caplog):
    def boom(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(runner_mod, "_write_json_atomic", boom)
    with caplog.at_level(logging.ERROR, logger="vae_aug"):
        runner_mod._write_failure_manifest_safe(
            run_dir=tmp_path / "run_x",
            status="FAILED",
            badge="FAILED_RUN",
            exc=RuntimeError("original error"),
            smoke_test=True,
            seed_list=[42],
            variant_list=["A"],
            repo_root=tmp_path,
        )
    assert any("Failed to persist FAILED manifest" in r.message for r in caplog.records)


# ==============================================================================
# PR-M4, PR-M5, PR-L2, PR-L3, PR-L4
# ==============================================================================
def test_load_legacy_keras_model_passes_safe_mode_true(monkeypatch):
    seen_kwargs: dict = {}

    def fake_load(path, **kwargs):
        seen_kwargs.update(kwargs)
        return SimpleNamespace(path=path)

    monkeypatch.setattr(vae_mod.tf.keras.models, "load_model", fake_load)
    vae_mod.load_legacy_keras_model("dummy.keras")
    assert seen_kwargs.get("safe_mode") is True
    assert seen_kwargs.get("compile") is False


def test_resolve_safe_keras_home_respects_env_and_avoids_shared_temp(monkeypatch):
    monkeypatch.setenv("KERAS_HOME", "/custom/keras/dir")
    assert resolve_safe_keras_home() == Path("/custom/keras/dir")

    monkeypatch.delenv("KERAS_HOME", raising=False)
    fallback = resolve_safe_keras_home()
    shared_predictable = Path(tempfile.gettempdir()) / "keras_home_vae_aug"
    assert fallback != shared_predictable
    assert "vae_aug" in fallback.parts


def test_page6_uses_dynamic_schema_version_and_no_v11_hardcode():
    p6_src = (APP_DIR / "pages" / "6_Model_Training_Lab.py").read_text(encoding="utf-8")
    assert "v1.1 manifest" not in p6_src
    assert 'schema_ver = res["manifest"].get("schema_version"' in p6_src
    assert "LockAcquisitionError" in p6_src
    assert "validate_run_prefix" in p6_src


def test_home_peak_accuracy_kpi_notes_not_significant():
    home_src = (APP_DIR / "Home.py").read_text(encoding="utf-8")
    assert "NS vs A (Holm p = 1.0000)" in home_src


def test_page2_no_unused_invalidate_import_and_page5_empty_guard():
    p2_tree = ast.parse((APP_DIR / "pages" / "2_Latent_Space_Explorer.py").read_text(encoding="utf-8"))
    imported_names = {
        alias.name
        for node in ast.walk(p2_tree)
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
    }
    assert "invalidate_run_state" not in imported_names

    p5_src = (APP_DIR / "pages" / "5_Class_Wise_Analysis.py").read_text(encoding="utf-8")
    assert "if not rows:" in p5_src
