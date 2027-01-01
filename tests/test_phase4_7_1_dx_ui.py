"""Phase 4.7.1 regression tests: path-only filtering, status accuracy, callout XSS safety, CLI summary, launcher hardening, and a11y CSS."""

from __future__ import annotations

import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from tests.artifact_utils import format_missing_reason, missing_registry_artifact_files

REPO_ROOT = Path(__file__).resolve().parents[1]
APP_DIR = REPO_ROOT / "app"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from components import shared as shared_mod  # noqa: E402
from components.theme import (  # noqa: E402
    _GLOBAL_CSS,
    build_sidebar_status_html,
    render_callout_html,
)


def _load_cli_module():
    spec = importlib.util.spec_from_file_location("vae_aug_cli_p471", REPO_ROOT / "scripts" / "cli.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ==============================================================================
# 1. PATH-ONLY SELECTOR FILTERING
# ==============================================================================
def test_path_only_helpers_never_hash_or_load(tmp_path: Path, monkeypatch):
    enc = tmp_path / "vae_encoder.keras"
    dec = tmp_path / "vae_decoder.keras"
    imgs = tmp_path / "all_candidate_images.npy"
    lbls = tmp_path / "all_candidate_labels.npy"
    meta = tmp_path / "candidate_metadata.csv"
    for f in (enc, dec, imgs, lbls, meta):
        f.write_bytes(b"placeholder")

    run = {
        "run_id": "synthetic_test_run",
        "models": [
            {"role": "vae_encoder", "path": "vae_encoder.keras"},
            {"role": "vae_decoder", "path": "vae_decoder.keras"},
        ],
        "data_files": {
            "all_candidate_images": "all_candidate_images.npy",
            "all_candidate_labels": "all_candidate_labels.npy",
            "candidate_metadata": "candidate_metadata.csv",
        },
    }

    def _forbid(*_args, **_kwargs):
        raise AssertionError("Selector filtering must NOT hash files or load arrays/CSVs")

    monkeypatch.setattr(shared_mod, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(shared_mod, "sha256_file", _forbid)
    monkeypatch.setattr(np, "load", _forbid)
    monkeypatch.setattr(pd, "read_csv", _forbid)

    assert shared_mod.has_run_vae_paths(run) is True
    assert shared_mod.has_run_candidate_paths(run) is True
    assert shared_mod.has_run_vae_paths({"run_id": "empty", "models": []}) is False
    assert shared_mod.has_run_candidate_paths({"run_id": "empty", "data_files": {}}) is False


def test_pages_1_to_5_use_path_only_selector_filters():
    for name in ("1_VAE_Studio.py", "2_Latent_Space_Explorer.py", "3_Synthetic_Generator.py"):
        src = (APP_DIR / "pages" / name).read_text(encoding="utf-8")
        assert "filter_fn=has_run_vae_paths" in src
        assert "get_run_vae_info" not in src

    p4_src = (APP_DIR / "pages" / "4_Quality_and_Filtering.py").read_text(encoding="utf-8")
    assert "filter_fn=has_run_candidate_paths" in p4_src
    assert "filter_fn=lambda r: get_run_candidates" not in p4_src

    p5_src = (APP_DIR / "pages" / "5_Class_Wise_Analysis.py").read_text(encoding="utf-8")
    assert "has_run_candidate_paths" in p5_src
    assert "get_run_candidates(r) is not None" not in p5_src
    assert "get_run_candidates(selected_run) is not None" not in p5_src


_MISSING_REG_ARTIFACTS = missing_registry_artifact_files()


@pytest.mark.skipif(
    bool(_MISSING_REG_ARTIFACTS),
    reason=format_missing_reason(_MISSING_REG_ARTIFACTS, label="registry artifact(s)"),
)
def test_path_only_helpers_match_legacy_selector_behavior_on_registry():
    reg = shared_mod.get_registry()
    runs = reg.get("runs", [])
    assert len(runs) >= 4
    for r in runs:
        assert shared_mod.has_run_vae_paths(r) == (shared_mod.get_run_vae_info(r) is not None)
        assert shared_mod.has_run_candidate_paths(r) == (shared_mod.get_run_candidates(r) is not None)


# ==============================================================================
# 2. ACCURATE SIDEBAR & DASHBOARD STATUS
# ==============================================================================
def test_sidebar_status_html_reflects_mode_and_verification_state():
    ro_unverified = build_sidebar_status_html(
        environment="production",
        training_enabled=False,
        hashes_verified=None,
    )
    assert "Read-Only Mode" in ro_unverified
    assert "Env: PRODUCTION" in ro_unverified
    assert "Training disabled" in ro_unverified
    assert "SHA-256 not verified" in ro_unverified
    assert "SHA-256 verified" not in ro_unverified
    assert "Archive Frozen" not in ro_unverified

    train_unverified = build_sidebar_status_html(
        environment="development",
        training_enabled=True,
        hashes_verified=None,
    )
    assert "Training Enabled" in train_unverified
    assert "Env: DEVELOPMENT" in train_unverified
    assert "Isolated runs/ allowed" in train_unverified
    assert "SHA-256 not verified" in train_unverified
    assert "SHA-256 verified" not in train_unverified

    verified = build_sidebar_status_html(
        environment="production",
        training_enabled=False,
        hashes_verified=True,
    )
    assert "SHA-256 verified" in verified

    mismatch = build_sidebar_status_html(
        environment="production",
        training_enabled=False,
        hashes_verified=False,
    )
    assert "SHA-256 mismatch" in mismatch
    assert "SHA-256 verified" not in mismatch


@pytest.mark.parametrize(
    ("env_mode", "enable_training", "expected_sidebar", "expected_orb"),
    [
        ("production", "false", "Read-Only Mode", "Local Read-Only Monitor"),
        ("development", "true", "Training Enabled", "Local Training Mode"),
    ],
)
def test_home_reflects_runtime_training_mode(monkeypatch, env_mode: str, enable_training: str, expected_sidebar: str, expected_orb: str):
    monkeypatch.setenv("VAE_LAB_ENV", env_mode)
    monkeypatch.setenv("ENABLE_TRAINING", enable_training)
    at = AppTest.from_file(str(APP_DIR / "Home.py"), default_timeout=60).run()
    assert len(at.exception) == 0

    sb_md = "\n".join(str(m.value) for m in at.sidebar.markdown)
    assert expected_sidebar in sb_md
    assert "SHA-256 not verified" in sb_md
    assert "SHA-256 verified" not in sb_md

    body_md = "\n".join(str(m.value) for m in at.markdown)
    assert expected_orb in body_md


# ==============================================================================
# 3. HOME BADGE WRAPPER FIX
# ==============================================================================
def test_home_badge_wrapper_is_single_well_formed_markdown_block():
    at = AppTest.from_file(str(APP_DIR / "Home.py"), default_timeout=60).run()
    assert len(at.exception) == 0

    raw_blocks = [str(m.value) for m in at.markdown]
    # No orphaned opening-only or closing-only wrapper calls
    assert not any(b.strip() == '<div style="text-align:right;">' for b in raw_blocks)
    assert not any(b.strip() == "</div>" for b in raw_blocks)

    wrapped = [b for b in raw_blocks if '<div style="text-align:right;">' in b]
    assert len(wrapped) >= 1
    for block in wrapped:
        assert "vl-badge" in block
        assert block.strip().endswith("</div>")


# ==============================================================================
# 4. RENDER_CALLOUT INLINE CODE & XSS SAFETY
# ==============================================================================
def test_render_callout_inline_code_and_xss_safety():
    # Normal inline code
    normal = render_callout_html("Failed for `run_alpha`.", tone="danger", title="Load Error")
    assert '<code class="vl-inline-code">run_alpha</code>' in normal
    assert "`" not in normal
    assert "<strong>Load Error:</strong>" in normal

    # Multiple inline-code spans
    multi = render_callout_html("Check `a.npy` and `b.csv` under `outputs/`.", tone="info")
    assert multi.count('<code class="vl-inline-code">') == 3
    assert "`" not in multi

    # HTML tags outside and inside inline code are strictly escaped
    html_tags = render_callout_html("<b>bold</b> and `<i>italic</i>`", tone="warning")
    assert "&lt;b&gt;bold&lt;/b&gt;" in html_tags
    assert '<code class="vl-inline-code">&lt;i&gt;italic&lt;/i&gt;</code>' in html_tags
    assert "<b>" not in html_tags and "<i>" not in html_tags

    # Malicious script-like payload
    xss = render_callout_html("<script>alert(1)</script> `<img src=x onerror=alert(2)>`", tone="danger")
    assert "<script" not in xss.lower()
    assert "<img" not in xss.lower()
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in xss
    assert '&lt;img src=x onerror=alert(2)&gt;' in xss

    # Empty message
    empty = render_callout_html("", tone="neutral")
    assert 'class="vl-callout"' in empty

    # Lone unmatched backtick stays safely escaped without broken <code> tag
    lone = render_callout_html("unmatched ` tick", tone="info")
    assert "<code" not in lone
    assert "unmatched ` tick" in lone


# ==============================================================================
# 5. CLI HEALTH SUMMARY
# ==============================================================================
def test_cli_health_default_json_and_summary_mode(tmp_path: Path, capsys, monkeypatch):
    cli = _load_cli_module()
    monkeypatch.setenv("VAE_LAB_ENV", "production")
    monkeypatch.setenv("ENABLE_TRAINING", "false")

    # Default remains JSON
    rc_json = cli.main(["health"], repo_root=REPO_ROOT)
    assert rc_json == 0
    payload = json.loads(capsys.readouterr().out)
    assert "app_status" in payload and "artifact_status" in payload and "registry" in payload

    # Summary mode matches dynamic report values
    rc_sum = cli.main(["health", "--summary"], repo_root=REPO_ROOT)
    assert rc_sum == 0
    out_sum = capsys.readouterr().out.strip().splitlines()
    assert out_sum[0] == "VAE LAB HEALTH"
    assert f"Application: {payload['app_status'].upper()}" in out_sum
    assert f"Artifacts: {payload['artifact_status'].upper()}" in out_sum
    assert f"Runs: {payload['registry']['run_count']}" in out_sum
    assert f"Models: {payload['registry']['models_expected']}" in out_sum
    assert f"Data files: {payload['registry']['data_files_expected']}" in out_sum
    assert f"Mismatches: {len(payload['hash_mismatches'])}" in out_sum
    assert "Training: DISABLED" in out_sum

    # Missing repo dir -> MISSING summary + strict exits 1
    rc_miss = cli.main(["health", "--summary", "--strict"], repo_root=tmp_path)
    assert rc_miss == 1
    miss_out = capsys.readouterr().out
    assert "Artifacts: MISSING" in miss_out
    assert "Runs: 0" in miss_out


def test_cli_health_summary_reports_degraded_missing_counts(tmp_path: Path, capsys, monkeypatch):
    cli = _load_cli_module()
    reg_dir = tmp_path / "registry"
    reg_dir.mkdir()
    index = {
        "schema_version": "1.0",
        "runs": [
            {
                "run_id": "r1",
                "display_name": "R1",
                "source_dir": "runs/r1",
                "models": [{"role": "vae_encoder", "path": "runs/r1/missing_enc.keras"}],
                "data_files": {"meta": "runs/r1/missing_meta.csv"},
            }
        ],
    }
    (reg_dir / "index.json").write_text(json.dumps(index), encoding="utf-8")
    monkeypatch.setenv("VAE_LAB_ENV", "development")
    monkeypatch.setenv("ENABLE_TRAINING", "true")
    monkeypatch.setenv("VAE_LAB_REGISTRY_DIR", str(reg_dir))
    monkeypatch.setenv("VAE_LAB_ANALYSES_DIR", str(reg_dir / "analyses"))

    rc = cli.main(["health", "--summary", "--strict"], repo_root=tmp_path)
    assert rc == 1
    out = capsys.readouterr().out
    assert "Artifacts: DEGRADED" in out
    assert "Missing: 1 models, 1 data files" in out
    assert "Training: ENABLED" in out


# ==============================================================================
# 6. POWERSHELL LAUNCHER HARDENING (WINDOWS)
# ==============================================================================
@pytest.mark.skipif(sys.platform != "win32", reason="Windows PowerShell 5.1 launcher test")
def test_launcher_ascii_encoding_and_ps51_parse():
    launcher = REPO_ROOT / "scripts" / "start_vaelab.ps1"
    raw = launcher.read_bytes()
    assert all(b < 128 for b in raw), "Launcher must remain strictly ASCII-only for PowerShell 5.1"

    text = raw.decode("ascii")
    assert "[ValidateRange(1, 65535)]" in text
    assert '"--summary"' in text
    assert '"--server.headless", "true"' in text
    assert '"127.0.0.1"' in text
    assert "requirements-pinned.txt" in text

    parse_cmd = (
        "$errs = $null; $toks = $null; "
        f"[System.Management.Automation.Language.Parser]::ParseFile('{launcher}', [ref]$toks, [ref]$errs) | Out-Null; "
        "if ($errs.Count -gt 0) { $errs | ForEach-Object { Write-Output $_.Message }; exit 1 }"
    )
    res = subprocess.run(
        ["powershell.exe", "-NoProfile", "-Command", parse_cmd],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"PS 5.1 parse errors: {res.stdout}\n{res.stderr}"


@pytest.mark.skipif(sys.platform != "win32", reason="Windows PowerShell 5.1 launcher test")
@pytest.mark.parametrize("bad_port", ["0", "70000"])
def test_launcher_rejects_invalid_port(bad_port: str):
    launcher = REPO_ROOT / "scripts" / "start_vaelab.ps1"
    res = subprocess.run(
        [
            "powershell.exe",
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(launcher),
            "-Port",
            bad_port,
            "-DryRun",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode != 0
    combined = (res.stdout + res.stderr).lower()
    assert "port" in combined or "validate" in combined


@pytest.mark.skipif(sys.platform != "win32", reason="Windows PowerShell 5.1 launcher test")
def test_launcher_dry_run_summary_and_env_restoration():
    launcher = REPO_ROOT / "scripts" / "start_vaelab.ps1"
    check_cmd = (
        "$env:VAE_LAB_ENV = 'test'; "
        "$env:ENABLE_TRAINING = 'true'; "
        "$env:PYTHONPATH = 'C:\\sentinel_path'; "
        f"& '{launcher}' -DryRun -VenvPath '{Path(sys.executable).parents[1]}'; "
        "$rc = $LASTEXITCODE; "
        "Write-Output \"RC=$rc\"; "
        "Write-Output \"RESTORED_ENV=$env:VAE_LAB_ENV\"; "
        "Write-Output \"RESTORED_TR=$env:ENABLE_TRAINING\"; "
        "Write-Output \"RESTORED_PP=$env:PYTHONPATH\""
    )
    res = subprocess.run(
        ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", check_cmd],
        capture_output=True,
        text=True,
        check=False,
    )
    out = res.stdout
    assert "RC=0" in out, f"DryRun failed:\n{out}\n{res.stderr}"
    assert "VAE LAB HEALTH" in out
    assert "--server.address 127.0.0.1" in out
    assert "--server.port 8501" in out
    assert "--server.headless true" in out
    assert "RESTORED_ENV=test" in out
    assert "RESTORED_TR=true" in out
    assert "RESTORED_PP=C:\\sentinel_path" in out


@pytest.mark.skipif(sys.platform != "win32", reason="Windows PowerShell 5.1 launcher test")
def test_launcher_missing_dependency_reports_actionable_error(tmp_path: Path):
    launcher = REPO_ROOT / "scripts" / "start_vaelab.ps1"
    empty_venv = tmp_path / "empty_venv"
    venv_res = subprocess.run(
        [sys.executable, "-m", "venv", "--without-pip", str(empty_venv)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert venv_res.returncode == 0, f"Failed to create empty test venv: {venv_res.stderr}"

    res = subprocess.run(
        [
            "powershell.exe",
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(launcher),
            "-VenvPath",
            str(empty_venv),
            "-DryRun",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 3, f"Expected exit 3, got {res.returncode}\nSTDOUT:{res.stdout}\nSTDERR:{res.stderr}"
    assert "Required packages are missing from the configured virtual environment" in res.stderr
    assert "requirements-pinned.txt" in res.stderr
    assert "tensorflow" in res.stderr


# ==============================================================================
# 7. ACCESSIBILITY CSS & CONTRAST
# ==============================================================================
def test_accessibility_css_rules_and_wcag_contrast():
    assert ":focus-visible" in _GLOBAL_CSS
    assert "outline: 2px solid #38BDF8" in _GLOBAL_CSS
    assert "@media (prefers-reduced-motion: reduce)" in _GLOBAL_CSS
    assert "transform: none !important" in _GLOBAL_CSS
    assert "transition-duration: 0.01ms !important" in _GLOBAL_CSS

    # Verify balanced braces inside <style> block
    m = re.search(r"<style>(.*)</style>", _GLOBAL_CSS, re.DOTALL)
    assert m is not None
    css_body = m.group(1)
    assert css_body.count("{") == css_body.count("}")

    def _lum(hex_color: str) -> float:
        h = hex_color.lstrip("#")
        rgb = [int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4)]
        lin = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
        return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]

    def _contrast(fg: str, bg: str) -> float:
        l1, l2 = sorted((_lum(fg), _lum(bg)), reverse=True)
        return (l1 + 0.05) / (l2 + 0.05)

    # Confirm focus ring and key text tokens maintain WCAG AA (>= 4.5:1 text, >= 3.0:1 UI focus)
    assert _contrast("#38BDF8", "#150B2E") >= 3.0
    assert _contrast("#F5F3FF", "#0C071A") >= 4.5
    assert _contrast("#A59BC4", "#180F32") >= 4.5
    assert _contrast("#8B7EB0", "#1A0E3A") >= 4.5
