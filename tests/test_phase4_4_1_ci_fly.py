"""Phase 4.4.1 readiness tests: CI docker-build job, fly.toml template, production read-only mode."""

from __future__ import annotations

import sys
import tomllib
from pathlib import Path

import yaml
from streamlit.testing.v1 import AppTest

REPO_ROOT = Path(__file__).resolve().parents[1]
APP_DIR = REPO_ROOT / "app"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))


def test_ci_workflow_has_docker_build_gated_by_test_and_audit():
    wf = yaml.safe_load((REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8"))
    jobs = wf["jobs"]
    assert {"test", "dependency-audit", "docker-build"}.issubset(jobs.keys())

    docker_job = jobs["docker-build"]
    needs = docker_job.get("needs", [])
    assert "test" in needs and "dependency-audit" in needs

    build_step = next(s for s in docker_job["steps"] if "build-push-action" in str(s.get("uses", "")))
    assert build_step["with"]["push"] is False
    assert build_step["with"]["load"] is True
    assert build_step["with"]["file"] == "./Dockerfile"

    # No secrets referenced anywhere in CI workflow
    raw = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "secrets." not in raw


def test_fly_toml_parses_with_4gb_readonly_production_settings():
    raw = (REPO_ROOT / "fly.toml").read_text(encoding="utf-8")
    cfg = tomllib.loads(raw)

    assert cfg["env"]["VAE_LAB_ENV"] == "production"
    assert cfg["env"]["ENABLE_TRAINING"] == "false"
    assert cfg["env"]["KERAS_HOME"] == "/home/vaelab/.cache/keras"

    vm = cfg["vm"][0]
    assert vm["memory"] == "4gb"
    assert vm["cpus"] >= 2

    assert cfg["mounts"]["destination"] == "/app/outputs"
    assert cfg["http_service"]["internal_port"] == 8501
    assert cfg["http_service"]["force_https"] is True
    assert cfg["http_service"]["auto_stop_machines"] == "off"
    assert cfg["http_service"]["auto_start_machines"] is False
    assert cfg["http_service"]["min_machines_running"] == 1
    assert cfg["http_service"]["concurrency"]["type"] == "connections"

    # Service-level HTTP check controls proxy routing (unlike top-level [checks])
    hc = cfg["http_service"]["checks"][0]
    assert hc["protocol"] == "http"
    assert hc["method"] == "GET"
    assert hc["path"] == "/_stcore/health"
    assert hc["grace_period"] == "30s"
    assert "checks" not in cfg

    # No secrets or credentials in template
    for forbidden in ("password", "api_key", "secret", "token"):
        assert forbidden not in raw.lower()


def test_page8_disables_registry_refresh_in_production_readonly(monkeypatch):
    monkeypatch.setenv("VAE_LAB_ENV", "production")
    monkeypatch.delenv("ENABLE_TRAINING", raising=False)

    at = AppTest.from_file(str(APP_DIR / "pages" / "8_Model_Registry.py"), default_timeout=60).run()
    assert len(at.exception) == 0
    refresh_btn = next(b for b in at.button if b.label == "Refresh Registry Index")
    verify_btn = next(b for b in at.button if b.label == "Verify Frozen Baseline SHA-256")
    assert refresh_btn.disabled is True
    assert verify_btn.disabled is False
