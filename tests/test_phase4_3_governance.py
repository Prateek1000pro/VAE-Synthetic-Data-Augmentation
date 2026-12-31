"""Phase 4.3 governance regression tests: CI pip-audit, docs accuracy, YAML keys, hygiene."""

from __future__ import annotations

import re
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_ci_workflow_has_strict_dependency_audit_job():
    wf = yaml.safe_load((REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8"))
    assert "test" in wf["jobs"]
    assert "dependency-audit" in wf["jobs"]

    audit_job = wf["jobs"]["dependency-audit"]
    runs = "\n".join(str(s.get("run", "")) for s in audit_job["steps"])
    assert "pip-audit" in runs
    assert "requirements-pinned.txt" in runs
    assert "--strict" in runs
    # Ensure audit failures are never silently masked
    assert not audit_job.get("continue-on-error", False)
    for step in audit_job["steps"]:
        assert not step.get("continue-on-error", False)


def test_docs_match_cli_subcommands_and_env_vars():
    platform_doc = (REPO_ROOT / "PLATFORM_GUIDE.md").read_text(encoding="utf-8")
    deploy_doc = (REPO_ROOT / "DEPLOYMENT_GUIDE.md").read_text(encoding="utf-8")
    readme_doc = (REPO_ROOT / "README.md").read_text(encoding="utf-8")

    # CLI commands documented accurately
    for cmd in ("list", "inspect", "health", "hydrate", "index", "run"):
        assert f"scripts/cli.py {cmd}" in platform_doc

    # Environment variables documented in DEPLOYMENT_GUIDE.md
    for var in (
        "VAE_LAB_ENV",
        "ENABLE_TRAINING",
        "LOG_LEVEL",
        "KERAS_HOME",
        "VAE_LAB_CACHE_TTL_SECONDS",
        "VAE_LAB_OUTPUTS_DIR",
        "VAE_LAB_REGISTRY_DIR",
        "VAE_LAB_RUNS_DIR",
        "VAE_LAB_ANALYSES_DIR",
        "VAE_LAB_ARTIFACT_SOURCE_DIR",
    ):
        assert var in deploy_doc

    # Key governance statements preserved
    assert "requirements-pinned.txt" in platform_doc
    assert "ENABLE_TRAINING=false" in deploy_doc
    assert "not yet built" in deploy_doc.lower() or "no docker build" in deploy_doc.lower()
    assert "PLATFORM_GUIDE.md" in readme_doc
    assert "DEPLOYMENT_GUIDE.md" in readme_doc
    # Original README author section preserved
    assert "https://github.com/Prateek1000pro" in readme_doc


def test_docs_contain_no_personal_profile_paths_or_credentials():
    secret_re = re.compile(r"C:\\Users|ghp_[A-Za-z0-9]{10,}|sk-[A-Za-z0-9]{10,}|password\s*=", re.IGNORECASE)
    for name in ("PLATFORM_GUIDE.md", "DEPLOYMENT_GUIDE.md", "README.md"):
        content = (REPO_ROOT / name).read_text(encoding="utf-8")
        assert not secret_re.search(content), f"Found unexpected personal path or credential pattern in {name}"


def test_all_yaml_configs_parse_cleanly_with_existing_defaults_preserved():
    base = yaml.safe_load((REPO_ROOT / "configs" / "base.yaml").read_text(encoding="utf-8"))
    vae = yaml.safe_load((REPO_ROOT / "configs" / "vae.yaml").read_text(encoding="utf-8"))
    exp_b = yaml.safe_load((REPO_ROOT / "configs" / "experiments" / "experiment_b.yaml").read_text(encoding="utf-8"))

    assert base["dataset"]["val_size"] == 6000
    assert base["reproducibility"]["random_seed"] == 42
    assert vae["vae"]["latent_dim"] == 16
    assert vae["filtering"]["confidence_threshold"] == 0.80
    assert exp_b["traditional_augmentation"]["horizontal_flip"] is False
    assert exp_b["traditional_augmentation"]["vertical_flip"] is False
