"""Phase 4.3 governance regression tests: CI pip-audit, docs accuracy, YAML keys, hygiene."""

from __future__ import annotations

import ast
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


def test_ci_pillow_exception_is_narrowly_scoped_and_strict():
    wf = yaml.safe_load((REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8"))
    audit_steps = wf["jobs"]["dependency-audit"]["steps"]
    audit_cmd = "\n".join(str(s.get("run", "")) for s in audit_steps if "pip-audit" in str(s.get("run", "")))
    assert "--strict" in audit_cmd
    ignored = re.findall(r"--ignore-vuln\s+(\S+)", audit_cmd)
    assert ignored == ["GHSA-rr9w-vmjp-9cg9"], (
        f"Expected only the single temporary Pillow exception GHSA-rr9w-vmjp-9cg9, got: {ignored}"
    )


def _scan_py_for_pillow_risks(py_path: Path) -> list[str]:
    """AST scan for ImageMath imports/calls, Image.open decoding, and st.file_uploader paths.

    Limitations: static AST inspection ignores comments/docstrings accurately, but cannot
    detect dynamic imports (e.g., importlib.import_module), getattr() indirection, or
    transitive usage inside third-party dependencies.
    """
    tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
    findings: list[str] = []

    pil_aliases: set[str] = set()
    image_aliases: set[str] = set()
    imagemath_aliases: set[str] = set()
    streamlit_aliases: set[str] = set()
    direct_risky_funcs: dict[str, str] = {}

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                name = alias.name
                asname = alias.asname or name.split(".")[0]
                if name == "PIL":
                    pil_aliases.add(asname)
                elif name == "PIL.Image":
                    image_aliases.add(alias.asname or "PIL.Image")
                elif name == "PIL.ImageMath" or name == "ImageMath":
                    imagemath_aliases.add(asname)
                    findings.append(f"{py_path}:{node.lineno}: imports {name} (reassess GHSA-rr9w-vmjp-9cg9)")
                elif name == "streamlit":
                    streamlit_aliases.add(asname)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod == "PIL":
                for alias in node.names:
                    asname = alias.asname or alias.name
                    if alias.name == "Image":
                        image_aliases.add(asname)
                    elif alias.name == "ImageMath":
                        imagemath_aliases.add(asname)
                        findings.append(f"{py_path}:{node.lineno}: imports PIL.ImageMath (reassess GHSA-rr9w-vmjp-9cg9)")
            elif mod == "PIL.ImageMath" or mod == "ImageMath":
                for alias in node.names:
                    asname = alias.asname or alias.name
                    findings.append(
                        f"{py_path}:{node.lineno}: imports {mod}.{alias.name} (reassess GHSA-rr9w-vmjp-9cg9)"
                    )
                    if alias.name in ("eval", "lambda_eval"):
                        direct_risky_funcs[asname] = f"{mod}.{alias.name}"
            elif mod == "PIL.Image":
                for alias in node.names:
                    if alias.name == "open":
                        asname = alias.asname or alias.name
                        direct_risky_funcs[asname] = "PIL.Image.open"
            elif mod == "streamlit":
                for alias in node.names:
                    if alias.name == "file_uploader":
                        asname = alias.asname or alias.name
                        direct_risky_funcs[asname] = "streamlit.file_uploader"

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Name) and func.id in direct_risky_funcs:
            findings.append(
                f"{py_path}:{node.lineno}: calls {direct_risky_funcs[func.id]}() (reassess GHSA-rr9w-vmjp-9cg9)"
            )
        elif isinstance(func, ast.Attribute):
            # Track full dotted name (e.g., PIL.Image.open, st.file_uploader, ImageMath.lambda_eval)
            parts: list[str] = [func.attr]
            cur = func.value
            while isinstance(cur, ast.Attribute):
                parts.append(cur.attr)
                cur = cur.value
            if isinstance(cur, ast.Name):
                parts.append(cur.id)
                parts.reverse()
                dotted = ".".join(parts)
                root = parts[0]
                if func.attr == "open" and (
                    root in image_aliases
                    or (root in pil_aliases and len(parts) >= 3 and parts[1] == "Image")
                ):
                    findings.append(
                        f"{py_path}:{node.lineno}: calls {dotted}() (reassess GHSA-rr9w-vmjp-9cg9)"
                    )
                elif func.attr in ("eval", "lambda_eval") and (
                    root in imagemath_aliases
                    or (root in pil_aliases and len(parts) >= 3 and parts[1] == "ImageMath")
                ):
                    findings.append(
                        f"{py_path}:{node.lineno}: calls {dotted}() (reassess GHSA-rr9w-vmjp-9cg9)"
                    )
                elif func.attr == "file_uploader" and root in streamlit_aliases:
                    findings.append(
                        f"{py_path}:{node.lineno}: calls {dotted}() (reassess GHSA-rr9w-vmjp-9cg9)"
                    )
                elif root == "PIL" and len(parts) == 3 and parts[1] == "Image" and parts[2] == "open":
                    findings.append(
                        f"{py_path}:{node.lineno}: calls {dotted}() (reassess GHSA-rr9w-vmjp-9cg9)"
                    )
    return findings


def test_production_code_does_not_expose_pillow_imagemath_or_tiff_upload_paths():
    py_files = sorted(
        p for d in ("app", "src") for p in (REPO_ROOT / d).rglob("*.py")
    )
    assert py_files, "Expected Python files under app/ and src/"
    all_findings: list[str] = []
    for py_path in py_files:
        all_findings.extend(_scan_py_for_pillow_risks(py_path))
    assert not all_findings, (
        "Detected functionality that invalidates the temporary Pillow GHSA-rr9w-vmjp-9cg9 "
        "exception (reassess CVE-2026-137940 before proceeding):\n" + "\n".join(all_findings)
    )


def test_streamlit_config_suppresses_browser_error_details():
    import tomllib

    cfg_path = REPO_ROOT / ".streamlit" / "config.toml"
    cfg = tomllib.loads(cfg_path.read_text(encoding="utf-8"))
    # In Streamlit 1.69.0, boolean false is deprecated and maps to "stacktrace" (still exposes
    # tracebacks in the browser). "none" keeps full details in server logs only.
    assert cfg["client"]["showErrorDetails"] == "none"
    assert cfg["client"]["toolbarMode"] == "minimal"
    assert cfg["browser"]["gatherUsageStats"] is False


def test_streamlit_config_enforces_localhost_only_binding():
    import tomllib

    cfg_path = REPO_ROOT / ".streamlit" / "config.toml"
    cfg = tomllib.loads(cfg_path.read_text(encoding="utf-8"))
    assert cfg["server"]["address"] == "127.0.0.1"
    assert cfg["server"]["port"] == 8501
    assert cfg["client"]["showErrorDetails"] == "none"
    assert cfg["client"]["toolbarMode"] == "minimal"
    assert cfg["browser"]["gatherUsageStats"] is False
