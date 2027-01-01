"""Phase 4.4.3 regression tests for DCK-C1 (config.py Docker packaging & legacy import closure)."""

from __future__ import annotations

import ast
import fnmatch
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]


def _parse_dockerignore_patterns(path: Path) -> list[str]:
    patterns: list[str] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        patterns.append(line)
    return patterns


def _is_dockerignored(rel_path: str, patterns: list[str]) -> bool:
    ignored = False
    for pat in patterns:
        negated = pat.startswith("!")
        body = pat[1:] if negated else pat
        body_norm = body.rstrip("/")
        if fnmatch.fnmatch(rel_path, body_norm) or fnmatch.fnmatch(Path(rel_path).name, body_norm):
            ignored = not negated
    return ignored


def _parse_dockerfile_copy_sources(path: Path) -> tuple[str, set[str]]:
    workdir = "/"
    copied: set[str] = set()
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line.upper().startswith("WORKDIR "):
            workdir = line.split(None, 1)[1].strip()
        elif line.upper().startswith("COPY "):
            parts = line.split()[1:]
            if len(parts) >= 2:
                dest = parts[-1]
                sources = parts[:-1]
                if dest in ("./", ".", workdir, f"{workdir.rstrip('/')}/") or dest.endswith("/"):
                    for src in sources:
                        copied.add(src.rstrip("/"))
                else:
                    for src in sources:
                        copied.add(src.rstrip("/"))
    return workdir, copied


def test_config_py_included_in_docker_build_context_and_copied_to_app():
    patterns = _parse_dockerignore_patterns(REPO_ROOT / ".dockerignore")
    assert not _is_dockerignored("config.py", patterns), "config.py must NOT be excluded by .dockerignore"

    workdir, copied = _parse_dockerfile_copy_sources(REPO_ROOT / "Dockerfile")
    assert workdir == "/app"
    assert "config.py" in copied, "Dockerfile must explicitly COPY config.py into /app"
    assert "models" in copied, "Dockerfile must COPY models/ into /app"


def test_legacy_models_import_closure_is_copied_into_docker_image():
    patterns = _parse_dockerignore_patterns(REPO_ROOT / ".dockerignore")
    _workdir, copied = _parse_dockerfile_copy_sources(REPO_ROOT / "Dockerfile")

    # Collect top-level local imports used by models/*.py and config.py
    checked_files = sorted((REPO_ROOT / "models").glob("*.py")) + [REPO_ROOT / "config.py"]
    stdlib = set(sys.stdlib_module_names)
    known_external = {"tensorflow", "keras", "numpy", "pandas", "scipy", "sklearn", "statsmodels"}

    missing_from_image: list[str] = []
    for py_file in checked_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            mod_name = None
            if isinstance(node, ast.Import):
                for alias in node.names:
                    mod_name = alias.name.split(".")[0]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                mod_name = node.module.split(".")[0]
            if not mod_name or mod_name in stdlib or mod_name in known_external:
                continue
            local_py = REPO_ROOT / f"{mod_name}.py"
            local_pkg = REPO_ROOT / mod_name
            if local_py.is_file():
                rel = f"{mod_name}.py"
                if _is_dockerignored(rel, patterns) or rel not in copied:
                    missing_from_image.append(f"{py_file.name} -> {rel}")
            elif local_pkg.is_dir():
                if _is_dockerignored(mod_name, patterns) or mod_name not in copied:
                    missing_from_image.append(f"{py_file.name} -> {mod_name}/")

    assert not missing_from_image, f"Legacy runtime imports missing from Docker image: {missing_from_image}"


def test_legacy_import_chain_and_sampling_registration():
    import config  # noqa: F401
    import models.cnn  # noqa: F401
    import models.vae
    import tensorflow as tf

    assert hasattr(models.vae, "Sampling")
    assert tf.keras.utils.get_registered_object("models.vae>Sampling") is models.vae.Sampling


def test_ci_docker_smoke_test_validates_legacy_imports_and_sampling():
    wf = yaml.safe_load((REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8"))
    docker_job = wf["jobs"]["docker-build"]
    assert "test" in docker_job["needs"] and "dependency-audit" in docker_job["needs"]

    build_step = next(s for s in docker_job["steps"] if "build-push-action" in str(s.get("uses", "")))
    assert build_step["with"]["push"] is False
    assert build_step["with"]["load"] is True

    smoke_step = next(s for s in docker_job["steps"] if "docker run" in str(s.get("run", "")))
    cmd = smoke_step["run"]
    for token in (
        "vae_aug",
        "config",
        "models.vae",
        "models.cnn",
        "Sampling",
        "VAE_LAB_ENV",
        "ENABLE_TRAINING",
    ):
        assert token in cmd, f"Missing {token!r} in CI docker-build smoke test"
