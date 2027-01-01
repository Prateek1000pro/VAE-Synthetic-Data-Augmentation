"""Shared helpers for artifact-aware pytest conditions (fresh-clone CI compatibility).

Many historical research binaries (``*.keras``, ``*.npy``) under ``outputs/`` are
intentionally Git-ignored and therefore absent from a fresh GitHub clone. Use these
helpers to skip only tests that genuinely require specific missing local artifacts,
while preserving full execution locally whenever those files are present.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

CORRECTED_VAE_FILES: tuple[str, ...] = (
    "outputs/corrected_experiment/models/vae_encoder.keras",
    "outputs/corrected_experiment/models/vae_decoder.keras",
)

LEGACY_VAE_FILES: tuple[str, ...] = (
    "outputs/results/vae_encoder.keras",
    "outputs/results/vae_decoder.keras",
)

EXP_A_CANDIDATE_FILES: tuple[str, ...] = (
    "outputs/filtered_experiment/data/all_candidate_images.npy",
    "outputs/filtered_experiment/data/all_candidate_labels.npy",
    "outputs/filtered_experiment/data/candidate_metadata.csv",
)


def missing_files(rel_paths: Sequence[str], repo_root: Path = REPO_ROOT) -> list[str]:
    """Return sorted relative POSIX paths that do not exist as files under ``repo_root``."""
    return sorted(rel for rel in set(rel_paths) if not (repo_root / rel).is_file())


def missing_baseline_manifest_files(repo_root: Path = REPO_ROOT) -> list[str]:
    """Return baseline manifest file entries absent under ``repo_root``."""
    manifest_path = repo_root / "registry" / "baseline_manifest.json"
    if not manifest_path.is_file():
        return ["registry/baseline_manifest.json"]
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    files = list((data.get("files") or {}).keys())
    return missing_files(files, repo_root=repo_root)


def missing_registry_artifact_files(repo_root: Path = REPO_ROOT) -> list[str]:
    """Return model and data file paths listed in ``registry/index.json`` absent under ``repo_root``."""
    index_path = repo_root / "registry" / "index.json"
    if not index_path.is_file():
        return ["registry/index.json"]
    data = json.loads(index_path.read_text(encoding="utf-8"))
    paths: list[str] = []
    for run in data.get("runs", []):
        for model in run.get("models", []):
            rel = model.get("path")
            if isinstance(rel, str) and rel:
                paths.append(rel)
        for rel in (run.get("data_files") or {}).values():
            if isinstance(rel, str) and rel:
                paths.append(rel)
    return missing_files(paths, repo_root=repo_root)


def format_missing_reason(missing: Sequence[str], *, label: str = "required artifact(s)") -> str:
    """Build a concise, informative pytest skip reason naming missing files."""
    if not missing:
        return ""
    preview = ", ".join(missing[:3])
    extra = f" (+{len(missing) - 3} more)" if len(missing) > 3 else ""
    return (
        f"Skipped in fresh clone: missing {len(missing)} Git-ignored local {label}: "
        f"{preview}{extra}"
    )


def requires_artifacts(*rel_paths: str, repo_root: Path = REPO_ROOT):
    """Skip a test only when one or more of its exact required artifact files are absent."""
    missing = missing_files(rel_paths, repo_root=repo_root)
    return pytest.mark.skipif(
        bool(missing),
        reason=format_missing_reason(missing),
    )
