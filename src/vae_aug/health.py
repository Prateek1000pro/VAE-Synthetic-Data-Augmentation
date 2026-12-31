"""Lightweight deployment health check (never loads TensorFlow models or mutates outputs)."""

from __future__ import annotations

import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

from vae_aug.config import REPO_ROOT, load_runtime_env_config
from vae_aug.registry.manager import (
    find_run_candidate_paths,
    find_run_vae_paths,
    load_registry_index,
    resolve_safe_repo_path,
    sha256_file,
)


def build_health_report(
    repo_root: Path = REPO_ROOT,
    *,
    verify_hashes: bool = False,
) -> Dict[str, Any]:
    """Reports app availability separately from research-artifact readiness.

    Does NOT import TensorFlow, load ``.keras`` checkpoints, trigger training, or write files.
    """
    env_cfg = load_runtime_env_config()
    reg_dir = env_cfg.registry_dir_override or (repo_root / "registry")
    index_path = reg_dir / "index.json"
    manifest_path = reg_dir / "baseline_manifest.json"
    analyses_dir = env_cfg.analyses_dir_override or (reg_dir / "analyses")
    gen_report_path = analyses_dir / "generative_quality_report.json"
    latent_cache_path = analyses_dir / "corrected_val_latent_cache.npz"

    app_status = "ok"
    missing_models: List[str] = []
    missing_data: List[str] = []
    hash_mismatches: List[Dict[str, str]] = []
    diagnostics: List[Dict[str, str]] = []
    runs: List[Dict[str, Any]] = []

    has_index = index_path.is_file()
    has_baseline_manifest = manifest_path.is_file()
    has_gen_report = gen_report_path.is_file()
    has_latent_cache = latent_cache_path.is_file()

    if has_index:
        try:
            index = load_registry_index(repo_root=repo_root, discover_runs=True)
            runs = index.get("runs", [])
            diagnostics = list(index.get("discovery_diagnostics", []))
        except Exception as exc:
            diagnostics.append({"path": str(index_path), "reason": f"{type(exc).__name__}: {exc}"})

    total_models = 0
    total_data = 0
    any_vae_ready = False
    any_candidates_ready = False
    any_summary_ready = False
    any_variant_metrics = False

    for r in runs:
        if r.get("summary_rows"):
            any_summary_ready = True
        if (r.get("detailed_metrics") or {}).get("metrics_by_variant"):
            any_variant_metrics = True
        if find_run_vae_paths(r, repo_root=repo_root) is not None:
            any_vae_ready = True
        if find_run_candidate_paths(r, repo_root=repo_root) is not None:
            any_candidates_ready = True

        for m in r.get("models", []):
            total_models += 1
            rel = m.get("path", "")
            try:
                fp = resolve_safe_repo_path(rel, repo_root=repo_root)
            except ValueError as exc:
                hash_mismatches.append({"path": rel, "error": str(exc)})
                continue
            if not fp.is_file():
                missing_models.append(rel)
                continue
            if verify_hashes:
                expected = (m.get("sha256") or m.get("sha256_prefix") or "").strip().lower()
                if expected:
                    actual = sha256_file(fp)
                    if not actual.startswith(expected):
                        hash_mismatches.append({"path": rel, "expected": expected[:12], "actual": actual[:12]})

        for _k, rel in (r.get("data_files") or {}).items():
            total_data += 1
            try:
                fp = resolve_safe_repo_path(rel, repo_root=repo_root)
            except ValueError as exc:
                hash_mismatches.append({"path": str(rel), "error": str(exc)})
                continue
            if not fp.is_file():
                missing_data.append(str(rel))

    if not runs:
        artifact_status = "missing"
    elif missing_models or missing_data or hash_mismatches:
        artifact_status = "degraded"
    else:
        artifact_status = "ready"

    features = {
        "home_dashboard": {
            "available": has_index and any_summary_ready,
            "reason": None if (has_index and any_summary_ready) else "Missing registry/index.json summary rows",
        },
        "vae_studio": {
            "available": any_vae_ready,
            "reason": None if any_vae_ready else "No hydrated VAE encoder/decoder .keras checkpoints found",
        },
        "latent_space_explorer": {
            "available": any_vae_ready or has_latent_cache,
            "reason": None if (any_vae_ready or has_latent_cache) else "Missing VAE checkpoints and latent cache",
        },
        "synthetic_generator": {
            "available": any_vae_ready,
            "reason": None if any_vae_ready else "No hydrated VAE encoder/decoder .keras checkpoints found",
        },
        "quality_and_filtering": {
            "available": any_candidates_ready,
            "reason": None if any_candidates_ready else "Missing candidate_metadata.csv / candidate .npy arrays",
        },
        "class_wise_analysis": {
            "available": any_candidates_ready or any_variant_metrics,
            "reason": None if (any_candidates_ready or any_variant_metrics) else "Missing candidate metadata and per-class variant metrics",
        },
        "model_training_lab": {
            "available": env_cfg.enable_training,
            "reason": None if env_cfg.enable_training else "Disabled in read-only mode (ENABLE_TRAINING=false)",
        },
        "experiment_comparison": {
            "available": has_index and any_summary_ready,
            "reason": None if (has_index and any_summary_ready) else "Missing registry/index.json summary rows",
        },
        "model_registry": {
            "available": has_index,
            "reason": None if has_index else "Missing registry/index.json",
        },
    }

    return {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "app_status": app_status,
        "artifact_status": artifact_status,
        "environment": env_cfg.environment,
        "training_enabled": env_cfg.enable_training,
        "runtime": {
            "python_version": sys.version.split()[0],
            "platform": platform.platform(),
        },
        "registry": {
            "index_present": has_index,
            "baseline_manifest_present": has_baseline_manifest,
            "generative_report_present": has_gen_report,
            "latent_cache_present": has_latent_cache,
            "run_count": len(runs),
            "models_expected": total_models,
            "data_files_expected": total_data,
        },
        "missing_models": sorted(set(missing_models)),
        "missing_data": sorted(set(missing_data)),
        "hash_mismatches": hash_mismatches,
        "hashes_verified": bool(verify_hashes),
        "discovery_diagnostics": diagnostics,
        "feature_availability": features,
    }
