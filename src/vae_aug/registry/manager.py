"""Read-only historical artifact indexing and versioned model/run registry manager."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List
import pandas as pd

from vae_aug.config import REPO_ROOT


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _safe_json(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        return {}
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _safe_csv_rows(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    return pd.read_csv(path).to_dict(orient="records")


def _model_entry(path: Path, role: str, repo_root: Path) -> Dict[str, Any]:
    return {
        "role": role,
        "path": path.relative_to(repo_root).as_posix(),
        "size_bytes": int(path.stat().st_size),
        "sha256_prefix": sha256_file(path)[:12],
    }


def build_legacy_registry_index(
    repo_root: Path = REPO_ROOT,
    outputs_dir: Path | None = None,
) -> Dict[str, Any]:
    """Scans existing outputs/ strictly read-only and returns a unified registry index."""
    out = outputs_dir or (repo_root / "outputs")
    runs: List[Dict[str, Any]] = []

    # 1. Legacy notebook-faithful experiment
    legacy_dir = out / "results"
    if legacy_dir.is_dir():
        b_json = _safe_json(legacy_dir / "baseline_results.json")
        a_json = _safe_json(legacy_dir / "augmented_results.json")
        csv_rows = _safe_csv_rows(legacy_dir / "final_results_summary.csv")
        models = [
            _model_entry(legacy_dir / fn, role, repo_root)
            for fn, role in [
                ("baseline_cnn.keras", "baseline_cnn"),
                ("vae_augmented_cnn.keras", "augmented_cnn"),
                ("vae_encoder.keras", "vae_encoder"),
                ("vae_decoder.keras", "vae_decoder"),
            ]
            if (legacy_dir / fn).is_file()
        ]
        runs.append(
            {
                "run_id": "legacy_v1_archived",
                "display_name": "Legacy Notebook-Faithful Pipeline (v1)",
                "source_dir": "outputs/results",
                "read_only": True,
                "integrity_badge": "LEGACY_CONFOUNDED",
                "integrity_note": (
                    "VAE trained on full 60k (validation leakage); unshuffled validation_split=0.1 "
                    "created ~77% synthetic val set; Augmented CNN received +4,500 extra real training images. "
                    "Baseline/Augmented JSONs omitted metrics due to Bug B1."
                ),
                "seed": None,
                "split": "60k train (unstratified, 10% tail val), 10k test",
                "models": models,
                "data_files": {},
                "summary_rows": csv_rows,
                "histories": {
                    "baseline_cnn": b_json.get("history", {}),
                    "augmented_cnn": a_json.get("history", {}),
                },
                "metrics_overview": {
                    "baseline_test_accuracy_pct": b_json.get("test_accuracy_pct"),
                    "augmented_test_accuracy_pct": a_json.get("test_accuracy_pct"),
                },
            }
        )

    # 2. Corrected experiment
    corr_dir = out / "corrected_experiment"
    if corr_dir.is_dir():
        cfg = _safe_json(corr_dir / "experiment_config.json")
        hist = _safe_json(corr_dir / "results" / "training_histories.json")
        metrics = _safe_json(corr_dir / "results" / "corrected_metrics.json")
        models_dir = corr_dir / "models"
        models = [
            _model_entry(models_dir / fn, role, repo_root)
            for fn, role in [
                ("baseline_cnn.keras", "baseline_cnn"),
                ("vae_augmented_cnn.keras", "augmented_cnn"),
                ("vae_encoder.keras", "vae_encoder"),
                ("vae_decoder.keras", "vae_decoder"),
            ]
            if (models_dir / fn).is_file()
        ]
        runs.append(
            {
                "run_id": "corrected_v2_seed42",
                "display_name": "Corrected Leakage-Free Experiment (v2)",
                "source_dir": "outputs/corrected_experiment",
                "read_only": True,
                "integrity_badge": "CORRECTED_SINGLE_SEED",
                "integrity_note": (
                    "Stratified 54k/6k/10k split, zero validation leakage, shuffled augmented training, "
                    "explicit validation_data. Single seed (42); synthetic pool capped at 500 real/class."
                ),
                "seed": cfg.get("random_seed", 42),
                "split": "54,000 train / 6,000 val / 10,000 test (stratified)",
                "models": models,
                "data_files": {
                    k: (corr_dir / "data" / fn).relative_to(repo_root).as_posix()
                    for k, fn in [
                        ("synthetic_images", "synthetic_images.npy"),
                        ("synthetic_labels", "synthetic_labels.npy"),
                        ("baseline_preds", "baseline_test_predictions.npy"),
                        ("augmented_preds", "augmented_test_predictions.npy"),
                        ("test_labels", "test_labels.npy"),
                    ]
                    if (corr_dir / "data" / fn).is_file()
                },
                "summary_rows": _safe_csv_rows(corr_dir / "final_results_summary.csv"),
                "histories": hist,
                "config": cfg,
                "detailed_metrics": metrics,
            }
        )

    # 3. Experiment A: Confidence-Based Filtering
    filt_dir = out / "filtered_experiment"
    if filt_dir.is_dir():
        cfg = _safe_json(filt_dir / "experiment_config.json")
        hist = _safe_json(filt_dir / "results" / "training_histories.json")
        metrics = _safe_json(filt_dir / "results" / "filtered_metrics.json")
        fsumm = _safe_json(filt_dir / "results" / "filtering_summary.json")
        models_dir = filt_dir / "models"
        models = [
            _model_entry(models_dir / fn, role, repo_root)
            for fn, role in [
                ("baseline_cnn.keras", "baseline_cnn"),
                ("filtered_augmented_cnn.keras", "filtered_augmented_cnn"),
                ("vae_encoder.keras", "vae_encoder_copy"),
                ("vae_decoder.keras", "vae_decoder_copy"),
            ]
            if (models_dir / fn).is_file()
        ]
        runs.append(
            {
                "run_id": "exp_a_filtered_seed42",
                "display_name": "Experiment A: Confidence-Filtered VAE (v3)",
                "source_dir": "outputs/filtered_experiment",
                "read_only": True,
                "integrity_badge": "CORRECTED_SINGLE_SEED",
                "integrity_note": (
                    "Proxy CNN filter (pred==assigned & conf>=0.80) retained 3,985/5,000 (79.7%) candidates. "
                    "Proxy filter introduces class imbalance (class 8: 67.4% vs class 0: 86.8%). Single seed (42)."
                ),
                "seed": cfg.get("random_seed", 42),
                "split": "54,000 train / 6,000 val / 10,000 test (stratified)",
                "models": models,
                "data_files": {
                    k: (filt_dir / "data" / fn).relative_to(repo_root).as_posix()
                    for k, fn in [
                        ("all_candidate_images", "all_candidate_images.npy"),
                        ("all_candidate_labels", "all_candidate_labels.npy"),
                        ("accepted_images", "accepted_synthetic_images.npy"),
                        ("accepted_labels", "accepted_synthetic_labels.npy"),
                        ("candidate_metadata", "candidate_metadata.csv"),
                        ("baseline_preds", "baseline_test_predictions.npy"),
                        ("filtered_preds", "filtered_augmented_test_predictions.npy"),
                        ("test_labels", "test_labels.npy"),
                    ]
                    if (filt_dir / "data" / fn).is_file()
                },
                "summary_rows": _safe_csv_rows(filt_dir / "final_results_summary.csv"),
                "histories": hist,
                "config": cfg,
                "filtering_summary": fsumm,
                "detailed_metrics": metrics,
            }
        )

    # 4. Experiment B: 5-Way Controlled Comparison
    expb_dir = out / "experiment_b"
    if expb_dir.is_dir():
        cfg = _safe_json(expb_dir / "experiment_config.json")
        hist = _safe_json(expb_dir / "results" / "training_histories.json")
        metrics = _safe_json(expb_dir / "results" / "detailed_metrics.json")
        models_dir = expb_dir / "models"
        models = [
            _model_entry(models_dir / fn, role, repo_root)
            for fn, role in [
                ("model_a_baseline.keras", "variant_a_baseline"),
                ("model_b_unfiltered_vae.keras", "variant_b_unfiltered_vae"),
                ("model_c_filtered_vae.keras", "variant_c_filtered_vae"),
                ("model_d_traditional_aug.keras", "variant_d_traditional_aug"),
                ("model_e_combined_aug.keras", "variant_e_combined_aug"),
            ]
            if (models_dir / fn).is_file()
        ]
        runs.append(
            {
                "run_id": "exp_b_5way_seed42",
                "display_name": "Experiment B: 5-Way Augmentation Comparison (v4)",
                "source_dir": "outputs/experiment_b",
                "read_only": True,
                "integrity_badge": "CORRECTED_SINGLE_SEED",
                "integrity_note": (
                    "Verified candidate provenance subset match. Exact McNemar + Holm-Bonferroni correction. "
                    "None of Variants B–E differ significantly from A after Holm adjustment. Single seed (42); "
                    "unequal gradient steps (422 vs 454 vs 461 steps/epoch)."
                ),
                "seed": cfg.get("random_seed", 42),
                "split": "54,000 train / 6,000 val / 10,000 test (stratified)",
                "models": models,
                "data_files": {
                    k: (expb_dir / "data" / fn).relative_to(repo_root).as_posix()
                    for k, fn in [
                        ("variant_a_preds", "variant_a_test_predictions.npy"),
                        ("variant_b_preds", "variant_b_test_predictions.npy"),
                        ("variant_c_preds", "variant_c_test_predictions.npy"),
                        ("variant_d_preds", "variant_d_test_predictions.npy"),
                        ("variant_e_preds", "variant_e_test_predictions.npy"),
                        ("test_labels", "test_labels.npy"),
                    ]
                    if (expb_dir / "data" / fn).is_file()
                },
                "summary_rows": _safe_csv_rows(expb_dir / "final_results_summary.csv"),
                "mcnemar_rows": _safe_csv_rows(expb_dir / "results" / "mcnemar_holm_comparison.csv"),
                "histories": hist,
                "config": cfg,
                "detailed_metrics": metrics,
            }
        )

    # 5. Also include any new runs registered under runs/*/manifest.json
    runs_root = repo_root / "runs"
    if runs_root.is_dir():
        for mf in sorted(runs_root.glob("*/manifest.json")):
            runs.append(_safe_json(mf))

    # 6. Orphaned quality audit summary (metadata-only link)
    qa_json = _safe_json(out / "quality_audit" / "synthetic_quality_audit_summary.json")

    return {
        "schema_version": "1.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "runs": runs,
        "quality_audit_summary": qa_json,
    }


def write_registry_index(
    repo_root: Path = REPO_ROOT,
    registry_path: Path | None = None,
) -> Path:
    dest = registry_path or (repo_root / "registry" / "index.json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    index = build_legacy_registry_index(repo_root=repo_root)
    with open(dest, "w", encoding="utf-8") as fh:
        json.dump(index, fh, indent=2)
    return dest


def load_registry_index(repo_root: Path = REPO_ROOT) -> Dict[str, Any]:
    path = repo_root / "registry" / "index.json"
    if path.is_file():
        return _safe_json(path)
    return build_legacy_registry_index(repo_root=repo_root)


def get_run_label(run: Dict[str, Any]) -> str:
    """Formats a clear UI label distinguishing archived historical runs from new runs."""
    badge = run.get("integrity_badge", "")
    if run.get("read_only", False):
        prefix = "[ARCHIVED · CONFOUNDED]" if badge == "LEGACY_CONFOUNDED" else "[ARCHIVED]"
    elif badge == "MULTI_SEED_VERIFIED":
        prefix = "[NEW · MULTI-SEED]"
    elif badge == "SMOKE_TEST":
        prefix = "[NEW · SMOKE]"
    else:
        prefix = "[NEW RUN]"
    return f"{prefix} {run['display_name']} [{run['run_id']}]"


def find_run_vae_paths(run: Dict[str, Any], repo_root: Path = REPO_ROOT) -> tuple[Path, Path] | None:
    """Returns (encoder_path, decoder_path) if a run contains both VAE models."""
    enc_p: Path | None = None
    dec_p: Path | None = None
    for m in run.get("models", []):
        role = m.get("role", "")
        rel = m.get("path", "")
        if not rel:
            continue
        fp = Path(rel) if Path(rel).is_absolute() else (repo_root / rel)
        if role in ("vae_encoder", "vae_encoder_copy") and fp.is_file() and enc_p is None:
            enc_p = fp
        elif role in ("vae_decoder", "vae_decoder_copy") and fp.is_file() and dec_p is None:
            dec_p = fp
    if enc_p is not None and dec_p is not None:
        return enc_p, dec_p
    return None


def find_run_candidate_paths(run: Dict[str, Any], repo_root: Path = REPO_ROOT) -> tuple[Path, Path, Path] | None:
    """Returns (images_npy, labels_npy, metadata_csv) if a run contains scored candidate metadata."""
    df_map = run.get("data_files", {})
    req = ("all_candidate_images", "all_candidate_labels", "candidate_metadata")
    if not all(k in df_map for k in req):
        return None
    paths = [
        Path(df_map[k]) if Path(df_map[k]).is_absolute() else (repo_root / df_map[k])
        for k in req
    ]
    if all(p.is_file() for p in paths):
        return paths[0], paths[1], paths[2]
    return None


def create_new_run_dir(runs_dir: Path, prefix: str = "run") -> Path:
    """Allocates an isolated directory strictly beneath runs/ (never touches outputs/)."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"{prefix}_{stamp}"
    target = runs_dir / run_id
    counter = 1
    while target.exists():
        target = runs_dir / f"{run_id}_{counter}"
        counter += 1
    for sub in ["models", "data", "plots", "results"]:
        (target / sub).mkdir(parents=True, exist_ok=True)
    return target
