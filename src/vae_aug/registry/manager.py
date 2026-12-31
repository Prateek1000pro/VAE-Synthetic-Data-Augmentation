"""Read-only historical artifact indexing and versioned model/run registry manager."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple
import pandas as pd

from vae_aug.config import REPO_ROOT
from vae_aug.logging_utils import get_logger

_LOGGER = get_logger("registry.manager")

# Explicitly approved modifications relative to the immutable Phase 0 baseline manifest.
# These files are STILL hashed and verified (missing files or other changes still fail).
APPROVED_BASELINE_MODIFICATIONS: Dict[str, str] = {
    ".gitignore": "Phase 0 approved exclusion rules update for virtual environments, caches, and large artifacts.",
    "README.md": "Phase 2.7 approved addition of the Author attribution section.",
}

_DISALLOWED_RUN_STATUSES = {"FAILED", "INTERRUPTED", "RUNNING", "PENDING", "INCOMPLETE"}
_DISALLOWED_RUN_BADGES = {"FAILED_RUN", "INTERRUPTED_RUN"}
_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:[\\/]")
_RUN_PREFIX_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,47}$")


class LockAcquisitionError(TimeoutError):
    """Raised when a cross-process lock cannot be acquired within the requested timeout."""


class CrossProcessLock:
    """OS-backed advisory file lock (``msvcrt.locking`` on Windows, ``fcntl.flock`` on POSIX).

    Lock files are intentionally NEVER unlinked on release so two processes can never race
    on deleting/recreating an active lock inode. The OS kernel automatically releases the
    lock if the holding process terminates or crashes, providing safe stale-lock recovery.

    Strict lock ordering across the platform (deadlock prevention):
        1. ``runs/.training.lock`` (outer)
        2. ``registry/.index.lock`` (inner)
    """

    def __init__(self, lock_path: Path, timeout_seconds: float = 10.0, poll_interval: float = 0.05):
        if timeout_seconds < 0.0:
            raise ValueError(f"timeout_seconds must be >= 0, got {timeout_seconds}.")
        if poll_interval <= 0.0:
            raise ValueError(f"poll_interval must be > 0, got {poll_interval}.")
        self.lock_path = Path(lock_path)
        self.timeout_seconds = float(timeout_seconds)
        self.poll_interval = float(poll_interval)
        self._fh: Any = None

    def acquire(self) -> None:
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        fh = open(self.lock_path, "a+b")
        try:
            if os.name == "nt":
                fh.seek(0, os.SEEK_END)
                if fh.tell() == 0:
                    fh.write(b"\x00")
                    fh.flush()
            deadline = time.monotonic() + self.timeout_seconds
            while True:
                try:
                    self._try_lock_handle(fh)
                    self._fh = fh
                    _LOGGER.debug("Acquired cross-process lock: %s (pid=%s)", self.lock_path, os.getpid())
                    return
                except OSError:
                    if time.monotonic() >= deadline:
                        raise LockAcquisitionError(
                            f"Could not acquire lock '{self.lock_path.name}' within "
                            f"{self.timeout_seconds:.1f}s (another process is currently active)."
                        )
                    time.sleep(self.poll_interval)
        except Exception:
            try:
                fh.close()
            except OSError:
                pass
            raise

    @staticmethod
    def _try_lock_handle(fh: Any) -> None:
        if os.name == "nt":
            import msvcrt

            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

    @staticmethod
    def _unlock_handle(fh: Any) -> None:
        if os.name == "nt":
            import msvcrt

            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)

    def release(self) -> None:
        fh = self._fh
        self._fh = None
        if fh is None:
            return
        try:
            self._unlock_handle(fh)
            _LOGGER.debug("Released cross-process lock: %s (pid=%s)", self.lock_path, os.getpid())
        except OSError as exc:
            _LOGGER.warning("Error releasing cross-process lock %s: %s", self.lock_path, exc)
        finally:
            try:
                fh.close()
            except OSError:
                pass

    def __enter__(self) -> "CrossProcessLock":
        self.acquire()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.release()


def validate_run_prefix(prefix: Any) -> str:
    """Validates a user-supplied run directory prefix against a strict safe allowlist."""
    if not isinstance(prefix, str):
        raise ValueError(f"Run prefix must be a string, got {type(prefix).__name__}.")
    if "\x00" in prefix:
        raise ValueError("Run prefix must not contain NUL bytes.")
    if not prefix or not _RUN_PREFIX_RE.fullmatch(prefix):
        raise ValueError(
            f"Invalid run prefix {prefix!r}. Use 1–48 characters starting with a letter or digit, "
            "containing only letters, digits, underscores (_), or hyphens (-)."
        )
    return prefix


def write_json_atomic(
    path: Path,
    payload: Dict[str, Any],
    *,
    replace_fn: Callable[[Path, Path], Any] | None = None,
) -> None:
    """Atomically writes JSON using a same-directory temp file, fsync, and replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.stem}_",
            suffix=".tmp",
            delete=False,
        ) as tmp_fh:
            tmp_path = Path(tmp_fh.name)
            json.dump(payload, tmp_fh, indent=2)
            tmp_fh.flush()
            os.fsync(tmp_fh.fileno())
        (os.replace if replace_fn is None else replace_fn)(tmp_path, path)
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def resolve_safe_repo_path(raw_path: Any, repo_root: Path = REPO_ROOT) -> Path:
    """Validates and resolves a manifest path strictly inside ``repo_root``.

    Rejects empty/non-string paths, NUL bytes, ``..`` traversal segments, Windows
    drive-letter or absolute paths outside ``repo_root``, and symlink escapes.
    """
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise ValueError(f"Path must be a non-empty string, got {raw_path!r}.")
    if "\x00" in raw_path:
        raise ValueError(f"Path contains illegal NUL byte: {raw_path!r}.")

    normalized = raw_path.strip().replace("\\", "/")
    root_resolved = repo_root.resolve()

    # Check raw segments for explicit parent-directory traversal
    raw_parts = [p for p in normalized.split("/") if p]
    if ".." in raw_parts:
        raise ValueError(f"Parent-directory traversal ('..') is not allowed: {raw_path!r}.")

    is_win_abs = bool(_WINDOWS_DRIVE_RE.match(raw_path.strip()))
    candidate_raw = Path(normalized)
    if is_win_abs or candidate_raw.is_absolute():
        # Convert Windows drive paths reliably when checked on Windows
        candidate = Path(raw_path.strip()).resolve()
    else:
        candidate = (root_resolved / normalized).resolve()

    try:
        candidate.relative_to(root_resolved)
    except ValueError as exc:
        raise ValueError(
            f"Path escapes repository root ({root_resolved}): {raw_path!r} -> {candidate}"
        ) from exc

    return candidate


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_baseline_manifest(
    repo_root: Path = REPO_ROOT,
    manifest_path: Path | None = None,
    approved_modifications: Dict[str, str] | None = None,
) -> Dict[str, Any]:
    """Verifies every file in ``baseline_manifest.json`` against its Phase 0 SHA-256 hash.

    Files listed in ``approved_modifications`` are still hashed and verified to exist;
    if missing they fail verification, and if modified they are reported separately under
    ``approved_modified`` with their documented rationale rather than silently ignored.
    """
    mf_path = manifest_path or (repo_root / "registry" / "baseline_manifest.json")
    if not mf_path.is_file():
        raise FileNotFoundError(f"Baseline manifest not found: {mf_path}")

    allowlist = APPROVED_BASELINE_MODIFICATIONS if approved_modifications is None else approved_modifications
    with open(mf_path, "r", encoding="utf-8") as fh:
        manifest = json.load(fh)

    files_map = manifest.get("files")
    if not isinstance(files_map, dict):
        raise ValueError(f"Baseline manifest 'files' entry must be a dict: {mf_path}")

    unchanged: List[str] = []
    approved_modified: List[str] = []
    unexpected_modified: List[str] = []
    missing: List[str] = []
    hash_errors: List[Dict[str, str]] = []

    for rel, meta in sorted(files_map.items()):
        expected_hash = meta.get("sha256") if isinstance(meta, dict) else meta
        if not isinstance(expected_hash, str) or not expected_hash:
            hash_errors.append({"path": rel, "error": "Missing or invalid expected SHA-256 in manifest."})
            continue
        fp = repo_root / rel
        if not fp.is_file():
            missing.append(rel)
            continue
        try:
            actual_hash = sha256_file(fp)
        except OSError as exc:
            hash_errors.append({"path": rel, "error": f"{type(exc).__name__}: {exc}"})
            continue
        if actual_hash == expected_hash:
            unchanged.append(rel)
        elif rel in allowlist:
            approved_modified.append(rel)
        else:
            unexpected_modified.append(rel)

    return {
        "ok": not missing and not unexpected_modified and not hash_errors,
        "manifest_path": str(mf_path),
        "total_files": len(files_map),
        "unchanged_count": len(unchanged),
        "unchanged": unchanged,
        "approved_modified": approved_modified,
        "approved_reasons": {p: allowlist[p] for p in approved_modified},
        "unexpected_modified": unexpected_modified,
        "missing": missing,
        "hash_errors": hash_errors,
    }


def validate_run_manifest(manifest: Any, repo_root: Path | None = None) -> Tuple[bool, str | None]:
    """Validates a discovered run manifest before registering it as a completed run."""
    if not isinstance(manifest, dict):
        return False, "Manifest JSON root must be an object."
    run_id = manifest.get("run_id")
    if not isinstance(run_id, str) or not run_id.strip():
        return False, "Manifest missing non-empty string 'run_id'."
    display_name = manifest.get("display_name")
    if not isinstance(display_name, str) or not display_name.strip():
        return False, "Manifest missing non-empty string 'display_name'."

    status = manifest.get("status")
    if status is not None:
        if not isinstance(status, str):
            return False, f"Manifest 'status' must be a string, got {type(status).__name__}."
        status_norm = status.upper()
        if status_norm in _DISALLOWED_RUN_STATUSES or status_norm != "COMPLETED":
            return False, f"Run status is not COMPLETED ({status!r})."

    badge = manifest.get("integrity_badge")
    if badge in _DISALLOWED_RUN_BADGES:
        return False, f"Run integrity_badge indicates non-completed run ({badge!r})."

    models = manifest.get("models")
    if models is not None:
        if not isinstance(models, list):
            return False, "Manifest 'models' must be a list of objects."
        for idx, m in enumerate(models):
            if not isinstance(m, dict) or not isinstance(m.get("path"), str) or not m.get("path").strip():
                return False, f"Manifest 'models[{idx}].path' must be a non-empty string."
            if repo_root is not None:
                try:
                    resolve_safe_repo_path(m["path"], repo_root=repo_root)
                except ValueError as exc:
                    return False, f"Invalid path in models[{idx}].path: {exc}"

    data_files = manifest.get("data_files")
    if data_files is not None:
        if not isinstance(data_files, dict):
            return False, "Manifest 'data_files' must be an object."
        for k, rel in data_files.items():
            if not isinstance(rel, str) or not rel.strip():
                return False, f"Manifest 'data_files[{k!r}]' must be a non-empty string."
            if repo_root is not None:
                try:
                    resolve_safe_repo_path(rel, repo_root=repo_root)
                except ValueError as exc:
                    return False, f"Invalid path in data_files[{k!r}]: {exc}"

    per_seed = manifest.get("per_seed_results")
    if per_seed is not None and isinstance(per_seed, dict) and repo_root is not None:
        for seed_key, seed_entry in per_seed.items():
            if not isinstance(seed_entry, dict):
                continue
            art_paths = seed_entry.get("artifact_paths")
            if isinstance(art_paths, dict):
                for section in ("models", "data"):
                    sec_map = art_paths.get(section)
                    if isinstance(sec_map, dict):
                        for k, rel in sec_map.items():
                            try:
                                resolve_safe_repo_path(rel, repo_root=repo_root)
                            except ValueError as exc:
                                return False, f"Invalid path in per_seed_results[{seed_key!r}].artifact_paths.{section}[{k!r}]: {exc}"

    seeds = manifest.get("seeds")
    if seeds is not None:
        if not isinstance(seeds, list) or not seeds or any(isinstance(s, bool) or not isinstance(s, int) for s in seeds):
            return False, "Manifest 'seeds' must be a non-empty list of integers."

    return True, None


def discover_run_manifests(
    repo_root: Path = REPO_ROOT,
    runs_dir: Path | None = None,
    existing_run_ids: set[str] | None = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, str]]]:
    """Deterministically discovers valid completed runs under ``runs/*/manifest.json``."""
    runs_root = runs_dir or (repo_root / "runs")
    discovered: List[Dict[str, Any]] = []
    diagnostics: List[Dict[str, str]] = []
    seen_ids = set(existing_run_ids or set())

    if not runs_root.is_dir():
        return discovered, diagnostics

    for mf in sorted(runs_root.glob("*/manifest.json"), key=lambda p: p.as_posix()):
        rel_path = mf.relative_to(repo_root).as_posix() if repo_root in mf.parents else str(mf)
        try:
            with open(mf, "r", encoding="utf-8") as fh:
                payload = json.load(fh)
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            diagnostics.append({"path": rel_path, "reason": f"Malformed or unreadable manifest: {type(exc).__name__}: {exc}"})
            continue

        is_valid, reason = validate_run_manifest(payload, repo_root=repo_root)
        if not is_valid:
            diagnostics.append({"path": rel_path, "reason": reason or "Invalid manifest."})
            continue

        run_id = payload["run_id"]
        if run_id in seen_ids:
            diagnostics.append({"path": rel_path, "reason": f"Duplicate run_id {run_id!r} skipped."})
            continue

        seen_ids.add(run_id)
        discovered.append(payload)

    discovered.sort(key=lambda r: r["run_id"])
    return discovered, diagnostics


def resolve_run_split_config(run: Dict[str, Any]) -> Dict[str, Any]:
    """Resolves seed, val_size, and stratification settings from a registered run.

    Never silently substitutes default seed=42 or val_size=6000 when a non-legacy run
    specifies different values or omits required split metadata.
    """
    if not isinstance(run, dict):
        raise ValueError(f"Expected run metadata dict, got {type(run).__name__}.")

    run_id = str(run.get("run_id", "<unknown>"))
    is_legacy = run_id == "legacy_v1_archived" or run.get("integrity_badge") == "LEGACY_CONFOUNDED"
    split_meta = run.get("split_metadata") if isinstance(run.get("split_metadata"), dict) else {}
    cfg = run.get("config") if isinstance(run.get("config"), dict) else {}
    split_cfg = cfg.get("split_configuration") if isinstance(cfg.get("split_configuration"), dict) else {}
    dataset_split = cfg.get("dataset_split") if isinstance(cfg.get("dataset_split"), dict) else {}
    cfg_dataset = cfg.get("dataset") if isinstance(cfg.get("dataset"), dict) else {}

    def _as_int(name: str, raw: Any) -> int:
        if isinstance(raw, bool) or not isinstance(raw, int):
            raise ValueError(f"Run {run_id!r} has invalid non-integer {name}={raw!r}.")
        return int(raw)

    # Resolve seed
    seed: int | None = None
    seed_source = "none"
    raw_meta_seed = split_meta.get("random_seed")
    raw_run_seed = run.get("seed")
    raw_cfg_seed = cfg.get("random_seed")
    raw_seeds_list = run.get("seeds")

    if raw_meta_seed is not None:
        seed = _as_int("split_metadata.random_seed", raw_meta_seed)
        seed_source = "split_metadata.random_seed"
    elif isinstance(raw_run_seed, int) and not isinstance(raw_run_seed, bool):
        seed = int(raw_run_seed)
        seed_source = "seed"
    elif isinstance(raw_run_seed, list) and raw_run_seed:
        seed = _as_int("seed[-1]", raw_run_seed[-1])
        seed_source = "seed[-1]"
    elif raw_cfg_seed is not None:
        seed = _as_int("config.random_seed", raw_cfg_seed)
        seed_source = "config.random_seed"
    elif isinstance(raw_seeds_list, list) and raw_seeds_list:
        seed = _as_int("seeds[-1]", raw_seeds_list[-1])
        seed_source = "seeds[-1]"

    # Cross-check conflicting seed declarations when both exist
    if (
        raw_meta_seed is not None
        and isinstance(raw_run_seed, int)
        and not isinstance(raw_run_seed, bool)
        and int(raw_meta_seed) != int(raw_run_seed)
    ):
        raise ValueError(
            f"Run {run_id!r} has conflicting seed metadata: "
            f"split_metadata.random_seed={raw_meta_seed} vs seed={raw_run_seed}."
        )

    # Resolve val_size
    val_candidates: List[Tuple[str, int]] = []
    for src_name, raw_val in [
        ("split_metadata.val_count", split_meta.get("val_count")),
        ("config.split_configuration.real_val_samples", split_cfg.get("real_val_samples")),
        ("config.dataset_split.real_val_samples", dataset_split.get("real_val_samples")),
        ("config.dataset.val_size", cfg_dataset.get("val_size")),
    ]:
        if raw_val is not None:
            parsed = _as_int(src_name, raw_val)
            if parsed <= 0:
                raise ValueError(f"Run {run_id!r} has non-positive {src_name}={parsed}.")
            val_candidates.append((src_name, parsed))

    unique_vals = {v for _src, v in val_candidates}
    if len(unique_vals) > 1:
        details = ", ".join(f"{s}={v}" for s, v in val_candidates)
        raise ValueError(f"Run {run_id!r} has conflicting validation size metadata: {details}.")

    val_size = val_candidates[0][1] if val_candidates else None
    val_source = val_candidates[0][0] if val_candidates else "none"

    # Resolve stratified flag
    stratified: bool
    if "stratified" in split_meta:
        stratified = bool(split_meta["stratified"])
    elif "stratified" in split_cfg:
        stratified = bool(split_cfg["stratified"])
    elif "stratified" in dataset_split:
        stratified = bool(dataset_split["stratified"])
    elif "stratified" in cfg_dataset:
        stratified = bool(cfg_dataset["stratified"])
    else:
        stratified = not is_legacy

    if not is_legacy:
        missing_fields = []
        if seed is None:
            missing_fields.append("seed")
        if val_size is None:
            missing_fields.append("val_size")
        if missing_fields:
            raise ValueError(
                f"Run {run_id!r} is missing required split metadata: {missing_fields}. "
                "Refusing to silently default to seed=42 / val_size=6000."
            )

    train_count = (
        split_meta.get("train_count")
        or split_cfg.get("real_train_samples")
        or dataset_split.get("real_train_samples")
    )
    test_count = (
        split_meta.get("test_count")
        or split_cfg.get("untouched_test_samples")
        or dataset_split.get("untouched_test_samples")
    )

    return {
        "run_id": run_id,
        "seed": seed,
        "val_size": val_size,
        "stratified": stratified,
        "train_count": int(train_count) if isinstance(train_count, int) and not isinstance(train_count, bool) else None,
        "test_count": int(test_count) if isinstance(test_count, int) and not isinstance(test_count, bool) else None,
        "seed_source": seed_source,
        "val_size_source": val_source,
        "is_legacy_confounded": is_legacy,
    }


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

    # 5. Also include any valid completed new runs registered under runs/*/manifest.json
    existing_ids = {r["run_id"] for r in runs if isinstance(r, dict) and r.get("run_id")}
    discovered_runs, discovery_diagnostics = discover_run_manifests(
        repo_root=repo_root,
        existing_run_ids=existing_ids,
    )
    runs.extend(discovered_runs)

    # 6. Orphaned quality audit summary (metadata-only link)
    qa_json = _safe_json(out / "quality_audit" / "synthetic_quality_audit_summary.json")

    return {
        "schema_version": "1.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "runs": runs,
        "quality_audit_summary": qa_json,
        "discovery_diagnostics": discovery_diagnostics,
    }


def write_registry_index(
    repo_root: Path = REPO_ROOT,
    registry_path: Path | None = None,
    lock_timeout_seconds: float = 10.0,
) -> Path:
    dest = registry_path or (repo_root / "registry" / "index.json")
    lock_path = dest.parent / f".{dest.stem}.lock"
    with CrossProcessLock(lock_path, timeout_seconds=lock_timeout_seconds):
        index = build_legacy_registry_index(repo_root=repo_root)
        write_json_atomic(dest, index)
        _LOGGER.info("Registry index updated: %s (%d runs)", dest.name, len(index.get("runs", [])))
    return dest


def load_registry_index(
    repo_root: Path = REPO_ROOT,
    discover_runs: bool = True,
    runs_dir: Path | None = None,
) -> Dict[str, Any]:
    """Loads registry/index.json and dynamically discovers valid completed runs.

    Preserves archived entries unchanged, avoids duplicate run IDs, excludes failed
    or incomplete runs, and records diagnostics for malformed/skipped manifests.
    """
    path = repo_root / "registry" / "index.json"
    if not path.is_file():
        return build_legacy_registry_index(repo_root=repo_root)

    index = _safe_json(path)
    base_runs = index.get("runs")
    if not isinstance(base_runs, list):
        raise ValueError(f"Registry index 'runs' must be a list: {path}")

    deduped_runs: List[Dict[str, Any]] = []
    seen_ids: set[str] = set()
    diagnostics: List[Dict[str, str]] = list(index.get("discovery_diagnostics", []))

    for entry in base_runs:
        if not isinstance(entry, dict) or not entry.get("run_id"):
            diagnostics.append({"path": str(path), "reason": "Skipped registry entry missing 'run_id'."})
            continue
        rid = str(entry["run_id"])
        if rid in seen_ids:
            diagnostics.append({"path": str(path), "reason": f"Duplicate run_id {rid!r} in registry index skipped."})
            continue
        seen_ids.add(rid)
        deduped_runs.append(entry)

    if discover_runs:
        discovered, disc_diag = discover_run_manifests(
            repo_root=repo_root,
            runs_dir=runs_dir,
            existing_run_ids=seen_ids,
        )
        deduped_runs.extend(discovered)
        diagnostics.extend(disc_diag)

    result = dict(index)
    result["runs"] = deduped_runs
    result["discovery_diagnostics"] = diagnostics
    return result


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
    """Returns (encoder_path, decoder_path) if a run contains valid, contained VAE models."""
    enc_p: Path | None = None
    dec_p: Path | None = None
    for m in run.get("models", []):
        role = m.get("role", "")
        rel = m.get("path", "")
        if not rel:
            continue
        try:
            fp = resolve_safe_repo_path(rel, repo_root=repo_root)
        except ValueError:
            continue
        if role in ("vae_encoder", "vae_encoder_copy") and fp.is_file() and enc_p is None:
            enc_p = fp
        elif role in ("vae_decoder", "vae_decoder_copy") and fp.is_file() and dec_p is None:
            dec_p = fp
    if enc_p is not None and dec_p is not None:
        return enc_p, dec_p
    return None


def find_run_candidate_paths(run: Dict[str, Any], repo_root: Path = REPO_ROOT) -> tuple[Path, Path, Path] | None:
    """Returns (images_npy, labels_npy, metadata_csv) if a run contains valid, contained candidate metadata."""
    df_map = run.get("data_files", {})
    req = ("all_candidate_images", "all_candidate_labels", "candidate_metadata")
    if not all(k in df_map for k in req):
        return None
    paths: List[Path] = []
    for k in req:
        try:
            paths.append(resolve_safe_repo_path(df_map[k], repo_root=repo_root))
        except ValueError:
            return None
    if all(p.is_file() for p in paths):
        return paths[0], paths[1], paths[2]
    return None


def create_new_run_dir(runs_dir: Path, prefix: str = "run", *, is_smoke: bool = False) -> Path:
    """Allocates an isolated directory strictly beneath ``runs_dir`` (never touches ``outputs/``)."""
    safe_prefix = validate_run_prefix(prefix)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    smoke_tag = "_smoke" if is_smoke else ""
    runs_root = runs_dir.resolve()
    run_id = f"{safe_prefix}{smoke_tag}_{stamp}"
    target = (runs_root / run_id).resolve()

    def _assert_contained(candidate: Path) -> None:
        try:
            candidate.relative_to(runs_root)
        except ValueError as exc:
            raise ValueError(
                f"Run directory escapes runs root ({runs_root}): {candidate}"
            ) from exc

    _assert_contained(target)
    counter = 1
    while target.exists():
        target = (runs_root / f"{run_id}_{counter}").resolve()
        _assert_contained(target)
        counter += 1
    for sub in ["models", "data", "plots", "results"]:
        (target / sub).mkdir(parents=True, exist_ok=True)
    _LOGGER.info("Created isolated run directory: %s", target.name)
    return target
