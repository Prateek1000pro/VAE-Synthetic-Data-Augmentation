"""Checksum-verified local research artifact hydration (no arbitrary URLs, no overwrites)."""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any, Dict, List

from vae_aug.config import REPO_ROOT
from vae_aug.logging_utils import get_logger
from vae_aug.registry.manager import resolve_safe_repo_path, sha256_file

_LOGGER = get_logger("registry.hydration")
_URL_SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*://")


def _validate_local_source_dir(source_dir: str | Path) -> Path:
    raw = str(source_dir).strip()
    if not raw or "\x00" in raw:
        raise ValueError(f"Invalid artifact source directory: {source_dir!r}.")
    if _URL_SCHEME_RE.match(raw):
        raise ValueError(
            f"Remote URL sources are not allowed for artifact hydration: {raw!r}. "
            "Mount or copy artifacts to a local directory first."
        )
    src_path = Path(raw).expanduser().resolve()
    if not src_path.is_dir():
        raise FileNotFoundError(f"Artifact source directory does not exist: {src_path}")
    return src_path


def _copy_file_atomic(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=dst.parent,
            prefix=f".{dst.stem}_",
            suffix=".tmp",
            delete=False,
        ) as tmp_fh:
            tmp_path = Path(tmp_fh.name)
            with open(src, "rb") as src_fh:
                shutil.copyfileobj(src_fh, tmp_fh, length=1024 * 1024)
            tmp_fh.flush()
            os.fsync(tmp_fh.fileno())
        os.replace(tmp_path, dst)
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def hydrate_artifacts_from_local(
    source_dir: str | Path,
    repo_root: Path = REPO_ROOT,
    *,
    manifest_path: Path | None = None,
    prefixes: tuple[str, ...] = ("outputs/", "registry/analyses/"),
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Hydrates missing research artifacts from a local mounted directory with SHA-256 verification.

    Safety guarantees:
    - Accepts local directories only (rejects URL schemes).
    - Validates every relative path strictly inside both ``source_dir`` and ``repo_root``.
    - Never overwrites any existing destination file (existing files are verified and skipped).
    - Verifies SHA-256 digest of every source file *before* copying atomically.
    - Never fabricates missing artifacts or dummy placeholders.
    """
    src_root = _validate_local_source_dir(source_dir)
    dest_root = repo_root.resolve()
    mf_path = manifest_path or (dest_root / "registry" / "baseline_manifest.json")
    if not mf_path.is_file():
        raise FileNotFoundError(f"Baseline manifest not found: {mf_path}")

    with open(mf_path, "r", encoding="utf-8") as fh:
        manifest = json.load(fh)
    files_map = manifest.get("files")
    if not isinstance(files_map, dict):
        raise ValueError(f"Invalid manifest 'files' mapping in {mf_path}")

    hydrated: List[str] = []
    would_hydrate: List[str] = []
    skipped_existing_verified: List[str] = []
    existing_hash_mismatches: List[Dict[str, str]] = []
    source_hash_mismatches: List[Dict[str, str]] = []
    missing_in_source: List[str] = []
    invalid_paths: List[Dict[str, str]] = []

    for rel, meta in sorted(files_map.items()):
        if prefixes and not any(rel.startswith(pfx) for pfx in prefixes):
            continue
        expected_hash = meta.get("sha256") if isinstance(meta, dict) else meta
        if not isinstance(expected_hash, str) or not expected_hash.strip():
            invalid_paths.append({"path": rel, "error": "Missing expected SHA-256 in manifest."})
            continue
        expected_hash = expected_hash.strip().lower()

        try:
            dst_file = resolve_safe_repo_path(rel, repo_root=dest_root)
            src_file = resolve_safe_repo_path(rel, repo_root=src_root)
        except ValueError as exc:
            invalid_paths.append({"path": rel, "error": str(exc)})
            continue

        # Never overwrite an existing artifact
        if dst_file.exists():
            if not dst_file.is_file():
                invalid_paths.append({"path": rel, "error": "Destination exists but is not a regular file."})
                continue
            actual = sha256_file(dst_file)
            if actual == expected_hash:
                skipped_existing_verified.append(rel)
            else:
                existing_hash_mismatches.append({"path": rel, "expected": expected_hash[:12], "actual": actual[:12]})
            continue

        if not src_file.is_file():
            missing_in_source.append(rel)
            continue

        src_actual = sha256_file(src_file)
        if src_actual != expected_hash:
            source_hash_mismatches.append({"path": rel, "expected": expected_hash[:12], "actual": src_actual[:12]})
            _LOGGER.warning("Rejected artifact hydration due to SHA-256 mismatch: %s", rel)
            continue

        if dry_run:
            would_hydrate.append(rel)
        else:
            _copy_file_atomic(src_file, dst_file)
            hydrated.append(rel)

    ok = not existing_hash_mismatches and not source_hash_mismatches and not missing_in_source and not invalid_paths
    status = "ok" if ok else ("partial" if (hydrated or skipped_existing_verified or would_hydrate) else "failed")
    _LOGGER.info(
        "Artifact hydration finished (status=%s, dry_run=%s, hydrated=%d, skipped=%d, missing=%d, mismatches=%d)",
        status,
        dry_run,
        len(hydrated),
        len(skipped_existing_verified),
        len(missing_in_source),
        len(source_hash_mismatches) + len(existing_hash_mismatches),
    )
    return {
        "ok": ok,
        "status": status,
        "dry_run": bool(dry_run),
        "source_dir": str(src_root),
        "manifest_path": str(mf_path),
        "hydrated_count": len(hydrated),
        "hydrated": hydrated,
        "would_hydrate_count": len(would_hydrate),
        "would_hydrate": would_hydrate,
        "skipped_existing_verified_count": len(skipped_existing_verified),
        "skipped_existing_verified": skipped_existing_verified,
        "existing_hash_mismatches": existing_hash_mismatches,
        "source_hash_mismatches": source_hash_mismatches,
        "missing_in_source": missing_in_source,
        "invalid_paths": invalid_paths,
    }
