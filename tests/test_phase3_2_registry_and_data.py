"""Phase 3.2 tests: baseline verification allowlist, dynamic registry discovery, run-aware data loading."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pytest

from artifact_utils import format_missing_reason, missing_baseline_manifest_files
from vae_aug.data.dataset import load_run_mnist_splits
from vae_aug.registry.manager import (
    APPROVED_BASELINE_MODIFICATIONS,
    discover_run_manifests,
    load_registry_index,
    resolve_run_split_config,
    sha256_file,
    verify_baseline_manifest,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _write_manifest(run_dir: Path, payload: object) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    mf = run_dir / "manifest.json"
    if isinstance(payload, str):
        mf.write_text(payload, encoding="utf-8")
    else:
        mf.write_text(json.dumps(payload), encoding="utf-8")
    return mf


def _make_baseline_fixture(tmp_path: Path):
    """Creates a minimal fake repo with baseline_manifest.json."""
    (tmp_path / "registry").mkdir(parents=True, exist_ok=True)
    files = {
        ".gitignore": b"*.pyc\n",
        "README.md": b"# Project\n",
        "outputs/model_metric.json": b'{"acc": 0.99}\n',
        "outputs/data.txt": b"original-data\n",
    }
    manifest_files = {}
    for rel, content in files.items():
        fp = tmp_path / rel
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_bytes(content)
        manifest_files[rel] = {"sha256": sha256_file(fp), "size_bytes": len(content)}
    mf_path = tmp_path / "registry" / "baseline_manifest.json"
    mf_path.write_text(json.dumps({"files": manifest_files}), encoding="utf-8")
    return mf_path


# ==============================================================================
# STAGE 3.2.1 — HISTORICAL BASELINE VERIFICATION
# ==============================================================================
def test_baseline_verification_approved_modifications_pass(tmp_path: Path):
    mf_path = _make_baseline_fixture(tmp_path)
    (tmp_path / ".gitignore").write_bytes(b"*.pyc\n.venv/\n")
    (tmp_path / "README.md").write_bytes(b"# Project\n## Author\n")

    report = verify_baseline_manifest(repo_root=tmp_path, manifest_path=mf_path)
    assert report["ok"] is True
    assert report["total_files"] == 4
    assert report["unchanged_count"] == 2
    assert report["approved_modified"] == [".gitignore", "README.md"]
    assert set(report["approved_reasons"].keys()) == {".gitignore", "README.md"}
    assert report["unexpected_modified"] == []
    assert report["missing"] == []
    assert report["hash_errors"] == []


def test_baseline_verification_unexpected_modification_and_mismatch_fail(tmp_path: Path):
    mf_path = _make_baseline_fixture(tmp_path)
    (tmp_path / "outputs/data.txt").write_bytes(b"tampered-data\n")

    report = verify_baseline_manifest(repo_root=tmp_path, manifest_path=mf_path)
    assert report["ok"] is False
    assert report["unexpected_modified"] == ["outputs/data.txt"]
    assert report["approved_modified"] == []
    assert report["missing"] == []


def test_baseline_verification_missing_files_always_fail_even_allowlisted(tmp_path: Path):
    mf_path = _make_baseline_fixture(tmp_path)
    (tmp_path / ".gitignore").unlink()
    (tmp_path / "outputs/model_metric.json").unlink()

    report = verify_baseline_manifest(repo_root=tmp_path, manifest_path=mf_path)
    assert report["ok"] is False
    assert report["missing"] == [".gitignore", "outputs/model_metric.json"]
    assert report["approved_modified"] == []


def test_baseline_verification_invalid_expected_hash_reported(tmp_path: Path):
    mf_path = _make_baseline_fixture(tmp_path)
    mf = json.loads(mf_path.read_text(encoding="utf-8"))
    mf["files"]["outputs/data.txt"]["sha256"] = ""
    mf_path.write_text(json.dumps(mf), encoding="utf-8")

    report = verify_baseline_manifest(repo_root=tmp_path, manifest_path=mf_path)
    assert report["ok"] is False
    assert len(report["hash_errors"]) == 1
    assert report["hash_errors"][0]["path"] == "outputs/data.txt"


_MISSING_BASELINE = missing_baseline_manifest_files(REPO_ROOT)


def test_approved_baseline_modifications_allowlist():
    assert set(APPROVED_BASELINE_MODIFICATIONS.keys()) == {".gitignore", "README.md"}


@pytest.mark.skipif(
    bool(_MISSING_BASELINE),
    reason=format_missing_reason(_MISSING_BASELINE, label="baseline manifest artifact(s)"),
)
def test_real_repo_baseline_manifest_matches_allowlist():
    assert set(APPROVED_BASELINE_MODIFICATIONS.keys()) == {".gitignore", "README.md"}
    report = verify_baseline_manifest(repo_root=REPO_ROOT)
    assert report["ok"] is True
    assert report["total_files"] == 189
    assert report["unchanged_count"] == 187
    assert report["approved_modified"] == [".gitignore", "README.md"]
    assert report["unexpected_modified"] == []
    assert report["missing"] == []
    assert report["hash_errors"] == []


# ==============================================================================
# STAGE 3.2.2 — DYNAMIC REGISTRY DISCOVERY
# ==============================================================================
def _make_fake_registry_repo(tmp_path: Path):
    reg_dir = tmp_path / "registry"
    reg_dir.mkdir(parents=True, exist_ok=True)
    archived = {
        "schema_version": "1.0",
        "generated_at_utc": "2026-01-01T00:00:00+00:00",
        "runs": [
            {
                "run_id": "archived_v1",
                "display_name": "Archived Run v1",
                "source_dir": "outputs/results",
                "read_only": True,
                "integrity_badge": "CORRECTED_SINGLE_SEED",
                "seed": 42,
                "config": {"split_configuration": {"real_val_samples": 6000, "stratified": True}},
            }
        ],
    }
    (reg_dir / "index.json").write_text(json.dumps(archived), encoding="utf-8")
    return tmp_path / "runs"


def test_registry_discovers_completed_runs_and_preserves_archived(tmp_path: Path):
    runs_dir = _make_fake_registry_repo(tmp_path)
    _write_manifest(
        runs_dir / "exp_new_b",
        {"run_id": "exp_new_b", "display_name": "New Run B", "status": "COMPLETED", "seeds": [7, 13], "models": [], "data_files": {}},
    )
    _write_manifest(
        runs_dir / "exp_new_a",
        {"run_id": "exp_new_a", "display_name": "New Run A", "status": "COMPLETED", "seeds": [11], "models": [], "data_files": {}},
    )

    idx = load_registry_index(repo_root=tmp_path)
    assert [r["run_id"] for r in idx["runs"]] == ["archived_v1", "exp_new_a", "exp_new_b"]
    assert idx["runs"][0]["read_only"] is True
    assert idx["discovery_diagnostics"] == []


def test_registry_excludes_failed_and_incomplete_runs(tmp_path: Path):
    runs_dir = _make_fake_registry_repo(tmp_path)
    _write_manifest(runs_dir / "r_fail", {"run_id": "r_fail", "display_name": "Failed", "status": "FAILED"})
    _write_manifest(runs_dir / "r_int", {"run_id": "r_int", "display_name": "Interrupted", "status": "INTERRUPTED"})
    _write_manifest(runs_dir / "r_run", {"run_id": "r_run", "display_name": "Running", "status": "RUNNING"})
    _write_manifest(runs_dir / "r_badge", {"run_id": "r_badge", "display_name": "Bad Badge", "integrity_badge": "FAILED_RUN"})

    idx = load_registry_index(repo_root=tmp_path)
    assert [r["run_id"] for r in idx["runs"]] == ["archived_v1"]
    assert len(idx["discovery_diagnostics"]) == 4


def test_registry_prevents_duplicates(tmp_path: Path):
    runs_dir = _make_fake_registry_repo(tmp_path)
    # Collides with archived_v1
    _write_manifest(
        runs_dir / "dup_archived",
        {"run_id": "archived_v1", "display_name": "Duplicate Archived", "status": "COMPLETED"},
    )
    # Same run_id in two directories
    _write_manifest(runs_dir / "a_first", {"run_id": "same_id", "display_name": "First", "status": "COMPLETED"})
    _write_manifest(runs_dir / "b_second", {"run_id": "same_id", "display_name": "Second", "status": "COMPLETED"})

    idx = load_registry_index(repo_root=tmp_path)
    assert [r["run_id"] for r in idx["runs"]] == ["archived_v1", "same_id"]
    # Archived entry preserved intact, first discovered wins
    assert idx["runs"][0]["display_name"] == "Archived Run v1"
    assert idx["runs"][1]["display_name"] == "First"
    assert len(idx["discovery_diagnostics"]) == 2
    assert all("Duplicate" in d["reason"] for d in idx["discovery_diagnostics"])


def test_registry_handles_malformed_manifests_gracefully(tmp_path: Path):
    runs_dir = _make_fake_registry_repo(tmp_path)
    _write_manifest(runs_dir / "m_json", "{not valid json")
    _write_manifest(runs_dir / "m_list", [1, 2, 3])
    _write_manifest(runs_dir / "m_noid", {"display_name": "No ID", "status": "COMPLETED"})
    _write_manifest(runs_dir / "m_badmodels", {"run_id": "bm", "display_name": "Bad Models", "status": "COMPLETED", "models": ["x"]})
    _write_manifest(runs_dir / "m_badseeds", {"run_id": "bs", "display_name": "Bad Seeds", "status": "COMPLETED", "seeds": []})
    _write_manifest(runs_dir / "m_ok", {"run_id": "ok_run", "display_name": "Valid Run", "status": "COMPLETED"})

    discovered, diag = discover_run_manifests(repo_root=tmp_path)
    assert [r["run_id"] for r in discovered] == ["ok_run"]
    assert len(diag) == 5


# ==============================================================================
# STAGE 3.2.3 — CENTRALIZED RUN-AWARE DATA LOADING
# ==============================================================================
def test_resolve_and_load_run_uses_recorded_seed_and_val_size():
    rng = np.random.default_rng(0)
    x_tr = rng.random((40, 28, 28, 1), dtype=np.float32)
    y_tr = np.repeat(np.arange(10, dtype=np.int64), 4)
    x_te = rng.random((20, 28, 28, 1), dtype=np.float32)
    y_te = np.repeat(np.arange(10, dtype=np.int64), 2)
    loader = lambda: ((x_tr, y_tr), (x_te, y_te))

    run_a = {
        "run_id": "run_seed7_val10",
        "seed": 7,
        "split_metadata": {"random_seed": 7, "val_count": 10, "stratified": True},
    }
    run_b = {
        "run_id": "run_seed99_val20",
        "seed": 99,
        "split_metadata": {"random_seed": 99, "val_count": 20, "stratified": False},
    }
    run_c = {
        "run_id": "run_seed99_val10",
        "seed": 99,
        "split_metadata": {"random_seed": 99, "val_count": 10, "stratified": True},
    }

    sa = load_run_mnist_splits(run_a, data_loader=loader)
    sb = load_run_mnist_splits(run_b, data_loader=loader)
    sc = load_run_mnist_splits(run_c, data_loader=loader)

    assert len(sa["x_val"]) == 10 and sa["metadata"]["random_seed"] == 7
    assert len(sb["x_val"]) == 20 and sb["metadata"]["random_seed"] == 99 and sb["metadata"]["stratified"] is False
    assert len(sc["x_val"]) == 10 and sc["metadata"]["random_seed"] == 99
    # Different seed MUST produce different split indices (no silent fallback to seed=42)
    assert not np.array_equal(sa["val_indices"], sc["val_indices"])
    assert sa["resolved_split_config"]["val_size"] == 10


def test_archived_registry_runs_backward_compatibility():
    idx = load_registry_index(repo_root=REPO_ROOT, discover_runs=False)
    by_id = {r["run_id"]: r for r in idx["runs"]}

    for rid in ("corrected_v2_seed42", "exp_a_filtered_seed42", "exp_b_5way_seed42"):
        resolved = resolve_run_split_config(by_id[rid])
        assert resolved["seed"] == 42
        assert resolved["val_size"] == 6000
        assert resolved["stratified"] is True
        assert resolved["is_legacy_confounded"] is False

    legacy_resolved = resolve_run_split_config(by_id["legacy_v1_archived"])
    assert legacy_resolved["is_legacy_confounded"] is True
    assert legacy_resolved["seed"] is None
    assert legacy_resolved["val_size"] is None
    with pytest.raises(ValueError, match="does not define a reproducible stratified split"):
        load_run_mnist_splits(by_id["legacy_v1_archived"])


def test_resolve_run_rejects_missing_or_conflicting_metadata():
    # Missing both seed and val_size on non-legacy run
    with pytest.raises(ValueError, match="missing required split metadata"):
        resolve_run_split_config({"run_id": "new_incomplete"})

    # Missing val_size only
    with pytest.raises(ValueError, match="val_size"):
        resolve_run_split_config({"run_id": "no_val", "seed": 123})

    # Conflicting seed
    with pytest.raises(ValueError, match="conflicting seed"):
        resolve_run_split_config(
            {"run_id": "conflict_seed", "seed": 7, "split_metadata": {"random_seed": 42, "val_count": 100}}
        )

    # Conflicting val_size
    with pytest.raises(ValueError, match="conflicting validation size"):
        resolve_run_split_config(
            {
                "run_id": "conflict_val",
                "seed": 7,
                "split_metadata": {"random_seed": 7, "val_count": 2000},
                "config": {"split_configuration": {"real_val_samples": 6000}},
            }
        )

    # Non-positive val_size
    with pytest.raises(ValueError, match="non-positive"):
        resolve_run_split_config({"run_id": "neg_val", "seed": 7, "split_metadata": {"random_seed": 7, "val_count": 0}})

    # Multi-seed run uses active seed[-1] and YAML-style config.dataset.val_size
    multi = resolve_run_split_config(
        {"run_id": "multi", "seeds": [1, 2, 3], "config": {"dataset": {"val_size": 3000, "stratified": True}}}
    )
    assert multi["seed"] == 3 and multi["val_size"] == 3000 and multi["stratified"] is True
