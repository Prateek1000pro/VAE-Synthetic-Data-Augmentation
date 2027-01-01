"""Phase 3.5 tests: path containment, manifest v1.2, atomic index, determinism, ref CNN shuffle, Holm Wilcoxon, UI labels."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from artifact_utils import EXP_A_CANDIDATE_FILES, requires_artifacts

REPO_ROOT = Path(__file__).resolve().parents[1]
APP_DIR = REPO_ROOT / "app"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from vae_aug.config import (
    CNNConfig,
    DatasetConfig,
    FilteringConfig,
    SamplingConfig,
    StatsConfig,
    VAEConfig,
    load_platform_config,
)
from vae_aug.evaluation.statistics import adjust_multiseed_paired_tests, compare_multiseed_paired
from vae_aug.pipelines import runner as runner_mod
from vae_aug.registry import manager as mgr_mod
from vae_aug.registry.manager import (
    discover_run_manifests,
    find_run_candidate_paths,
    find_run_vae_paths,
    resolve_safe_repo_path,
    sha256_file,
    validate_run_manifest,
    write_json_atomic,
    write_registry_index,
)
from vae_aug.reproducibility import get_environment_snapshot, set_deterministic_seed
from vae_aug.visualization.plotly_charts import make_accuracy_bar_chart


# ==============================================================================
# H-2: REGISTRY PATH-CONTAINMENT VALIDATION
# ==============================================================================
def test_resolve_safe_repo_path_valid_and_rejects_escapes(tmp_path: Path):
    repo = tmp_path / "repo"
    outside = tmp_path / "outside"
    repo.mkdir()
    outside.mkdir()
    valid_file = repo / "runs" / "r1" / "models" / "enc.keras"
    valid_file.parent.mkdir(parents=True)
    valid_file.write_bytes(b"ok")
    secret_file = outside / "secret.keras"
    secret_file.write_bytes(b"nope")

    # Valid relative path succeeds
    resolved = resolve_safe_repo_path("runs/r1/models/enc.keras", repo_root=repo)
    assert resolved == valid_file.resolve()

    # Empty, NUL, non-string rejected
    for bad in ("", "   ", None, 123, "runs/bad\x00.keras"):
        with pytest.raises(ValueError):
            resolve_safe_repo_path(bad, repo_root=repo)

    # Parent traversal (POSIX & Windows) rejected
    for bad in ("../outside/secret.keras", "runs/../../outside/secret.keras", "..\\outside\\secret.keras", "runs\\..\\..\\outside\\secret.keras"):
        with pytest.raises(ValueError, match="traversal|escapes"):
            resolve_safe_repo_path(bad, repo_root=repo)

    # Absolute path outside repo rejected
    with pytest.raises(ValueError, match="escapes"):
        resolve_safe_repo_path(str(secret_file), repo_root=repo)

    # Windows-style drive-letter path outside repo rejected
    with pytest.raises(ValueError):
        resolve_safe_repo_path(r"Z:\external\model.keras", repo_root=repo)


def test_resolve_safe_repo_path_symlink_escape(tmp_path: Path):
    repo = tmp_path / "repo"
    outside = tmp_path / "outside"
    (repo / "runs" / "r1").mkdir(parents=True)
    outside.mkdir()
    secret_file = outside / "secret.keras"
    secret_file.write_bytes(b"nope")
    link_path = repo / "runs" / "r1" / "escape_link.keras"
    try:
        os.symlink(secret_file, link_path)
    except OSError:
        pytest.skip("Symlink creation requires elevated privileges on this Windows host")
    with pytest.raises(ValueError, match="escapes"):
        resolve_safe_repo_path("runs/r1/escape_link.keras", repo_root=repo)


def test_resolve_safe_repo_path_mocked_resolved_escape(tmp_path: Path, monkeypatch):
    """Platform-independent simulation of resolved-path escape (e.g. symlink/junction redirect).

    NOTE: This validates the containment logic inside resolve_safe_repo_path() after
    Path.resolve(); it does NOT prove OS-level Windows symlink creation or traversal behavior.
    """
    repo = tmp_path / "repo"
    outside = tmp_path / "outside"
    repo.mkdir()
    outside.mkdir()
    target_outside = (outside / "redirected.keras").resolve()
    orig_resolve = Path.resolve

    def _fake_resolve(self: Path, strict: bool = False):
        if "simulated_link.keras" in str(self):
            return target_outside
        return orig_resolve(self, strict=strict)

    monkeypatch.setattr(Path, "resolve", _fake_resolve)
    with pytest.raises(ValueError, match="escapes"):
        resolve_safe_repo_path("runs/r1/simulated_link.keras", repo_root=repo)


def test_validate_and_find_paths_block_malicious_manifests(tmp_path: Path):
    repo = tmp_path / "repo"
    (repo / "runs" / "bad_run").mkdir(parents=True)
    bad_manifest = {
        "run_id": "bad_run",
        "display_name": "Bad Path Run",
        "status": "COMPLETED",
        "models": [{"role": "vae_encoder", "path": "../../etc/passwd"}],
        "data_files": {"all_candidate_images": r"C:\Windows\System32\drivers\etc\hosts"},
    }
    ok, reason = validate_run_manifest(bad_manifest, repo_root=repo)
    assert ok is False and reason is not None
    assert "models[0].path" in reason

    # Bad data_files path also caught
    bad_data_manifest = {
        "run_id": "bad_data",
        "display_name": "Bad Data Path",
        "status": "COMPLETED",
        "models": [],
        "data_files": {"candidate_metadata": "../secret.csv"},
    }
    ok_d, reason_d = validate_run_manifest(bad_data_manifest, repo_root=repo)
    assert ok_d is False and "data_files" in (reason_d or "")

    # find_run_vae_paths & find_run_candidate_paths refuse escaping paths
    assert find_run_vae_paths(bad_manifest, repo_root=repo) is None
    assert find_run_candidate_paths(
        {
            "data_files": {
                "all_candidate_images": "../a.npy",
                "all_candidate_labels": "../b.npy",
                "candidate_metadata": "../c.csv",
            }
        },
        repo_root=repo,
    ) is None

    # Discovery skips bad manifest with clear diagnostic
    (repo / "runs" / "bad_run" / "manifest.json").write_text(json.dumps(bad_manifest), encoding="utf-8")
    disc, diags = discover_run_manifests(repo_root=repo)
    assert disc == [] and len(diags) == 1
    assert "models[0].path" in diags[0]["reason"]


def test_schema_1_0_and_1_1_backward_compatibility(tmp_path: Path):
    repo = tmp_path / "repo"
    (repo / "runs" / "r10").mkdir(parents=True)
    (repo / "runs" / "r11").mkdir(parents=True)
    m10 = {"schema_version": "1.0", "run_id": "legacy_10", "display_name": "Schema 1.0 Run", "models": []}
    m11 = {"schema_version": "1.1", "run_id": "plat_11", "display_name": "Schema 1.1 Run", "status": "COMPLETED", "models": [], "data_files": {}}
    (repo / "runs" / "r10" / "manifest.json").write_text(json.dumps(m10), encoding="utf-8")
    (repo / "runs" / "r11" / "manifest.json").write_text(json.dumps(m11), encoding="utf-8")

    disc, diags = discover_run_manifests(repo_root=repo)
    assert [r["run_id"] for r in disc] == ["legacy_10", "plat_11"]
    assert diags == []


# ==============================================================================
# H-1 & M-2 & M-3: MANIFEST v1.2, DETERMINISM METADATA, REF CNN SHUFFLE (MOCKED)
# ==============================================================================
def test_runner_manifest_v1_2_config_hashes_determinism_and_ref_shuffle(tmp_path: Path, monkeypatch):
    rng = np.random.default_rng(1)
    x_tr = rng.random((40, 28, 28, 1), dtype=np.float32)
    y_tr = np.repeat(np.arange(10, dtype=np.int64), 4)
    x_te = rng.random((20, 28, 28, 1), dtype=np.float32)
    y_te = np.repeat(np.arange(10, dtype=np.int64), 2)
    monkeypatch.setattr(runner_mod, "load_mnist_normalized", lambda: ((x_tr, y_tr), (x_te, y_te)))

    fit_calls = []
    det_calls = []

    class _FakeHist:
        history = {"loss": [0.5], "accuracy": [0.8], "val_loss": [0.6], "val_accuracy": [0.75]}

    class _FakeModel:
        def __init__(self, tag: str):
            self.tag = tag

        def fit(self, data, **kwargs):
            fit_calls.append((self.tag, type(data).__name__, kwargs.get("shuffle")))
            return _FakeHist()

        def predict(self, x, **_kwargs):
            out = np.zeros((len(x), 10), dtype=np.float32)
            out[:, 0] = 0.9
            out[:, 1] = 0.1
            return out

        def save(self, path):
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            Path(path).write_bytes(f"weights-{self.tag}".encode("utf-8"))

    monkeypatch.setattr(
        runner_mod,
        "build_vae",
        lambda **_kw: (_FakeModel("vae"), _FakeModel("enc"), _FakeModel("dec")),
    )
    monkeypatch.setattr(runner_mod, "build_cnn", lambda **_kw: _FakeModel("cnn"))
    monkeypatch.setattr(
        runner_mod,
        "generate_class_conditioned_samples",
        lambda **_kw: (
            np.zeros((10, 28, 28, 1), dtype=np.float32),
            np.arange(10, dtype=np.int64),
        ),
    )

    def _fake_det(seed=42, enable_op_determinism=True):
        det_calls.append((seed, enable_op_determinism))
        return {
            "seed": seed,
            "op_determinism_requested": enable_op_determinism,
            "op_determinism_enabled": True,
            "op_determinism_error": None,
            "tf_available": True,
        }

    monkeypatch.setattr(runner_mod, "set_deterministic_seed", _fake_det)
    # Track deterministic dataset calls (ref_cnn for Variant C MUST use it!)
    ds_calls = []
    monkeypatch.setattr(
        runner_mod,
        "build_deterministic_dataset",
        lambda **kw: (ds_calls.append(kw), "FAKE_TF_DATASET")[1],
    )

    base_cfg = load_platform_config()
    custom_cfg = type(base_cfg)(
        random_seed=7,
        enable_op_determinism=True,
        paths=base_cfg.paths,
        dataset=DatasetConfig(image_shape=(28, 28, 1), num_classes=10, val_size=10, stratified=True),
        vae=VAEConfig(latent_dim=12, beta=2.5, epochs=3, batch_size=16, learning_rate=0.002),
        sampling=SamplingConfig(synthetic_per_class=1, noise_stddev=0.35, use_full_pool=False),
        filtering=FilteringConfig(confidence_threshold=0.72),
        cnn=CNNConfig(epochs=2, batch_size=16, dropout_rate=0.25),
        traditional_aug=base_cfg.traditional_aug,
        statistics=StatsConfig(significance_alpha=0.01, bootstrap_samples=100),
    )

    res = runner_mod.run_controlled_experiment(
        custom_cfg,
        seeds=[7, 13],
        variants=["A", "C"],
        runs_dir=tmp_path,
        vae_epochs_override=4,
        confidence_threshold=0.65,
    )
    mf = res["manifest"]

    # Schema 1.2 + effective config snapshot (reflects overrides, NOT defaults)
    assert mf["schema_version"] == "1.2"
    assert mf["config"]["vae"]["latent_dim"] == 12
    assert mf["config"]["vae"]["beta"] == 2.5
    assert mf["config"]["vae"]["epochs"] == 4  # override captured!
    assert mf["config"]["filtering"]["confidence_threshold"] == 0.65  # override captured!
    assert mf["config"]["statistics"]["significance_alpha"] == 0.01
    assert mf["top_level_models_seed"] == 13

    # Determinism metadata recorded
    assert mf["environment"]["determinism"]["op_determinism_enabled"] is True
    assert mf["per_seed_results"]["7"]["determinism"]["seed"] == 7

    # Per-seed checkpoint SHA-256 matches actual final files on disk
    for sk in ("7", "13"):
        ckpts = mf["per_seed_results"][sk]["checkpoints"]
        assert set(ckpts.keys()) >= {"variant_a", "variant_c", "vae_encoder", "vae_decoder"}
        for info in ckpts.values():
            p = Path(info["path"])
            assert p.is_file()
            actual_hash = sha256_file(p)
            assert info["sha256"] == actual_hash
            assert info["sha256_prefix"] == actual_hash[:12]
            assert info["size_bytes"] == p.stat().st_size

    # M-3: ref_cnn trained with build_deterministic_dataset + shuffle=False
    cnn_fits = [c for c in fit_calls if c[0] == "cnn"]
    assert len(cnn_fits) >= 2
    assert all(c[2] is False for c in cnn_fits)
    assert len(ds_calls) >= 2  # ref_cnn + Variant C for each seed

    # M-5: Dynamic alpha column header matches custom alpha=0.01
    assert "Significant (alpha=0.01)" in mf["mcnemar_rows"][0]


# ==============================================================================
# M-1: ATOMIC REGISTRY INDEX WRITES
# ==============================================================================
def test_atomic_registry_index_preserves_previous_on_failure(tmp_path: Path, monkeypatch):
    idx_path = tmp_path / "registry" / "index.json"
    idx_path.parent.mkdir(parents=True)
    original_content = {"schema_version": "1.0", "runs": [{"run_id": "keep_me"}]}
    write_json_atomic(idx_path, original_content)

    def _boom_replace(_src, _dst):
        raise OSError("simulated atomic replace failure")

    monkeypatch.setattr(mgr_mod.os, "replace", _boom_replace)
    with pytest.raises(OSError, match="simulated atomic replace failure"):
        write_registry_index(repo_root=tmp_path, registry_path=idx_path)

    # Previous valid index MUST remain untouched and zero .tmp leftovers exist
    assert json.loads(idx_path.read_text(encoding="utf-8")) == original_content
    assert list(idx_path.parent.glob("*.tmp")) == []


# ==============================================================================
# M-2: DETERMINISM STATUS REPORTING
# ==============================================================================
def test_set_deterministic_seed_reports_requested_vs_enabled(monkeypatch):
    st_ok = set_deterministic_seed(42, enable_op_determinism=False)
    assert st_ok["op_determinism_requested"] is False
    assert st_ok["op_determinism_enabled"] is False
    snap = get_environment_snapshot(determinism_status=st_ok)
    assert snap["determinism"]["op_determinism_requested"] is False
    assert "pythonhashseed" in snap

    import tensorflow as tf

    def _fail_det():
        raise RuntimeError("mock determinism unsupported")

    monkeypatch.setattr(tf.config.experimental, "enable_op_determinism", _fail_det)
    with pytest.warns(RuntimeWarning, match="could not be enabled"):
        st_fail = set_deterministic_seed(42, enable_op_determinism=True)
    assert st_fail["op_determinism_requested"] is True
    assert st_fail["op_determinism_enabled"] is False
    assert "mock determinism unsupported" in (st_fail["op_determinism_error"] or "")


# ==============================================================================
# M-4: MULTI-SEED WILCOXON & HOLM-BONFERRONI EDGE CASES
# ==============================================================================
def test_multiseed_wilcoxon_holm_and_edge_cases():
    # Insufficient seeds (<2): no fabricated p-value
    ins = compare_multiseed_paired([98.0], [98.5], alpha=0.05)
    assert ins["status"] == "INSUFFICIENT_SEEDS"
    assert ins["wilcoxon_pvalue"] is None
    assert ins["sufficient_power_for_alpha"] is False
    assert ins["std_delta"] == 0.0

    # All-zero differences
    zero = compare_multiseed_paired([98.0, 98.1, 98.2], [98.0, 98.1, 98.2], alpha=0.05)
    assert zero["status"] == "ALL_ZERO_DIFF"
    assert zero["wilcoxon_pvalue"] == 1.0
    assert zero["std_delta"] == 0.0

    # Small valid sample (n=3): min achievable p = 0.25 > 0.05 -> power warning flag False
    small = compare_multiseed_paired([98.0, 98.1, 98.2], [98.5, 98.6, 98.7], alpha=0.05)
    assert small["status"] == "OK"
    assert np.isclose(small["min_achievable_pvalue"], 0.25)
    assert small["sufficient_power_for_alpha"] is False

    # Larger sample (n=7) with Holm-Bonferroni adjustment across multiple variants
    base = [98.0, 98.1, 98.2, 98.0, 98.1, 98.3, 98.2]
    better = [98.8, 98.9, 99.0, 98.7, 98.9, 99.1, 99.0]
    same = [98.05, 98.05, 98.22, 97.99, 98.11, 98.29, 98.21]
    raw_map = {
        "B_vs_A": compare_multiseed_paired(base, better, alpha=0.05),
        "C_vs_A": compare_multiseed_paired(base, same, alpha=0.05),
        "D_vs_A": ins,
    }
    adj = adjust_multiseed_paired_tests(raw_map, alpha=0.05)
    assert adj["B_vs_A"]["correction_method"] == "holm-bonferroni"
    assert adj["B_vs_A"]["holm_adjusted_pvalue"] >= adj["B_vs_A"]["raw_pvalue"]
    assert adj["B_vs_A"]["is_significant_holm"] is True
    assert adj["D_vs_A"]["holm_adjusted_pvalue"] is None
    assert adj["D_vs_A"]["is_significant_holm"] is False

    # Invalid inputs rejected
    with pytest.raises(ValueError, match="equal length"):
        compare_multiseed_paired([98.0, 98.1], [98.0])
    with pytest.raises(ValueError, match="finite"):
        compare_multiseed_paired([98.0, float("nan")], [98.0, 98.1])


@pytest.mark.parametrize(
    "m_comparisons,alpha,n_seeds,expected_first_thr,expected_can_pass,expected_min_seeds",
    [
        # m=1, alpha=0.05 -> alpha/1=0.05; n=6 gives p_min=0.03125 < 0.05
        (1, 0.05, 6, 0.05, True, 6),
        # m=2, alpha=0.05 -> alpha/2=0.025; n=6 gives p_min=0.03125 >= 0.025 (FAILS Holm!)
        (2, 0.05, 6, 0.025, False, 7),
        (2, 0.05, 7, 0.025, True, 7),
        # m=4, alpha=0.05 -> alpha/4=0.0125; n=6 & n=7 FAIL Holm, n=8 clears!
        (4, 0.05, 6, 0.0125, False, 8),
        (4, 0.05, 7, 0.0125, False, 8),
        (4, 0.05, 8, 0.0125, True, 8),
        # Different alpha: m=4, alpha=0.01 -> alpha/4=0.0025; needs 10 non-zero diffs
        (4, 0.01, 9, 0.0025, False, 10),
        (4, 0.01, 10, 0.0025, True, 10),
    ],
)
def test_holm_bonferroni_family_size_and_minimum_seeds(
    m_comparisons: int,
    alpha: float,
    n_seeds: int,
    expected_first_thr: float,
    expected_can_pass: bool,
    expected_min_seeds: int,
):
    base = [98.0 + 0.05 * i for i in range(n_seeds)]
    raw_map = {}
    for j in range(m_comparisons):
        other = [v + 0.5 + 0.01 * j for v in base]
        raw_map[f"V{j}_vs_A"] = compare_multiseed_paired(base, other, alpha=alpha)

    adj = adjust_multiseed_paired_tests(raw_map, alpha=alpha)
    for j in range(m_comparisons):
        item = adj[f"V{j}_vs_A"]
        assert item["holm_family_size"] == m_comparisons
        assert np.isclose(item["first_holm_threshold"], expected_first_thr)
        assert item["min_nonzero_seeds_for_first_holm"] == expected_min_seeds
        assert item["can_pass_first_holm_threshold"] is expected_can_pass
        assert np.isclose(item["min_achievable_adjusted_pvalue"], min(1.0, (2.0 / (2 ** n_seeds)) * m_comparisons))
        assert item["is_significant_holm"] is expected_can_pass


def test_holm_bonferroni_mixed_zero_and_insufficient_family():
    base = [98.0, 98.1, 98.2, 98.3, 98.4, 98.5]  # n=6
    raw_map = {
        "B_vs_A": compare_multiseed_paired(base, [v + 0.5 for v in base], alpha=0.05),
        "C_vs_A": compare_multiseed_paired(base, list(base), alpha=0.05),  # all-zero diff (valid p=1.0)
        "D_vs_A": compare_multiseed_paired([98.0], [98.5], alpha=0.05),  # insufficient seeds (retained in planned family)
    }
    adj = adjust_multiseed_paired_tests(raw_map, alpha=0.05)
    # Full planned family size stays 3 (2 testable + 1 untestable); untestable NOT dropped!
    assert adj["B_vs_A"]["planned_comparisons"] == 3
    assert adj["B_vs_A"]["testable_comparisons"] == 2
    assert adj["B_vs_A"]["untestable_comparisons"] == 1
    assert adj["B_vs_A"]["planned_family_size"] == 3
    assert adj["B_vs_A"]["holm_family_size"] == 3
    assert np.isclose(adj["B_vs_A"]["first_holm_threshold"], 0.05 / 3)
    assert adj["B_vs_A"]["can_pass_first_holm_threshold"] is False
    assert adj["B_vs_A"]["is_significant_holm"] is False
    assert adj["C_vs_A"]["comparison_status"] == "ALL_ZERO_DIFF"
    assert adj["C_vs_A"]["family_status"] == "TESTED"
    assert adj["C_vs_A"]["raw_p_value"] == 1.0
    assert adj["C_vs_A"]["adjusted_p_value"] == 1.0
    assert adj["D_vs_A"]["comparison_status"] == "INSUFFICIENT_SEEDS"
    assert adj["D_vs_A"]["family_status"] == "UNTESTABLE_INSUFFICIENT_SEEDS"
    assert adj["D_vs_A"]["raw_p_value"] is None
    assert adj["D_vs_A"]["adjusted_p_value"] is None
    assert adj["D_vs_A"]["holm_placeholder_used"] == 1.0


def test_holm_planned_family_4_cases_and_exact_hand_calculation():
    # Case A: 4 planned, all testable (independent hand-calculated Holm-Bonferroni example)
    # Sorted raw p-values: 0.010, 0.020, 0.040, 0.200 with m=4
    # Multipliers (4, 3, 2, 1): [0.040, 0.060, 0.080, 0.200] -> cumulative max: same
    case_a = {
        "B_vs_A": {"status": "OK", "wilcoxon_pvalue": 0.010, "min_achievable_pvalue": 0.0078125},
        "C_vs_A": {"status": "OK", "wilcoxon_pvalue": 0.020, "min_achievable_pvalue": 0.0078125},
        "D_vs_A": {"status": "OK", "wilcoxon_pvalue": 0.040, "min_achievable_pvalue": 0.0078125},
        "E_vs_A": {"status": "OK", "wilcoxon_pvalue": 0.200, "min_achievable_pvalue": 0.0078125},
    }
    res_a = adjust_multiseed_paired_tests(case_a, alpha=0.05)
    assert res_a["B_vs_A"]["planned_comparisons"] == 4
    assert res_a["B_vs_A"]["testable_comparisons"] == 4
    assert res_a["B_vs_A"]["untestable_comparisons"] == 0
    assert np.isclose(res_a["B_vs_A"]["adjusted_p_value"], 0.040)
    assert res_a["B_vs_A"]["is_significant_holm"] is True
    assert np.isclose(res_a["C_vs_A"]["adjusted_p_value"], 0.060)
    assert res_a["C_vs_A"]["is_significant_holm"] is False
    assert np.isclose(res_a["D_vs_A"]["adjusted_p_value"], 0.080)
    assert np.isclose(res_a["E_vs_A"]["adjusted_p_value"], 0.200)

    # Case B: 4 planned, 3 testable + 1 INSUFFICIENT_SEEDS -> m MUST remain 4 (NOT 3!)
    # With m=4: B_vs_A raw p=0.015 -> adjusted = 4 * 0.015 = 0.060 (NOT significant!)
    # If m had wrongly shrunk to 3: 3 * 0.015 = 0.045 (FALSE significant!)
    case_b = {
        "B_vs_A": {"status": "OK", "wilcoxon_pvalue": 0.015, "min_achievable_pvalue": 0.0078125},
        "C_vs_A": {"status": "OK", "wilcoxon_pvalue": 0.050, "min_achievable_pvalue": 0.0078125},
        "D_vs_A": {"status": "OK", "wilcoxon_pvalue": 0.200, "min_achievable_pvalue": 0.0078125},
        "E_vs_A": {"status": "INSUFFICIENT_SEEDS", "wilcoxon_pvalue": None, "min_achievable_pvalue": None},
    }
    res_b = adjust_multiseed_paired_tests(case_b, alpha=0.05)
    assert res_b["B_vs_A"]["planned_family_size"] == 4
    assert res_b["B_vs_A"]["testable_comparisons"] == 3
    assert res_b["B_vs_A"]["untestable_comparisons"] == 1
    assert np.isclose(res_b["B_vs_A"]["first_holm_threshold"], 0.0125)
    assert np.isclose(res_b["B_vs_A"]["raw_p_value"], 0.015)  # raw preserved unchanged
    assert np.isclose(res_b["B_vs_A"]["adjusted_p_value"], 0.060)
    assert res_b["B_vs_A"]["is_significant_holm"] is False
    assert res_b["E_vs_A"]["raw_p_value"] is None
    assert res_b["E_vs_A"]["adjusted_p_value"] is None
    assert res_b["E_vs_A"]["comparison_status"] == "INSUFFICIENT_SEEDS"
    assert res_b["E_vs_A"]["holm_placeholder_used"] == 1.0

    # Verify dropping untestable E_vs_A cannot be equal to or stricter than keeping m=4
    res_dropped = adjust_multiseed_paired_tests({k: v for k, v in case_b.items() if k != "E_vs_A"}, alpha=0.05)
    assert res_dropped["B_vs_A"]["adjusted_p_value"] < res_b["B_vs_A"]["adjusted_p_value"]

    # Case C: 4 planned, 3 testable + 1 invalid/missing p-value (None, NaN, out-of-range)
    for bad_p, exp_status in [(None, "MISSING_PVALUE"), (float("nan"), "INVALID_PVALUE"), (1.25, "INVALID_PVALUE"), (-0.1, "INVALID_PVALUE")]:
        case_c = {
            "B_vs_A": {"status": "OK", "wilcoxon_pvalue": 0.015},
            "C_vs_A": {"status": "OK", "wilcoxon_pvalue": 0.050},
            "D_vs_A": {"status": "OK", "wilcoxon_pvalue": 0.200},
            "E_vs_A": {"status": "OK", "wilcoxon_pvalue": bad_p},
        }
        res_c = adjust_multiseed_paired_tests(case_c, alpha=0.05)
        assert res_c["B_vs_A"]["planned_family_size"] == 4
        assert res_c["B_vs_A"]["testable_comparisons"] == 3
        assert res_c["B_vs_A"]["untestable_comparisons"] == 1
        assert np.isclose(res_c["B_vs_A"]["adjusted_p_value"], 0.060)
        assert res_c["E_vs_A"]["comparison_status"] == exp_status
        assert res_c["E_vs_A"]["raw_p_value"] is None
        assert res_c["E_vs_A"]["adjusted_p_value"] is None
        assert res_c["E_vs_A"]["holm_placeholder_used"] == 1.0

    # Explicit planned_family_size larger than passed dict is honored; smaller raises
    res_ext = adjust_multiseed_paired_tests({"B_vs_A": {"status": "OK", "wilcoxon_pvalue": 0.015}}, alpha=0.05, planned_family_size=4)
    assert res_ext["B_vs_A"]["planned_comparisons"] == 4
    assert res_ext["B_vs_A"]["testable_comparisons"] == 1
    assert res_ext["B_vs_A"]["untestable_comparisons"] == 3
    assert np.isclose(res_ext["B_vs_A"]["adjusted_p_value"], 0.060)
    with pytest.raises(ValueError, match="cannot be smaller"):
        adjust_multiseed_paired_tests(case_b, alpha=0.05, planned_family_size=3)


def test_page7_displays_planned_testable_untestable_counts():
    src = (APP_DIR / "pages" / "7_Experiment_Comparison.py").read_text(encoding="utf-8")
    assert "Planned Comparisons" in src
    assert "Testable Comparisons" in src
    assert "Untestable Comparisons" in src
    assert "Planned Family Preserved" in src
    assert "raw_p_value" in src
    assert "adjusted_p_value" in src


# ==============================================================================
# M-5, M-6, M-7: VISUALIZATION LABELS, DYNAMIC ALPHA & GENERATIVE REPORT SCOPE
# ==============================================================================
def test_accuracy_bar_chart_explicitly_labels_sd():
    fig = make_accuracy_bar_chart(["A", "B"], [98.5, 98.8], title="Accuracy", error_bars=[0.1, 0.2])
    assert "±1 SD" in fig.layout.title.text
    assert "±1 SD" in fig.data[0].hovertemplate

    fig2 = make_accuracy_bar_chart(["A", "B"], [98.5, 98.8], title="Accuracy", error_bars=None)
    assert "SD" not in fig2.layout.title.text


@requires_artifacts(*EXP_A_CANDIDATE_FILES)
def test_page4_generative_report_explicitly_labels_test_reference_fid():
    at = AppTest.from_file(str(APP_DIR / "pages" / "4_Quality_and_Filtering.py"), default_timeout=60).run()
    assert len(at.exception) == 0
    full_text = "\n".join(str(m.value) for m in at.markdown) + "\n" + "\n".join(str(c.value) for c in at.caption)
    assert "2,000 test" in full_text or "2,000-sample held-out test-set reference" in full_text
    assert "NOT a training metric" in full_text

    # Ensure Page 4 scopes report strictly to specific run IDs, not all read_only runs
    src = (APP_DIR / "pages" / "4_Quality_and_Filtering.py").read_text(encoding="utf-8")
    assert '_GENERATIVE_REPORT_RUN_IDS = ("corrected_v2_seed42", "exp_a_filtered_seed42")' in src
    assert 'selected_run.get("read_only", False)' not in src


def test_page7_statistical_labels_and_dynamic_alpha():
    src = (APP_DIR / "pages" / "7_Experiment_Comparison.py").read_text(encoding="utf-8")
    assert "_resolve_effective_alpha" in src
    assert "±1 SD" in src
    assert "NOT a 95% confidence interval" in src
    assert "Statistical Power Caveat" in src

    at = AppTest.from_file(str(APP_DIR / "pages" / "7_Experiment_Comparison.py"), default_timeout=60).run()
    assert len(at.exception) == 0
