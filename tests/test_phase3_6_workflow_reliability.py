"""Phase 3.6.1 regression tests: VAE cache keys, checkpoint boundaries, CLI lazy YAML, candidate safety, cross-run state."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

REPO_ROOT = Path(__file__).resolve().parents[1]
APP_DIR = REPO_ROOT / "app"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))


# ==============================================================================
# WF-H1: COMPLETE VAE CACHE FINGERPRINTING (ENCODER + DECODER HASHES)
# ==============================================================================
def test_vae_cache_key_invalidates_on_encoder_or_decoder_change(tmp_path: Path, monkeypatch):
    import components.shared as shared_mod

    enc_p = tmp_path / "vae_encoder.keras"
    dec_p = tmp_path / "vae_decoder.keras"
    enc_p.write_bytes(b"encoder-v1")
    dec_p.write_bytes(b"decoder-16d-v1")

    load_calls = []

    def _fake_loader(path: str):
        content = Path(path).read_bytes()
        load_calls.append((Path(path).name, content))
        if b"decoder-8d" in content:
            return SimpleNamespace(input_shape=(None, 8), output_shape=(None, 28, 28, 1))
        if b"decoder-" in content:
            return SimpleNamespace(input_shape=(None, 16), output_shape=(None, 28, 28, 1))
        return SimpleNamespace(input_shape=(None, 28, 28, 1), output_shape=[(None, 16), (None, 16), (None, 16)])

    monkeypatch.setattr(shared_mod, "load_legacy_keras_model", _fake_loader)
    shared_mod.load_vae_pair_by_paths.clear()

    # Initial load
    k1 = shared_mod._compute_vae_pair_cache_key(str(enc_p), str(dec_p))
    _e1, d1 = shared_mod.load_vae_pair_by_paths(str(enc_p), str(dec_p), cache_key=k1)
    assert d1.input_shape == (None, 16)
    assert len(load_calls) == 2

    # 3. Both unchanged -> cache reused (no extra loader call)
    k1_repeat = shared_mod._compute_vae_pair_cache_key(str(enc_p), str(dec_p))
    assert k1_repeat == k1
    _e1b, d1b = shared_mod.load_vae_pair_by_paths(str(enc_p), str(dec_p), cache_key=k1_repeat)
    assert d1b is d1
    assert len(load_calls) == 2

    # 1. & 4. Encoder unchanged + decoder replaced in-place (16D -> 8D) -> cache INVALIDATED!
    dec_p.write_bytes(b"decoder-8d-v2!!")
    k2 = shared_mod._compute_vae_pair_cache_key(str(enc_p), str(dec_p))
    assert k2 != k1
    _e2, d2 = shared_mod.load_vae_pair_by_paths(str(enc_p), str(dec_p), cache_key=k2)
    assert d2.input_shape == (None, 8)
    assert len(load_calls) == 4

    # 2. Encoder changed + decoder unchanged -> cache INVALIDATED!
    enc_p.write_bytes(b"encoder-v2")
    k3 = shared_mod._compute_vae_pair_cache_key(str(enc_p), str(dec_p))
    assert k3 != k2
    shared_mod.load_vae_pair_by_paths(str(enc_p), str(dec_p), cache_key=k3)
    assert len(load_calls) == 6

    # Clean up cache entries pointing at tmp_path
    shared_mod.load_vae_pair_by_paths.clear()


# ==============================================================================
# WF-H2: CHECKPOINT SHA-256 VERIFICATION & UI ERROR BOUNDARIES
# ==============================================================================
def test_verify_and_load_run_vae_mismatch_missing_and_incompatible(tmp_path: Path, monkeypatch):
    import components.shared as shared_mod
    from vae_aug.registry.manager import sha256_file

    repo = tmp_path / "repo"
    models_dir = repo / "runs" / "r1" / "models"
    models_dir.mkdir(parents=True)
    enc_p = models_dir / "vae_encoder.keras"
    dec_p = models_dir / "vae_decoder.keras"
    enc_p.write_bytes(b"valid-enc")
    dec_p.write_bytes(b"valid-dec")
    enc_sha = sha256_file(enc_p)
    dec_sha = sha256_file(dec_p)

    monkeypatch.setattr(shared_mod, "REPO_ROOT", repo)
    shared_mod.load_vae_pair_by_paths.clear()

    monkeypatch.setattr(
        shared_mod,
        "load_legacy_keras_model",
        lambda p: SimpleNamespace(input_shape=(None, 16), output_shape=(None, 28, 28, 1))
        if "decoder" in p
        else SimpleNamespace(input_shape=(None, 28, 28, 1), output_shape=[(None, 16), (None, 16), (None, 16)]),
    )

    # Verified match succeeds
    run_ok = {
        "run_id": "r1",
        "models": [
            {"role": "vae_encoder", "path": "runs/r1/models/vae_encoder.keras", "sha256_prefix": enc_sha[:12]},
            {"role": "vae_decoder", "path": "runs/r1/models/vae_decoder.keras", "sha256_prefix": dec_sha[:12]},
        ],
    }
    _e, _d, meta = shared_mod.verify_and_load_run_vae(run_ok)
    assert meta["hash_status"] == "VERIFIED" and meta["latent_dim"] == 16

    # Encoder mismatch rejected (never silently loaded)
    run_bad_enc = {
        "run_id": "r1",
        "models": [
            {"role": "vae_encoder", "path": "runs/r1/models/vae_encoder.keras", "sha256_prefix": "000000000000"},
            {"role": "vae_decoder", "path": "runs/r1/models/vae_decoder.keras", "sha256_prefix": dec_sha[:12]},
        ],
    }
    with pytest.raises(ValueError, match="Encoder checkpoint SHA-256 mismatch"):
        shared_mod.verify_and_load_run_vae(run_bad_enc)

    # Decoder mismatch rejected
    run_bad_dec = {
        "run_id": "r1",
        "models": [
            {"role": "vae_encoder", "path": "runs/r1/models/vae_encoder.keras", "sha256_prefix": enc_sha[:12]},
            {"role": "vae_decoder", "path": "runs/r1/models/vae_decoder.keras", "sha256_prefix": "ffffffffffff"},
        ],
    }
    with pytest.raises(ValueError, match="Decoder checkpoint SHA-256 mismatch"):
        shared_mod.verify_and_load_run_vae(run_bad_dec)

    # Missing hash metadata -> explicit METADATA_MISSING compatibility mode
    run_no_hash = {
        "run_id": "r1",
        "models": [
            {"role": "vae_encoder", "path": "runs/r1/models/vae_encoder.keras"},
            {"role": "vae_decoder", "path": "runs/r1/models/vae_decoder.keras"},
        ],
    }
    _e, _d, meta_miss = shared_mod.verify_and_load_run_vae(run_no_hash)
    assert meta_miss["hash_status"] == "METADATA_MISSING"
    assert set(meta_miss["missing_hash_roles"]) == {"vae_encoder", "vae_decoder"}

    # Incompatible encoder (16D) vs decoder (8D) rejected upfront
    shared_mod.load_vae_pair_by_paths.clear()
    monkeypatch.setattr(
        shared_mod,
        "load_legacy_keras_model",
        lambda p: SimpleNamespace(input_shape=(None, 8), output_shape=(None, 28, 28, 1))
        if "decoder" in p
        else SimpleNamespace(input_shape=(None, 28, 28, 1), output_shape=[(None, 16), (None, 16), (None, 16)]),
    )
    with pytest.raises(ValueError, match="Incompatible VAE checkpoint pair"):
        shared_mod.verify_and_load_run_vae(run_ok)
    shared_mod.load_vae_pair_by_paths.clear()


@pytest.mark.parametrize(
    "page_file",
    ["1_VAE_Studio.py", "3_Synthetic_Generator.py"],
)
def test_pages_1_and_3_handle_corrupted_checkpoint_gracefully(page_file: str, monkeypatch):
    import components.shared as shared_mod

    def _boom_load(_run):
        raise ValueError("Simulated corrupted checkpoint archive")

    # Stub run-selector availability so this error-boundary test runs portably even
    # in a fresh clone where Git-ignored .keras checkpoints are absent.
    monkeypatch.setattr(
        shared_mod,
        "get_run_vae_info",
        lambda _run: {"encoder_path": "mock_enc.keras", "decoder_path": "mock_dec.keras"},
    )
    monkeypatch.setattr(shared_mod, "verify_and_load_run_vae", _boom_load)
    at = AppTest.from_file(str(APP_DIR / "pages" / page_file), default_timeout=60).run()
    assert len(at.exception) == 0
    md_text = "\n".join(str(m.value) for m in at.markdown)
    assert "Checkpoint Load Error" in md_text
    assert "Simulated corrupted checkpoint archive" in md_text


# ==============================================================================
# WF-M1: CLI LAZY YAML CONFIG LOADING
# ==============================================================================
def test_cli_read_only_commands_succeed_with_invalid_yaml(tmp_path: Path):
    import importlib.util

    bad_cfg = tmp_path / "bad_cfg"
    bad_cfg.mkdir()
    (bad_cfg / "vae.yaml").write_text("vae:\n  beta: .nan\n", encoding="utf-8")

    # Run real subprocess for list & inspect (read-only commands do NOT touch config)
    p_list = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "cli.py"), "list"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert p_list.returncode == 0
    assert "exp_b_5way_seed42" in p_list.stdout

    p_insp = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "cli.py"), "inspect", "--run-id", "exp_b_5way_seed42"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert p_insp.returncode == 0
    assert json.loads(p_insp.stdout)["run_id"] == "exp_b_5way_seed42"

    # In-process check with deliberately invalid configs_dir: list/inspect succeed, run fails cleanly with rc=2
    spec = importlib.util.spec_from_file_location("vae_aug_cli_p36", REPO_ROOT / "scripts" / "cli.py")
    assert spec is not None and spec.loader is not None
    cli_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli_mod)

    assert cli_mod.main(["list"], repo_root=REPO_ROOT, configs_dir=bad_cfg) == 0
    assert cli_mod.main(["inspect", "--run-id", "exp_b_5way_seed42"], repo_root=REPO_ROOT, configs_dir=bad_cfg) == 0
    assert cli_mod.main(["run", "--smoke-test"], repo_root=REPO_ROOT, configs_dir=bad_cfg) == 2


# ==============================================================================
# WF-M2 & WF-M6: PAGE 2 & PAGE 7 CROSS-RUN WIDGET STATE INVALIDATION
# ==============================================================================
def test_page2_and_page7_widget_keys_and_invalidation():
    p2_src = (APP_DIR / "pages" / "2_Latent_Space_Explorer.py").read_text(encoding="utf-8")
    assert 'method_key = f"latent_selected_method_{run_id}"' in p2_src
    assert "key=method_key" in p2_src

    p7_src = (APP_DIR / "pages" / "7_Experiment_Comparison.py").read_text(encoding="utf-8")
    assert 'invalidate_run_state(run["run_id"], "cmp_active_run_id", ["cmp_seed_selector"])' in p7_src
    assert "v1.1 / v1.2 runs" in p7_src


# ==============================================================================
# WF-M3: CANDIDATE ARRAY SAFETY & SPARSE INDEX MAPPING
# ==============================================================================
def test_candidate_array_validation_and_sparse_positions(tmp_path: Path):
    import components.shared as shared_mod

    shared_mod.load_candidates_from_paths.clear()
    imgs = np.zeros((5, 28, 28, 1), dtype=np.float32)
    lbls = np.arange(5, dtype=np.int64)
    img_p = tmp_path / "imgs.npy"
    lbl_p = tmp_path / "lbls.npy"
    csv_p = tmp_path / "meta.csv"
    np.save(img_p, imgs)
    np.save(lbl_p, lbls)

    # Valid sparse subset mapping
    sparse_df = pd.DataFrame({"candidate_index": [0, 3, 4], "assigned_label": [0, 1, 2]})
    pos = shared_mod.resolve_candidate_positions(sparse_df, num_images=5)
    assert pos.tolist() == [0, 3, 4]

    # Out-of-range, duplicate, negative, NaN rejected
    for bad_idx, pat in [
        ([0, 5], "out-of-range"),
        ([1, 1], "duplicate"),
        ([-1, 0], "negative"),
        ([0.0, np.nan], "missing"),
    ]:
        with pytest.raises(ValueError, match=pat):
            shared_mod.resolve_candidate_positions(pd.DataFrame({"candidate_index": bad_idx}), num_images=5)

    # Mismatched CSV row count rejected by load_candidates_from_paths
    sparse_df.to_csv(csv_p, index=False)  # 3 rows vs 5 images
    with pytest.raises(ValueError, match="do not match image array length"):
        shared_mod.load_candidates_from_paths(str(img_p), str(lbl_p), str(csv_p))

    # Matching lengths succeed
    ok_df = pd.DataFrame({"candidate_index": [4, 2, 0, 3, 1], "assigned_label": [0, 1, 2, 3, 4]})
    ok_df.to_csv(csv_p, index=False)
    li, ll, ld = shared_mod.load_candidates_from_paths(str(img_p), str(lbl_p), str(csv_p))
    assert len(li) == len(ll) == len(ld) == 5
    shared_mod.load_candidates_from_paths.clear()


# ==============================================================================
# WF-M4, WF-M5, WF-L3: PAGE 5, PAGE 6, PAGE 8 RELIABILITY
# ==============================================================================
def test_page5_dynamic_classes_page6_cfg_defaults_page8_error_boundary(monkeypatch):
    p5_src = (APP_DIR / "pages" / "5_Class_Wise_Analysis.py").read_text(encoding="utf-8")
    assert "np.zeros((10, 10)" not in p5_src
    assert "Source candidate run" in p5_src

    p6_src = (APP_DIR / "pages" / "6_Model_Training_Lab.py").read_text(encoding="utf-8")
    assert 'badge_key="SINGLE_SEED_PLATFORM"' not in p6_src
    assert "cfg.vae.epochs" in p6_src and "cfg.cnn.epochs" in p6_src
    assert "cfg.sampling.synthetic_per_class" in p6_src and "cfg.filtering.confidence_threshold" in p6_src

    # Page 8 refresh error boundary catches write_registry_index failure gracefully
    import vae_aug.registry.manager as mgr_mod

    def _boom_refresh(**_kw):
        raise OSError("simulated read-only registry")

    monkeypatch.setattr(mgr_mod, "write_registry_index", _boom_refresh)
    at = AppTest.from_file(str(APP_DIR / "pages" / "8_Model_Registry.py"), default_timeout=60).run()
    for b in at.button:
        if "Refresh Registry Index" in b.label:
            b.click()
    at.run()
    assert len(at.exception) == 0
    md_text = "\n".join(str(m.value) for m in at.markdown)
    assert "Registry Refresh Failed" in md_text
    assert "simulated read-only registry" in md_text
