"""Phase 3.3 integration tests: Page 6 workflow, Page 2 run selection, dynamic latent dims, CLI --run-id, Page 8 polish."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from artifact_utils import (
    CORRECTED_VAE_FILES,
    LEGACY_VAE_FILES,
    format_missing_reason,
    missing_baseline_manifest_files,
    requires_artifacts,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
_MISSING_BASELINE = missing_baseline_manifest_files(REPO_ROOT)
APP_DIR = REPO_ROOT / "app"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))


def _load_cli_module():
    spec = importlib.util.spec_from_file_location("vae_aug_cli_test", REPO_ROOT / "scripts" / "cli.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_page6_apptest():
    return AppTest.from_file(str(APP_DIR / "pages" / "6_Model_Training_Lab.py"), default_timeout=60)


def _submit_page6_form(at: AppTest, seeds_value: str, confirm: bool = True):
    at.text_input[1].set_value(seeds_value)
    for cb in at.checkbox:
        if "I confirm this run writes only" in cb.label:
            cb.set_value(confirm)
    at.button[0].click()
    at.run()
    return at


# --- Page 6: Model Training Lab Reliability ---
@pytest.mark.parametrize("bad_seeds,expected_msg", [
    ("", "at least one integer"),
    ("   ,  ", "at least one integer"),
    ("42, abc", "Invalid seed"),
    ("42, 42", "Duplicate seeds"),
])
def test_page6_rejects_invalid_and_duplicate_seeds(bad_seeds: str, expected_msg: str):
    at = _make_page6_apptest().run()
    _submit_page6_form(at, seeds_value=bad_seeds, confirm=True)
    assert len(at.exception) == 0
    md_all = "\n".join(str(m.value) for m in at.markdown)
    assert expected_msg in md_all
    assert at.session_state["last_training_error"]["status"] == "INVALID_INPUT"


def test_page6_training_exception_shows_failed_and_resets_guard(monkeypatch):
    import vae_aug.pipelines.runner as runner_mod

    def _boom(**_kwargs):
        raise RuntimeError("simulated training crash")

    monkeypatch.setattr(runner_mod, "run_controlled_experiment", _boom)

    at = _make_page6_apptest().run()
    _submit_page6_form(at, seeds_value="42", confirm=True)
    assert len(at.exception) == 0
    md_all = "\n".join(str(m.value) for m in at.markdown)
    assert "Status: FAILED" in md_all
    assert "simulated training crash" in md_all
    assert at.session_state["training_in_progress"] is False
    assert at.session_state["last_training_error"]["status"] == "FAILED"
    assert "last_training_result" not in at.session_state


def test_page6_mocked_success_and_index_warning(monkeypatch, tmp_path: Path):
    import vae_aug.pipelines.runner as runner_mod
    import vae_aug.registry.manager as mgr_mod

    def _fake_run(**_kwargs):
        return {
            "run_dir": tmp_path / "mock_run",
            "manifest": {"status": "COMPLETED", "run_id": "mock_run"},
            "summary_df": pd.DataFrame([{"Variant": "A", "Mean Test Accuracy (%)": 98.5}]),
        }

    def _fake_index_fail():
        raise OSError("simulated index error")

    monkeypatch.setattr(runner_mod, "run_controlled_experiment", _fake_run)
    monkeypatch.setattr(mgr_mod, "write_registry_index", _fake_index_fail)

    at = _make_page6_apptest().run()
    _submit_page6_form(at, seeds_value="7, 11", confirm=True)
    assert len(at.exception) == 0
    md_all = "\n".join(str(m.value) for m in at.markdown)
    assert "Status: COMPLETED" in md_all
    assert "Registry Index Warning" in md_all
    assert at.session_state["training_in_progress"] is False
    assert at.session_state["last_training_result"]["status"] == "COMPLETED"


# --- Page 2: Registry Integration & Dynamic Latent Dim ---
@requires_artifacts(*CORRECTED_VAE_FILES, *LEGACY_VAE_FILES)
def test_page2_run_selection_and_archived_warning():
    at = AppTest.from_file(str(APP_DIR / "pages" / "2_Latent_Space_Explorer.py"), default_timeout=90).run()
    assert len(at.exception) == 0
    assert len(at.selectbox) >= 2  # run selector + projection method

    run_sb = at.selectbox[0]
    assert any("corrected_v2_seed42" in opt for opt in run_sb.options)
    md_corr = "\n".join(str(m.value) for m in at.markdown)
    assert "16D" in md_corr
    assert "corrected_v2_seed42" in md_corr

    # Switch to legacy_v1_archived (should warn about missing split metadata / confounded run)
    legacy_opt = next((opt for opt in run_sb.options if "legacy_v1_archived" in opt), None)
    assert legacy_opt is not None
    run_sb.select(legacy_opt)
    at.run()
    assert len(at.exception) == 0
    md_leg = "\n".join(str(m.value) for m in at.markdown)
    assert "Legacy Confounded Run" in md_leg or "LEGACY_CONFOUNDED" in md_leg


# --- Dynamic Latent Dimensions Across Frontend ---
def test_no_hardcoded_16d_traversal_or_prior_in_frontend():
    shared = (APP_DIR / "components" / "shared.py").read_text(encoding="utf-8")
    p1 = (APP_DIR / "pages" / "1_VAE_Studio.py").read_text(encoding="utf-8")
    p2 = (APP_DIR / "pages" / "2_Latent_Space_Explorer.py").read_text(encoding="utf-8")
    p3 = (APP_DIR / "pages" / "3_Synthetic_Generator.py").read_text(encoding="utf-8")

    assert "infer_latent_dim" in shared
    assert ("infer_latent_dim" in p1) or ("verify_and_load_run_vae" in p1)
    assert 'st.slider("Latent dimension (z_i)", 0, 15, 0)' not in p1
    assert "16D" not in p1

    assert "16D" not in p2
    assert "get_run_latent_encodings" in p2

    assert ("infer_latent_dim" in p3) or ("verify_and_load_run_vae" in p3)
    assert "latent_dim=16" not in p3


def test_dynamic_latent_dim_with_8d_model():
    from vae_aug.generation.sampler import infer_latent_dim, sample_from_prior
    from vae_aug.models.vae import build_vae

    _, enc8, dec8 = build_vae(latent_dim=8)
    ld = infer_latent_dim(dec8)
    assert ld == 8
    imgs, z = sample_from_prior(dec8, num_samples=2, latent_dim=ld, seed=5)
    assert imgs.shape == (2, 28, 28, 1) and z.shape == (2, 8)
    assert enc8 is not None


# --- Session-State Invalidation ---
def test_invalidate_run_state_clears_on_run_change(monkeypatch):
    import components.shared as shared_mod

    fake_state = {"tracker": "run_a", "gen_imgs": "old", "keep_me": "stay"}
    monkeypatch.setattr(shared_mod, "st", SimpleNamespace(session_state=fake_state))

    # Same run_id -> preserved
    assert shared_mod.invalidate_run_state("run_a", "tracker", ["gen_imgs"]) is False
    assert fake_state["gen_imgs"] == "old"

    # Different run_id -> cleared
    assert shared_mod.invalidate_run_state("run_b", "tracker", ["gen_imgs"]) is True
    assert "gen_imgs" not in fake_state
    assert fake_state["keep_me"] == "stay"
    assert fake_state["tracker"] == "run_b"


# --- CLI --run-id Validation & Discovered Runs ---
def test_cli_run_id_validation_and_discovered_run(tmp_path: Path, capsys):
    cli = _load_cli_module()
    reg_dir = tmp_path / "registry"
    reg_dir.mkdir()
    (reg_dir / "index.json").write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "runs": [
                    {
                        "run_id": "arch_1",
                        "display_name": "Archived One",
                        "read_only": True,
                        "integrity_badge": "CORRECTED_SINGLE_SEED",
                        "seed": 42,
                        "config": {"split_configuration": {"real_val_samples": 6000, "stratified": True}},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    disc_dir = tmp_path / "runs" / "exp_disc"
    disc_dir.mkdir(parents=True)
    (disc_dir / "manifest.json").write_text(
        json.dumps(
            {
                "run_id": "exp_disc_01",
                "display_name": "Discovered Completed Run",
                "status": "COMPLETED",
                "read_only": False,
                "integrity_badge": "SINGLE_SEED_PLATFORM",
                "seed": 99,
                "split_metadata": {"random_seed": 99, "val_count": 2000, "stratified": True},
                "models": [],
                "data_files": {},
            }
        ),
        encoding="utf-8",
    )

    # Empty run-id rejected
    with pytest.raises(ValueError, match="non-empty"):
        cli.resolve_cli_run("   ", repo_root=tmp_path)

    # Unknown run-id returns exit code 2 with helpful message
    rc_bad = cli.main(["inspect", "--run-id", "does_not_exist"], repo_root=tmp_path)
    err = capsys.readouterr().err
    assert rc_bad == 2
    assert "Unknown run_id" in err
    assert "exp_disc_01" in err

    # Discovered completed run works
    rc_ok = cli.main(["inspect", "--run-id", "exp_disc_01"], repo_root=tmp_path)
    out = capsys.readouterr().out
    assert rc_ok == 0
    parsed = json.loads(out)
    assert parsed["run_id"] == "exp_disc_01"
    assert parsed["split_config"]["seed"] == 99
    assert parsed["split_config"]["val_size"] == 2000

    # List command prints both archived and discovered runs
    rc_list = cli.main(["list"], repo_root=tmp_path)
    list_out = capsys.readouterr().out
    assert rc_list == 0
    assert "arch_1" in list_out and "exp_disc_01" in list_out


# --- Page 8: Registry UI Polish (No Literal Backticks in HTML Callout) ---
@pytest.mark.skipif(
    bool(_MISSING_BASELINE),
    reason=format_missing_reason(_MISSING_BASELINE, label="baseline manifest artifact(s)"),
)
def test_page8_renders_html_code_tags_without_literal_backticks():
    at = AppTest.from_file(str(APP_DIR / "pages" / "8_Model_Registry.py"), default_timeout=60).run()
    for b in at.button:
        if "Verify Frozen Baseline" in b.label:
            b.click()
    at.run()
    assert len(at.exception) == 0
    callout_mds = [str(m.value) for m in at.markdown if "Research Integrity Verified" in str(m.value)]
    assert len(callout_mds) == 1
    html_block = callout_mds[0]
    assert "Approved modifications: .gitignore, README.md." in html_block
    assert "`.gitignore`" not in html_block
    assert "`README.md`" not in html_block
    assert "&lt;code&gt;" not in html_block
