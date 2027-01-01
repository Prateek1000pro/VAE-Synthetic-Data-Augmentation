"""Phase 3.7.1 regression tests for all 11 live-browser QA findings (UX-H1, UX-M1..M5, UX-L1..L5)."""

from __future__ import annotations

import re
import sys
from pathlib import Path
import pytest
from streamlit.testing.v1 import AppTest

from artifact_utils import (
    CORRECTED_VAE_FILES,
    EXP_A_CANDIDATE_FILES,
    LEGACY_VAE_FILES,
    requires_artifacts,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
APP_DIR = REPO_ROOT / "app"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from components.theme import _GLOBAL_CSS, _escape_preserving_math_symbols
from vae_aug.visualization.plotly_charts import (
    _interpolate_hex_colors,
    make_kl_per_dim_chart,
    make_per_class_retention_chart,
)


# --- UX-H1: Vertical equal-height KPI structure & balanced responsive grids ---
def test_kpi_css_vertical_layout_and_balanced_grids():
    assert "vl-kpi-grid--n3" in _GLOBAL_CSS
    assert "vl-kpi-grid--n4" in _GLOBAL_CSS
    assert "vl-kpi-grid--n5" in _GLOBAL_CSS
    assert "grid-column: span 2" in _GLOBAL_CSS
    assert "grid-column: span 3" in _GLOBAL_CSS
    assert "flex-direction: column" in _GLOBAL_CSS
    assert "min-width: 0" in _GLOBAL_CSS
    assert "height: 100%" in _GLOBAL_CSS
    # No horizontal clipping on badge delta pills
    delta_block = _GLOBAL_CSS.split(".vl-kpi-delta {", 1)[1].split("}", 1)[0]
    assert "white-space: normal" in delta_block
    assert "white-space: nowrap" not in delta_block


# --- UX-M1: Page 2 run-scoped Projection Method selector stays in sync ---
@requires_artifacts(*CORRECTED_VAE_FILES, *LEGACY_VAE_FILES)
def test_page2_projection_selector_resets_on_run_switch():
    at = AppTest.from_file(str(APP_DIR / "pages" / "2_Latent_Space_Explorer.py"), default_timeout=90).run()
    assert len(at.exception) == 0

    run_sb = at.selectbox[0]
    method_sb = at.selectbox[1]
    assert method_sb.value == "PCA"

    # Switch to UMAP on corrected_v2_seed42
    method_sb.select("UMAP")
    at.run()
    assert len(at.exception) == 0
    assert at.selectbox[1].value == "UMAP"

    # Switch run to legacy_v1_archived -> BOTH chart AND selectbox reset to PCA
    legacy_opt = next(opt for opt in run_sb.options if "legacy_v1_archived" in opt)
    at.selectbox[0].select(legacy_opt)
    at.run()
    assert len(at.exception) == 0
    assert at.selectbox[1].value == "PCA"
    md_text = "\n".join(str(m.value) for m in at.markdown)
    assert "Method: PCA" in md_text


# --- UX-M2: Plotly KL bar chart uses valid #RRGGBB hex colors (no numeric values) ---
def test_kl_chart_uses_valid_hex_colors_no_numeric_specifiers():
    vals = [0.01, 0.25, 0.80, 1.41, 2.30]
    colors = _interpolate_hex_colors(vals)
    assert len(colors) == len(vals)
    assert all(isinstance(c, str) and re.fullmatch(r"#[0-9a-f]{6}", c) for c in colors)
    assert colors[0] != colors[-1]

    fig = make_kl_per_dim_chart(vals)
    bar_colors = list(fig.data[0].marker.color)
    assert len(bar_colors) == len(vals)
    assert all(isinstance(c, str) and re.fullmatch(r"#[0-9a-f]{6}", c) for c in bar_colors)
    assert list(fig.data[0].y) == vals


# --- UX-M3 & UX-L1: Page 5 Tab 3 has no literal backticks & no duplicate sidebar header ---
def test_page5_source_has_no_duplicate_header_or_backticks():
    p5_src = (APP_DIR / "pages" / "5_Class_Wise_Analysis.py").read_text(encoding="utf-8")
    assert "show_context_header=False" in p5_src
    assert "`{cand_id}`" not in p5_src.split("render_callout(", 1)[1].split(")", 1)[0]


@requires_artifacts(*EXP_A_CANDIDATE_FILES)
def test_page5_no_literal_backticks_and_single_workspace_context():
    p5_src = (APP_DIR / "pages" / "5_Class_Wise_Analysis.py").read_text(encoding="utf-8")
    assert "show_context_header=False" in p5_src
    assert "`{cand_id}`" not in p5_src.split("render_callout(", 1)[1].split(")", 1)[0]

    at = AppTest.from_file(str(APP_DIR / "pages" / "5_Class_Wise_Analysis.py"), default_timeout=60).run()
    assert len(at.exception) == 0
    sidebar_md = "\n".join(str(m.value) for m in at.sidebar.markdown)
    assert sidebar_md.count("Workspace Context") == 1
    callout_mds = [str(m.value) for m in at.markdown if "Candidate Source Run" in str(m.value)]
    assert len(callout_mds) == 1
    assert "`exp_a_filtered_seed42`" not in callout_mds[0]
    assert "exp_a_filtered_seed42" in callout_mds[0]


# --- UX-M4: Lowercase Greek sigma preserved inside uppercase KPI labels ---
def test_greek_sigma_preserved_from_uppercase_css():
    rendered = _escape_preserving_math_symbols("Perturbation Stddev (σ)")
    assert '<span class="vl-sym">σ</span>' in rendered
    assert "Σ" not in rendered
    assert ".vl-sym" in _GLOBAL_CSS
    assert "text-transform: none !important" in _GLOBAL_CSS


# --- UX-M5 & UX-L3: Home pill nowrap, shortened chart title, decorative orb, rounded display ---
def test_home_responsive_title_pill_orb_and_precision():
    pill_block = _GLOBAL_CSS.split(".vl-mono-pill {", 1)[1].split("}", 1)[0]
    assert "white-space: nowrap" in pill_block
    home_src = (APP_DIR / "Home.py").read_text(encoding="utf-8")
    assert 'title="VAE Optimization Dynamics"' in home_src
    assert "Local Read-Only Monitor" in home_src
    assert "{:.2f}" in home_src


# --- UX-L2: Page 7 legacy_v1_archived does not show 'Check Holm p' ---
def test_page7_legacy_run_shows_contextual_delta_label():
    at = AppTest.from_file(str(APP_DIR / "pages" / "7_Experiment_Comparison.py"), default_timeout=60).run()
    assert len(at.exception) == 0
    legacy_opt = next(opt for opt in at.sidebar.selectbox[0].options if "legacy_v1_archived" in opt)
    at.sidebar.selectbox[0].select(legacy_opt)
    at.run()
    assert len(at.exception) == 0
    md_text = "\n".join(str(m.value) for m in at.markdown)
    assert "Confounded legacy run" in md_text
    assert "Check Holm p" not in md_text


# --- UX-L4: Retention chart Y-axis uses automargin & standoff ---
def test_retention_chart_yaxis_automargin_and_standoff():
    stats = {
        str(d): {"digit": d, "retention_rate_pct": 70.0 + d * 2.0}
        for d in range(10)
    }
    fig = make_per_class_retention_chart(stats)
    assert fig.layout.yaxis.automargin is True
    assert fig.layout.yaxis.title.standoff >= 8
    assert fig.layout.margin.l >= 68


# --- UX-L5: Page 2 clarifies variance vs KL divergence nats ---
def test_page2_clarifies_variance_vs_kl_nats():
    p2_src = (APP_DIR / "pages" / "2_Latent_Space_Explorer.py").read_text(encoding="utf-8")
    assert "posterior mean variance > 0.01" in p2_src
    assert "mean KL divergence (nats" in p2_src
