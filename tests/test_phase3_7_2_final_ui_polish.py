"""Phase 3.7.2 regression tests: Page 4 Plotly hex colors & Page 7 summary precision."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from vae_aug.visualization.plotly_charts import (
    _interpolate_hex_colors,
    make_per_class_retention_chart,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
APP_DIR = REPO_ROOT / "app"
HEX_RE = re.compile(r"^#[0-9a-f]{6}$")


def test_interpolate_hex_colors_mid_pos_and_edge_cases():
    # Exact rose -> violet (0.45) -> emerald anchor colors
    assert _interpolate_hex_colors(
        [0.0, 45.0, 100.0],
        low_rgb=(251, 113, 133),
        mid_rgb=(139, 92, 246),
        high_rgb=(52, 211, 153),
        mid_pos=0.45,
    ) == ["#fb7185", "#8b5cf6", "#34d399"]

    # Default mid_pos=0.5 preserved for Page 2 KL chart callers
    kl_colors = _interpolate_hex_colors([0.0, 0.5, 1.0])
    assert kl_colors[1] == "#8b5cf6"
    assert all(HEX_RE.match(c) for c in kl_colors)

    # Constant, all-NaN, and empty inputs produce valid #RRGGBB outputs without warnings
    assert _interpolate_hex_colors([]) == []
    assert _interpolate_hex_colors([50.0, 50.0]) == ["#8b5cf6", "#8b5cf6"]
    assert _interpolate_hex_colors([float("nan"), float("nan")]) == ["#8b5cf6", "#8b5cf6"]


def test_retention_chart_uses_valid_hex_colors_and_preserves_gradient():
    stats = {
        str(d): {"digit": d, "retention_rate_pct": rate}
        for d, rate in zip(range(10), [50.0, 62.5, 72.5, 77.5, 81.2, 85.0, 88.8, 92.5, 95.0, 100.0])
    }
    fig = make_per_class_retention_chart(stats)
    trace = fig.data[0]
    bar_colors = list(trace.marker.color)

    assert len(bar_colors) == 10
    assert all(isinstance(c, str) and HEX_RE.match(c) for c in bar_colors)
    # Preserves rose -> violet -> emerald gradient endpoints and avoids numeric coloraxis
    assert bar_colors[0] == "#fb7185"
    assert bar_colors[-1] == "#34d399"
    assert "coloraxis" not in fig.to_plotly_json()["layout"]
    assert "coloraxis" not in trace.to_plotly_json().get("marker", {})

    # Underlying retention rates and axis styling remain exact
    expected_y = [stats[str(d)]["retention_rate_pct"] for d in range(10)]
    np.testing.assert_allclose(list(trace.y), expected_y, rtol=0, atol=1e-12)
    assert list(trace.text) == [f"{v:.1f}%" for v in expected_y]
    assert list(trace.x) == [str(d) for d in range(10)]
    assert fig.layout.xaxis.type == "category"
    assert fig.layout.yaxis.automargin is True
    assert fig.layout.yaxis.title.standoff >= 8
    assert fig.layout.margin.l >= 68


def test_page7_formatter_standardizes_pct_display_and_preserves_raw_values():
    page7_src = (APP_DIR / "pages" / "7_Experiment_Comparison.py").read_text(encoding="utf-8")
    assert '"{:.2f}"' in page7_src
    assert "df_sum.style.format(pct_fmt)" in page7_src
    assert "if \"(%)\" in str(col) and pd.api.types.is_numeric_dtype(df_sum[col])" in page7_src

    index = json.loads((REPO_ROOT / "registry" / "index.json").read_text(encoding="utf-8"))
    for run in index["runs"]:
        rows = run.get("summary_rows")
        if not rows:
            continue
        df_sum = pd.DataFrame(rows)
        raw_snapshot = df_sum.copy(deep=True)
        pct_fmt = {
            col: "{:.2f}"
            for col in df_sum.columns
            if "(%)" in str(col) and pd.api.types.is_numeric_dtype(df_sum[col])
        }
        assert len(pct_fmt) >= 1
        styler = df_sum.style.format(pct_fmt)
        html = styler.to_html()

        # Underlying DataFrame values remain bit-for-bit identical
        pd.testing.assert_frame_equal(df_sum, raw_snapshot)
        pd.testing.assert_frame_equal(styler.data, raw_snapshot)

        # Every formatted percentage cell renders with exactly 2 decimal places
        for col in pct_fmt:
            for val in df_sum[col].tolist():
                assert f"{val:.2f}" in html


@pytest.mark.parametrize("run_id", ["legacy_v1_archived", "corrected_v2_seed42", "exp_a_filtered_seed42", "exp_b_5way_seed42"])
def test_page7_apptest_renders_cleanly_for_all_runs(run_id: str):
    at = AppTest.from_file(str(APP_DIR / "pages" / "7_Experiment_Comparison.py"), default_timeout=60).run()
    assert len(at.exception) == 0
    target_opt = next(opt for opt in at.sidebar.selectbox[0].options if run_id in opt)
    at.sidebar.selectbox[0].select(target_opt)
    at.run()
    assert len(at.exception) == 0
    assert len(at.dataframe) >= 1
    df_shown = at.dataframe[0].value
    pct_cols = [c for c in df_shown.columns if "(%)" in str(c)]
    assert len(pct_cols) >= 1
    # Verify raw numeric precision in the backing dataframe is preserved
    index = json.loads((REPO_ROOT / "registry" / "index.json").read_text(encoding="utf-8"))
    raw_row = next(r for r in index["runs"] if r["run_id"] == run_id)["summary_rows"][0]
    for col in pct_cols:
        assert float(df_shown[col].iloc[0]) == pytest.approx(float(raw_row[col]), abs=1e-12)
