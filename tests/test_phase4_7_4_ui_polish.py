"""Phase 4.7.4 regression tests: disabled primary buttons, integer/McNemar formatting, integer epoch ticks, Registry metric labels, typography balance, and accessible checkbox label."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

REPO_ROOT = Path(__file__).resolve().parents[1]
APP_DIR = REPO_ROOT / "app"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from components.theme import _GLOBAL_CSS  # noqa: E402
from vae_aug.visualization.plotly_charts import make_training_curves_chart  # noqa: E402


def test_disabled_primary_button_css_and_balanced_subtitles():
    assert 'button[kind="primary"]:not(:disabled):hover' in _GLOBAL_CSS
    assert 'button[kind="primary"]:disabled' in _GLOBAL_CSS
    assert 'stFormSubmitButton > button[kind="primary"]:disabled' in _GLOBAL_CSS
    assert 'stFormSubmitButton > button[kind="primaryFormSubmit"]:disabled' in _GLOBAL_CSS
    assert "box-shadow: none !important" in _GLOBAL_CSS
    assert "cursor: not-allowed !important" in _GLOBAL_CSS
    assert "opacity: 0.65 !important" in _GLOBAL_CSS
    assert "text-wrap: balance" in _GLOBAL_CSS
    assert "height: 100%" in _GLOBAL_CSS.split('div[data-testid="stMetric"]', 1)[1].split("}", 1)[0]
    assert "@media (max-width: 1400px)" in _GLOBAL_CSS
    assert "font-size: 1.55rem !important" in _GLOBAL_CSS
    assert "@media (max-width: 1359px)" in _GLOBAL_CSS
    assert "grid-template-columns: repeat(2, minmax(0, 1fr)) !important" in _GLOBAL_CSS
    assert "vl-ws-card" in (APP_DIR / "Home.py").read_text(encoding="utf-8")


def test_page5_worst_class_integer_and_confidence_precision():
    p5_src = (APP_DIR / "pages" / "5_Class_Wise_Analysis.py").read_text(encoding="utf-8")
    assert "mean conf {worst['mean_assigned_confidence']:.4f}" in p5_src

    ns: dict = {"pd": pd}
    chunk = p5_src.split("def _style_worst_class_df", 1)[1].split("\n\ninit_page", 1)[0]
    exec("def _style_worst_class_df" + chunk, ns)

    pc = pd.DataFrame(
        [
            {
                "digit": 8.0,
                "candidates": 500.0,
                "accepted": 337.0,
                "rejected": 163.0,
                "retention_rate_pct": 67.4,
                "mean_assigned_confidence": 0.72821,
            }
        ]
    )
    orig = pc.copy()
    html = ns["_style_worst_class_df"](pc).to_html()
    assert ">8<" in html
    assert ">500<" in html
    assert ">337<" in html
    assert ">163<" in html
    assert "67.4" in html
    assert "0.7282" in html
    assert ".000000" not in html
    pd.testing.assert_frame_equal(pc, orig)


def test_training_curves_use_integer_epoch_ticks():
    histories = {
        "Variant A": {
            "accuracy": [0.95, 0.98, 0.99],
            "val_accuracy": [0.96, 0.985, 0.991],
        }
    }
    fig = make_training_curves_chart(histories, metric="accuracy")
    assert fig.layout.xaxis.dtick == 1
    assert fig.layout.xaxis.tickformat == "d"
    assert list(fig.data[0].x) == [1, 2, 3]


def test_page7_mcnemar_formatter_preserves_raw_values():
    p7_src = (APP_DIR / "pages" / "7_Experiment_Comparison.py").read_text(encoding="utf-8")
    ns: dict = {"pd": pd}
    chunk = p7_src.split("def _style_mcnemar_df", 1)[1].split("\n\ninit_page", 1)[0]
    exec("def _style_mcnemar_df" + chunk, ns)

    df = pd.DataFrame(
        [
            {
                "Comparison": "B vs A",
                "Accuracy Delta (pp)": -0.1,
                "Macro F1 Delta (pp)": -0.03,
                "McNemar Statistic": 41.0,
                "Raw p-value": 0.82842,
                "Holm Adjusted p-value": 1.0,
                "Significant (alpha=0.05)": "No",
            }
        ]
    )
    orig = df.copy()
    html = ns["_style_mcnemar_df"](df).to_html()
    assert "-0.10" in html
    assert "-0.03" in html
    assert "41.0" in html
    assert "0.82842" in html
    assert "1.00000" in html
    pd.testing.assert_frame_equal(df, orig)


def test_page6_checkbox_label_has_no_backticks_and_remains_disabled(monkeypatch):
    monkeypatch.setenv("VAE_LAB_ENV", "production")
    monkeypatch.setenv("ENABLE_TRAINING", "false")
    at = AppTest.from_file(str(APP_DIR / "pages" / "6_Model_Training_Lab.py"), default_timeout=60).run()
    assert len(at.exception) == 0
    cb = next(c for c in at.checkbox if "I confirm this run writes only" in c.label)
    assert "`" not in cb.label
    assert "runs/" in cb.label and "outputs/" in cb.label
    assert cb.disabled is True


def test_page8_concise_mode_label_and_feature_table(monkeypatch):
    monkeypatch.setenv("VAE_LAB_ENV", "production")
    monkeypatch.setenv("ENABLE_TRAINING", "false")
    at = AppTest.from_file(str(APP_DIR / "pages" / "8_Model_Registry.py"), default_timeout=60).run()
    assert len(at.exception) == 0
    mode_metric = next(m for m in at.metric if m.label == "Mode")
    assert mode_metric.value == "Read-Only"
    refresh_btn = next(b for b in at.button if b.label == "Refresh Registry Index")
    assert refresh_btn.disabled is True
    p8_src = (APP_DIR / "pages" / "8_Model_Registry.py").read_text(encoding="utf-8")
    assert '"Reason": st.column_config.TextColumn("Reason", width="large")' in p8_src


def test_home_and_page2_compact_kpi_and_card_copy():
    home_src = (APP_DIR / "Home.py").read_text(encoding="utf-8")
    assert "Threshold simulator, imbalance curves, FID & memorization." in home_src

    p2_src = (APP_DIR / "pages" / "2_Latent_Space_Explorer.py").read_text(encoding="utf-8")
    assert '"delta": f"{len(selected_digits)} / 10 classes", "sub": split_note' in p2_src

    p7_src = (APP_DIR / "pages" / "7_Experiment_Comparison.py").read_text(encoding="utf-8")
    assert '"delta": "MNIST 10k test", "sub": run.get("split", "")' in p7_src
