"""Page 7: Interactive Experiment Comparison & Statistical Hypothesis Testing (Single- & Multi-Seed)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from components.shared import init_page, render_run_selector
from components.theme import render_callout, render_kpi_row, render_page_header, render_section_header
from vae_aug.visualization.plotly_charts import (
    make_accuracy_bar_chart,
    make_confusion_matrix_heatmap,
    make_training_curves_chart,
)

init_page("Experiment Comparison", page_icon="📈")

run = render_run_selector(
    label="Select Experiment Run",
    key="comparison_run",
    preferred_run_id="exp_b_5way_seed42",
)
if run is None:
    render_callout("No runs indexed in the registry.", tone="warning")
    st.stop()

render_page_header(
    title="Experiment Comparison",
    subtitle="Side-by-side accuracy benchmarks, learning curves, confusion matrices, and exact paired hypothesis tests.",
    eyebrow=f"BENCHMARKING & STATISTICS · {run['run_id']}",
    badge_key=run.get("integrity_badge"),
)

if run.get("integrity_badge") == "LEGACY_CONFOUNDED":
    render_callout(
        "This archived run has confirmed validation-set contamination (~77% synthetic tail slice), VAE→validation leakage, and +4,500 extra real training images for the augmented CNN. Do NOT use it for scientific conclusions.",
        tone="danger",
        title="CONFOUNDED / ARCHIVED RUN",
    )
else:
    render_callout(run.get("integrity_note", ""), tone="info", title="Methodology Notes")

if run.get("summary_rows"):
    df_sum = pd.DataFrame(run["summary_rows"])
    acc_col = next((c for c in ["Test Accuracy (%)", "Mean Test Accuracy (%)"] if c in df_sum.columns), None)
    lbl_col = next((c for c in ["Description", "Variant", "Model"] if c in df_sum.columns), None)

    if acc_col and lbl_col:
        best_idx = int(df_sum[acc_col].astype(float).idxmax())
        base_val = float(df_sum[acc_col].iloc[0])
        best_val = float(df_sum[acc_col].iloc[best_idx])
        best_lbl = str(df_sum[lbl_col].iloc[best_idx])
        delta = best_val - base_val
        render_kpi_row([
            {"label": "Baseline / First Row", "value": f"{base_val:.2f}%", "delta": str(df_sum[lbl_col].iloc[0])},
            {"label": "Top Variant", "value": f"{best_val:.2f}%", "delta": best_lbl, "tone": "good"},
            {"label": "Max Delta vs First", "value": f"{delta:+.2f} pp", "delta": "Check Holm p-value below", "tone": "good" if delta > 0 else "warn"},
            {"label": "Compared Models", "value": str(len(df_sum)), "delta": run.get("split", "MNIST 10k test")},
        ])

    render_section_header("Summary Metrics Table", "Exact recorded evaluation metrics from registered experiment summaries")
    st.dataframe(df_sum, width="stretch", hide_index=True)

    if acc_col and lbl_col:
        err_col = "Std Test Accuracy (%)" if "Std Test Accuracy (%)" in df_sum.columns else None
        errs = df_sum[err_col].tolist() if err_col else None
        with st.container(border=True):
            st.plotly_chart(
                make_accuracy_bar_chart(df_sum[lbl_col].astype(str).tolist(), df_sum[acc_col].astype(float).tolist(), title=f"Accuracy — {run['display_name']}", error_bars=errs),
                width="stretch",
            )

# Multi-seed paired summary (when present)
if run.get("multiseed_paired_tests"):
    render_section_header("Multi-Seed Paired Wilcoxon Tests", "Matched-seed non-parametric comparison against Variant A")
    ms_rows = [{"Comparison": k, **v} for k, v in run["multiseed_paired_tests"].items()]
    st.dataframe(pd.DataFrame(ms_rows), width="stretch", hide_index=True)

# Optional per-seed inspection for new schema v1.1 runs
per_seed = run.get("per_seed_results", {})
selected_seed_entry = None
if per_seed:
    seed_keys = sorted(per_seed.keys(), key=lambda x: int(x) if str(x).isdigit() else x)
    st.sidebar.markdown("---")
    chosen_seed = st.sidebar.selectbox("Inspect Seed", seed_keys, index=len(seed_keys) - 1, key="cmp_seed_selector")
    selected_seed_entry = per_seed[chosen_seed]
    st.caption(f"Inspecting seed `{chosen_seed}` artifacts ({len(selected_seed_entry.get('artifact_paths', {}).get('models', {}))} models stored separately).")

active_histories = (selected_seed_entry or {}).get("histories") or run.get("histories")
if active_histories:
    render_section_header("Training & Validation Curves", "Solid lines: training  ·  Dashed lines: held-out real validation")
    metric = st.radio("Curve Metric", ["accuracy", "loss"], horizontal=True)
    hist_clean = {k: v for k, v in active_histories.items() if k != "vae" and v}
    if hist_clean:
        with st.container(border=True):
            st.plotly_chart(make_training_curves_chart(hist_clean, metric=metric), width="stretch")

active_mcnemar = (selected_seed_entry or {}).get("mcnemar_rows") or run.get("mcnemar_rows")
if active_mcnemar:
    render_section_header("Statistical Significance (McNemar Exact + Holm-Bonferroni)", "Family-wise error rate control across paired comparisons at α = 0.05")
    st.dataframe(pd.DataFrame(active_mcnemar), width="stretch", hide_index=True)
elif run.get("detailed_metrics", {}).get("mcnemar_result"):
    render_section_header("Statistical Significance (McNemar Exact Test)", "Two-sided exact paired test on identical 10,000 MNIST test images")
    m = run["detailed_metrics"]["mcnemar_result"]
    render_kpi_row([
        {"label": "Test Statistic", "value": f"{m['statistic']:.1f}", "delta": m.get("engine", "exact")},
        {"label": "p-value", "value": f"{m['pvalue']:.5f}", "delta": f"α = {m.get('alpha', 0.05)}"},
        {"label": "Significant?", "value": "Yes" if m["is_significant"] else "No", "delta": "Statistically significant" if m["is_significant"] else "Not significant", "tone": "good" if m["is_significant"] else "warn"},
    ])
    with st.expander("Full McNemar Contingency Table JSON"):
        st.json(m)

active_metrics_by_var = (selected_seed_entry or {}).get("metrics") or run.get("detailed_metrics", {}).get("metrics_by_variant")
if active_metrics_by_var:
    render_section_header("Test Confusion Matrices", "Inspect class-level errors for any variant")
    ctrl_l, ctrl_r = st.columns([2, 1])
    vk = ctrl_l.selectbox("Variant", list(active_metrics_by_var.keys()))
    norm = ctrl_r.toggle("Normalize rows (%)", value=False, key="cmp_norm")
    cm = np.array(active_metrics_by_var[vk]["confusion_matrix"])
    with st.container(border=True):
        st.plotly_chart(make_confusion_matrix_heatmap(cm, title=f"Confusion Matrix — Variant {vk}", normalize=norm), width="stretch")

if run.get("data_files"):
    with st.expander("Registered Data Artifacts (`data_files`)"):
        st.json(run["data_files"])
