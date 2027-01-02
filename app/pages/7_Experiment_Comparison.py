"""Page 7: Interactive Experiment Comparison & Statistical Hypothesis Testing (Single- & Multi-Seed)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from components.shared import init_page, invalidate_run_state, render_run_selector
from components.theme import render_callout, render_kpi_row, render_page_header, render_section_header
from vae_aug.visualization.plotly_charts import (
    make_accuracy_bar_chart,
    make_confusion_matrix_heatmap,
    make_training_curves_chart,
)

def _style_multiseed_df(df: pd.DataFrame):
    """Display-only formatting for multi-seed paired test table (raw values preserved)."""
    fmt_map = {
        "mean_delta": "{:+.4f}",
        "std_delta": "{:.4f}",
        "raw_p_value": "{:.5f}",
        "adjusted_p_value": "{:.5f}",
        "first_holm_threshold": "{:.5f}",
        "min_achievable_pvalue": "{:.5f}",
    }
    active_fmt = {
        col: spec
        for col, spec in fmt_map.items()
        if col in df.columns and pd.api.types.is_numeric_dtype(df[col])
    }
    return df.style.format(active_fmt, na_rep="—") if active_fmt else df


def _style_mcnemar_df(df: pd.DataFrame):
    """Display-only formatting for McNemar/Holm statistics table (raw values preserved)."""
    fmt_map = {
        "Accuracy Delta (pp)": "{:+.2f}",
        "Macro F1 Delta (pp)": "{:+.2f}",
        "McNemar Statistic": "{:.1f}",
        "Raw p-value": "{:.5f}",
        "Holm Adjusted p-value": "{:.5f}",
    }
    active_fmt = {
        col: spec
        for col, spec in fmt_map.items()
        if col in df.columns and pd.api.types.is_numeric_dtype(df[col])
    }
    return df.style.format(active_fmt, na_rep="—") if active_fmt else df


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

def _resolve_effective_alpha(run_obj: dict) -> float:
    cfg_alpha = ((run_obj.get("config") or {}).get("statistics") or {}).get("significance_alpha")
    if isinstance(cfg_alpha, (int, float)) and 0.0 < float(cfg_alpha) < 1.0:
        return float(cfg_alpha)
    mcn_alpha = ((run_obj.get("detailed_metrics") or {}).get("mcnemar_result") or {}).get("alpha")
    if isinstance(mcn_alpha, (int, float)) and 0.0 < float(mcn_alpha) < 1.0:
        return float(mcn_alpha)
    for entry in (run_obj.get("multiseed_paired_tests") or {}).values():
        if isinstance(entry, dict) and isinstance(entry.get("alpha"), (int, float)):
            return float(entry["alpha"])
    return 0.05


effective_alpha = _resolve_effective_alpha(run)
alpha_label = f"{effective_alpha:g}"

if run.get("summary_rows"):
    df_sum = pd.DataFrame(run["summary_rows"])
    acc_col = next((c for c in ["Test Accuracy (%)", "Mean Test Accuracy (%)"] if c in df_sum.columns), None)
    lbl_col = next((c for c in ["Description", "Variant", "Model"] if c in df_sum.columns), None)

    if acc_col and lbl_col:
        best_idx = int(df_sum[acc_col].astype(float).idxmax())
        base_row_idx = 0
        if "Variant" in df_sum.columns and (df_sum["Variant"].astype(str) == "A").any():
            base_row_idx = int(df_sum.index[df_sum["Variant"].astype(str) == "A"][0])
        base_val = float(df_sum[acc_col].iloc[base_row_idx])
        base_lbl = str(df_sum[lbl_col].iloc[base_row_idx])
        best_val = float(df_sum[acc_col].iloc[best_idx])
        best_lbl = str(df_sum[lbl_col].iloc[best_idx])
        delta = best_val - base_val
        delta_label = "Max Delta vs Variant A" if "Variant" in df_sum.columns and base_lbl == "A" else "Max Delta vs First Row"
        has_holm = bool(
            run.get("mcnemar_rows")
            or run.get("multiseed_paired_tests")
            or any(v.get("mcnemar_rows") for v in (run.get("per_seed_results") or {}).values() if isinstance(v, dict))
        )
        if run.get("integrity_badge") == "LEGACY_CONFOUNDED":
            delta_pill = "Confounded legacy run"
            delta_tone = "bad"
        elif has_holm:
            delta_pill = f"Check Holm p (α = {alpha_label})"
            delta_tone = "good" if delta > 0 else "warn"
        else:
            delta_pill = "No Holm table recorded"
            delta_tone = "warn"
        render_kpi_row([
            {"label": "Baseline Reference", "value": f"{base_val:.2f}%", "delta": base_lbl},
            {"label": "Top Variant", "value": f"{best_val:.2f}%", "delta": best_lbl, "tone": "good"},
            {"label": delta_label, "value": f"{delta:+.2f} pp", "delta": delta_pill, "tone": delta_tone},
            {"label": "Compared Models", "value": str(len(df_sum)), "delta": "MNIST 10k test", "sub": run.get("split", "")},
        ])

    render_section_header(
        "Summary Metrics Table",
        "Recorded evaluation metrics (percentage columns displayed to 2 decimals; raw values preserved)",
    )
    # Display-only precision formatting (does not round or alter underlying DataFrame values)
    pct_fmt = {
        col: "{:.2f}"
        for col in df_sum.columns
        if "(%)" in str(col) and pd.api.types.is_numeric_dtype(df_sum[col])
    }
    st.dataframe(
        df_sum.style.format(pct_fmt) if pct_fmt else df_sum,
        width="stretch",
        hide_index=True,
    )

    if acc_col and lbl_col:
        err_col = "Std Test Accuracy (%)" if "Std Test Accuracy (%)" in df_sum.columns else None
        errs = df_sum[err_col].tolist() if err_col else None
        bar_title = (
            f"Mean Test Accuracy (±1 SD) — {run['display_name']}"
            if errs is not None
            else f"Accuracy — {run['display_name']}"
        )
        with st.container(border=True):
            st.plotly_chart(
                make_accuracy_bar_chart(
                    df_sum[lbl_col].astype(str).tolist(),
                    df_sum[acc_col].astype(float).tolist(),
                    title=bar_title,
                    error_bars=errs,
                    error_bar_label="±1 SD (not 95% CI)" if errs is not None else None,
                ),
                width="stretch",
            )
        if errs is not None:
            st.caption("Error bars show ±1 sample standard deviation across seeds (NOT a 95% confidence interval). See `CI Low (%)` / `CI High (%)` in the table above for Student-t 95% CIs.")

# Multi-seed paired summary (when present)
if run.get("multiseed_paired_tests"):
    render_section_header(
        "Multi-Seed Paired Wilcoxon Tests (Holm-Bonferroni Adjusted)",
        f"Matched-seed non-parametric comparisons against Variant A · α = {alpha_label}",
    )
    ms_rows = [{"Comparison": k, **v} for k, v in run["multiseed_paired_tests"].items()]
    ms_df = pd.DataFrame(ms_rows)

    def _first_int(col_name: str, fallback: int) -> int:
        if col_name in ms_df.columns:
            vals = [int(v) for v in ms_df[col_name].tolist() if pd.notna(v)]
            if vals:
                return vals[0]
        return fallback

    planned_m = _first_int("planned_comparisons", _first_int("planned_family_size", _first_int("holm_family_size", len(ms_df))))
    testable_m = _first_int("testable_comparisons", len(ms_df))
    untestable_m = _first_int("untestable_comparisons", max(0, planned_m - testable_m))
    thr_vals = [float(v) for v in ms_df.get("first_holm_threshold", []).tolist() if pd.notna(v)]
    first_thr = thr_vals[0] if thr_vals else (effective_alpha / max(1, planned_m))

    render_kpi_row([
        {"label": "Planned Comparisons", "value": str(planned_m), "delta": "Full Holm family (m)"},
        {"label": "Testable Comparisons", "value": str(testable_m), "delta": "Valid observed p-values", "tone": "good" if testable_m > 0 else "warn"},
        {"label": "Untestable Comparisons", "value": str(untestable_m), "delta": "Retained in family m", "tone": "warn" if untestable_m > 0 else "good"},
        {"label": "First Holm Threshold", "value": f"{first_thr:.5f}", "delta": f"α / m = {alpha_label} / {planned_m}"},
    ])
    if untestable_m > 0:
        render_callout(
            f"{untestable_m} of {planned_m} planned comparison(s) are untestable (insufficient seeds or missing/invalid p-values). "
            "They remain counted in the Holm-Bonferroni family size (m) using an internal conservative placeholder of 1.0 during "
            "step-down adjustment ONLY so missing comparisons cannot relax thresholds for remaining tests. Their observed raw and adjusted p-values are shown as missing (None), never as 1.0.",
            tone="info",
            title="Planned Family Preserved",
        )

    display_cols = [
        c for c in [
            "Comparison",
            "comparison_status",
            "family_status",
            "n_seeds",
            "mean_delta",
            "std_delta",
            "raw_p_value",
            "adjusted_p_value",
            "is_significant_holm",
            "first_holm_threshold",
            "planned_family_size",
            "min_achievable_pvalue",
            "can_pass_first_holm_threshold",
        ]
        if c in ms_df.columns
    ]
    st.dataframe(_style_multiseed_df(ms_df[display_cols] if display_cols else ms_df), width="stretch", hide_index=True)

    if "can_pass_first_holm_threshold" in ms_df.columns and (~ms_df["can_pass_first_holm_threshold"].astype(bool)).any():
        req_vals = [int(v) for v in ms_df.get("min_nonzero_seeds_for_first_holm", []).tolist() if pd.notna(v)]
        req_n = req_vals[0] if req_vals else None
        req_note = (
            f" Clearing the first Holm threshold mathematically requires at least {req_n} non-zero paired seed differences"
            if req_n is not None
            else ""
        )
        render_callout(
            f"With planned family size m = {planned_m} ({testable_m} testable, {untestable_m} untestable) at α = {alpha_label}, "
            f"the strictest (first) Holm threshold is α / m = {first_thr:.5f}.{req_note} "
            "(note: theoretical minimum attainable p-value only determines whether significance is mathematically possible — "
            "actual statistical power depends on effect size and variance, so non-significant results do not prove equivalence).",
            tone="warning",
            title="Statistical Power Caveat",
        )
    elif "sufficient_power_for_alpha" in ms_df.columns and (~ms_df["sufficient_power_for_alpha"].astype(bool)).any():
        render_callout(
            f"Some comparisons cannot mathematically achieve an unadjusted exact two-sided Wilcoxon p-value below α = {alpha_label}. "
            "Holm-Bonferroni adjustment requires an even stricter first threshold (α / m). Non-significant results reflect limited power, not proof of equivalence.",
            tone="warning",
            title="Statistical Power Caveat",
        )

# Optional per-seed inspection for new schema v1.1 / v1.2 runs
invalidate_run_state(run["run_id"], "cmp_active_run_id", ["cmp_seed_selector"])
per_seed = run.get("per_seed_results", {})
selected_seed_entry = None
if per_seed:
    seed_keys = sorted(per_seed.keys(), key=lambda x: int(x) if str(x).isdigit() else x)
    if st.session_state.get("cmp_seed_selector") not in seed_keys:
        st.session_state.pop("cmp_seed_selector", None)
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
    render_section_header(
        "Statistical Significance (McNemar Exact + Holm-Bonferroni)",
        f"Family-wise error rate control across paired comparisons at α = {alpha_label} (raw & adjusted p-values shown)",
    )
    st.dataframe(_style_mcnemar_df(pd.DataFrame(active_mcnemar)), width="stretch", hide_index=True)
elif run.get("detailed_metrics", {}).get("mcnemar_result"):
    render_section_header("Statistical Significance (McNemar Exact Test)", "Two-sided exact paired test on identical 10,000 MNIST test images")
    m = run["detailed_metrics"]["mcnemar_result"]
    m_alpha = m.get("alpha", effective_alpha)
    render_kpi_row([
        {"label": "Test Statistic", "value": f"{m['statistic']:.1f}", "delta": m.get("engine", "exact")},
        {"label": "p-value", "value": f"{m['pvalue']:.5f}", "delta": f"α = {m_alpha:g}"},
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
