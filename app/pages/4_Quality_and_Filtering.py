"""Page 4: Synthetic Sample Quality Evaluation & Interactive Confidence Filtering."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from components.shared import (
    get_generative_report,
    get_run_candidates,
    has_run_candidate_paths,
    images_to_grid_png,
    init_page,
    render_run_selector,
    resolve_candidate_positions,
)
from components.theme import render_callout, render_kpi_row, render_page_header, render_section_header
from vae_aug.generation.filtering import apply_filter_metadata, sweep_confidence_thresholds
from vae_aug.visualization.plotly_charts import (
    make_confidence_histogram,
    make_per_class_retention_chart,
    make_threshold_sweep_chart,
)

init_page("Quality & Filtering", page_icon="🔍")

selected_run = render_run_selector(
    label="Select Run with Candidates",
    filter_fn=has_run_candidate_paths,
    key="quality_filter_run",
    preferred_run_id="exp_a_filtered_seed42",
)
if selected_run is None:
    render_callout("No runs with scored candidate_metadata.csv found in registry.", tone="warning")
    st.stop()

render_page_header(
    title="Quality & Filtering",
    subtitle="Audit synthetic fidelity metrics, inspect memorization risk, and simulate confidence-based filtering rules interactively.",
    eyebrow=f"DATA QUALITY · {selected_run['run_id']}",
    badge_key=selected_run.get("integrity_badge"),
)

try:
    bundle = get_run_candidates(selected_run)
except (FileNotFoundError, ValueError, OSError) as exc:
    render_callout(
        f"Could not validate or load candidate arrays for `{selected_run['run_id']}`: {exc}",
        tone="danger",
        title="Candidate Data Error",
    )
    st.stop()
if bundle is None:
    render_callout(f"Candidate files are unavailable for `{selected_run['run_id']}`.", tone="warning")
    st.stop()
cand_imgs, _cand_lbls, raw_meta = bundle

_GENERATIVE_REPORT_RUN_IDS = ("corrected_v2_seed42", "exp_a_filtered_seed42")

report = get_generative_report()
if report and selected_run.get("run_id") in _GENERATIVE_REPORT_RUN_IDS:
    eval_split_desc = report.get(
        "eval_split",
        "2,000 stratified validation images (reconstructions & latent); 2,000 test images (MNIST-FID reference)",
    )
    render_section_header(
        "Quantitative Generative Quality (Archived Baseline Analysis)",
        eval_split_desc,
    )
    recon = report.get("reconstruction_quality_z_mean", {})
    nn = report.get("memorization_nn_l2_unfiltered", {})
    fid = report.get("mnist_feature_fid", {})
    render_kpi_row([
        {"label": "Recon MSE", "value": f"{recon.get('mse_mean', 0):.5f}", "delta": "2,000 val · z_mean"},
        {"label": "Recon PSNR", "value": f"{recon.get('psnr_mean_db', 0):.2f} dB", "delta": "2,000 val · higher better", "tone": "good"},
        {"label": "Recon SSIM", "value": f"{recon.get('ssim_mean', 0):.4f}", "delta": "2,000 val · structural", "tone": "good"},
        {"label": "Median NN L2", "value": f"{nn.get('median_l2', 0):.2f}", "delta": f"54k train ref · {nn.get('exact_copy_count', 0)} exact", "tone": "good"},
        {"label": "MNIST-FID (Filt / Unfilt)", "value": f"{fid.get('filtered_vae_vs_test', 0):.1f} / {fid.get('unfiltered_vae_vs_test', 0):.1f}", "delta": "2,000 test-set ref"},
    ])
    st.caption(
        "Source: `corrected_experiment` & `filtered_experiment` (read-only). "
        "Note: MNIST-FID is an offline feature-space distribution diagnostic computed against a 2,000-sample held-out test-set reference — "
        "it is NOT a training metric and does not alone establish overall generative quality."
    )

st.sidebar.markdown("---")
threshold = st.sidebar.slider("Confidence Threshold", 0.10, 0.99, 0.80, step=0.01)
require_match = st.sidebar.toggle("Require predicted == assigned label", value=True)
balance_classes = st.sidebar.toggle("Balance accepted count per class", value=False)

render_section_header("Interactive Confidence Filter Simulator", f"Live re-scoring of {len(raw_meta):,} candidate digits without retraining")
render_callout(
    "Baseline CNN agreement measures proxy label consistency — NOT ground-truth validity. It can discard unusual yet valid handwriting.",
    tone="info",
    title="Proxy Filter Disclaimer",
)

df_filt, summary = apply_filter_metadata(
    raw_meta,
    confidence_threshold=threshold,
    require_label_match=require_match,
    balance_per_class=balance_classes,
)
rej_counts = summary.get("rejection_counts", {})

render_kpi_row([
    {"label": "Total Candidates", "value": f"{summary['total_candidates']:,}", "delta": f"Threshold ≥ {threshold:.2f}"},
    {"label": "Accepted", "value": f"{summary['total_accepted']:,}", "delta": f"{summary['retention_rate_pct']:.1f}% retained", "tone": "good"},
    {"label": "Rejected", "value": f"{summary['total_rejected']:,}", "delta": "Filtered out", "tone": "bad"},
    {"label": "Label Mismatches", "value": f"{rej_counts.get('label_mismatch', 0):,}", "delta": "Class boundary drift", "tone": "warn"},
])

c_left, c_right = st.columns(2)
with c_left:
    with st.container(border=True):
        st.plotly_chart(make_confidence_histogram(df_filt, threshold=threshold), width="stretch")
with c_right:
    with st.container(border=True):
        st.plotly_chart(make_per_class_retention_chart(summary["per_class"]), width="stretch")

sweep_df = sweep_confidence_thresholds(raw_meta, require_label_match=require_match)
with st.container(border=True):
    st.plotly_chart(make_threshold_sweep_chart(sweep_df), width="stretch")

render_section_header("Accepted vs. Rejected Gallery", "Visual inspection under the active filtering rule")
preview_digit = st.selectbox("Filter preview by assigned digit", ["All"] + [str(i) for i in range(10)], index=0)
sub = df_filt if preview_digit == "All" else df_filt[df_filt["assigned_label"] == int(preview_digit)]
acc_sub = sub[sub["accepted"]].head(10)
rej_sub = sub[~sub["accepted"]].head(10)
try:
    acc_pos = resolve_candidate_positions(acc_sub, len(cand_imgs)).tolist()
    rej_pos = resolve_candidate_positions(rej_sub, len(cand_imgs)).tolist()
except ValueError as exc:
    render_callout(f"Invalid candidate index mapping: {exc}", tone="danger", title="Gallery Index Error")
    acc_pos, rej_pos = [], []

p1, p2 = st.columns(2)
with p1:
    with st.container(border=True):
        st.markdown(f"**Accepted Samples**  <span class='vl-mono-pill'>{len(acc_pos)} shown</span>", unsafe_allow_html=True)
        if acc_pos:
            st.image(images_to_grid_png(cand_imgs[acc_pos], cols=5, scale=3), width="stretch")
        else:
            st.caption("None accepted under current rule.")
with p2:
    with st.container(border=True):
        st.markdown(f"**Rejected Samples**  <span class='vl-mono-pill'>{len(rej_pos)} shown</span>", unsafe_allow_html=True)
        if rej_pos:
            st.image(images_to_grid_png(cand_imgs[rej_pos], cols=5, scale=3), width="stretch")
        else:
            st.caption("None rejected under current rule.")

with st.expander("Inspect Rejection Reason Breakdown"):
    st.dataframe(pd.DataFrame([rej_counts]), width="stretch", hide_index=True)
