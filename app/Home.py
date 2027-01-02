"""VAE LAB — Futuristic AI SaaS Home Dashboard (100% real registry & analysis metrics)."""

from __future__ import annotations

import html
import pandas as pd
import streamlit as st

from components.shared import get_generative_report, get_registry, init_page
from components.theme import (
    format_badge_html,
    render_activity_feed,
    render_callout,
    render_flow_diagram,
    render_kpi_row,
    render_page_header,
    render_section_header,
)
from vae_aug.config import load_runtime_env_config
from vae_aug.visualization.plotly_charts import make_area_trend_chart

init_page("Home", page_icon="◈")
runtime_env = load_runtime_env_config()

registry = get_registry()
gen_report = get_generative_report()
runs = registry.get("runs", [])

exp_b = next((r for r in runs if r["run_id"] == "exp_b_5way_seed42"), None)
exp_a = next((r for r in runs if r["run_id"] == "exp_a_filtered_seed42"), None)
corr = next((r for r in runs if r["run_id"] == "corrected_v2_seed42"), None)

render_page_header(
    title="Systems Overview",
    subtitle="VAE LAB · Synthetic Data Intelligence Platform — monitoring leakage-free Variational Autoencoder augmentation, reconstruction fidelity, and statistical benchmarks across MNIST.",
    eyebrow="NEURAL RESEARCH CONSOLE · MNIST",
    badge_key="CORRECTED_SINGLE_SEED",
    hero=True,
)

# Real-data sparklines strictly derived from actual registered metrics
kpis = []
if exp_b and exp_b.get("summary_rows"):
    accs = [float(x["Test Accuracy (%)"]) for x in exp_b["summary_rows"]]
    best = max(exp_b["summary_rows"], key=lambda x: x["Test Accuracy (%)"])
    kpis.append({
        "label": "Peak Test Accuracy",
        "value": f"{best['Test Accuracy (%)']:.2f}%",
        "delta": f"Variant {best['Variant']}",
        "sub": "Exp B · NS vs A (Holm p = 1.0000)",
        "tone": "violet",
        "spark": accs,
    })
else:
    kpis.append({"label": "Peak Test Accuracy", "value": "—", "sub": "No Exp B summary"})

if exp_a and exp_a.get("filtering_summary"):
    fs = exp_a["filtering_summary"]
    cls_rates = [float(v["retention_rate_pct"]) for _, v in sorted(fs.get("per_class", {}).items(), key=lambda kv: int(kv[0]))]
    kpis.append({
        "label": "Filter Retention",
        "value": f"{fs['retention_rate_pct']:.1f}%",
        "delta": f"{fs['total_accepted']:,} kept",
        "sub": f"{fs['total_candidates']:,} candidates @ τ = 0.80",
        "tone": "cyan",
        "spark": cls_rates,
    })
else:
    kpis.append({"label": "Filter Retention", "value": "—", "sub": "No filtering summary"})

if gen_report:
    recon = gen_report.get("reconstruction_quality_z_mean", {})
    ssim_bars = [float(v["ssim_mean"]) for _, v in sorted(recon.get("per_class", {}).items(), key=lambda kv: int(kv[0]))]
    kpis.append({
        "label": "VAE Recon SSIM",
        "value": f"{recon.get('ssim_mean', 0):.4f}",
        "delta": f"{recon.get('psnr_mean_db', 0):.1f} dB",
        "sub": f"Deterministic z_mean · MSE {recon.get('mse_mean', 0):.5f}",
        "tone": "good",
        "spark": ssim_bars,
    })
else:
    kpis.append({"label": "VAE Recon SSIM", "value": "—", "sub": "Run analytics script"})

render_kpi_row(kpis)

# Reference-inspired 2-column hero composition: real training dynamics + real registry activity feed
col_chart, col_feed = st.columns([1.85, 1.0])

with col_chart:
    with st.container(border=True):
        vae_hist = (corr or {}).get("histories", {}).get("vae", {})
        if vae_hist.get("loss"):
            epochs = list(range(1, len(vae_hist["loss"]) + 1))
            chart = make_area_trend_chart(
                x_vals=epochs,
                primary_y=vae_hist["reconstruction_loss"] if vae_hist.get("reconstruction_loss") else vae_hist["loss"],
                primary_name="Reconstruction BCE",
                secondary_y=vae_hist.get("kl_loss"),
                secondary_name="KL Divergence (nats)",
                title="VAE Optimization Dynamics",
                x_title="Epoch (Corrected 54k Run)",
                y_title="Loss (nats / spatial sum)",
            )
            chart.update_layout(title=dict(font=dict(size=14), automargin=True), margin=dict(l=60, r=20, t=48, b=46))
            st.plotly_chart(chart, width="stretch")
        else:
            st.info("VAE training history unavailable for corrected run.")

with col_feed:
    with st.container(border=True):
        st.markdown(
            '<div style="display:flex;justify-content:space-between;align-items:center;padding:0.2rem 0.25rem 0.35rem 0.25rem;">'
            '<span style="font-size:1.0rem;font-weight:700;color:#FFFFFF;">Experiment Activity</span>'
            f'<span class="vl-mono-pill">{len(runs)} runs</span></div>',
            unsafe_allow_html=True,
        )
        feed_items = []
        style_map = {
            "LEGACY_CONFOUNDED": ("⚠", "rgba(251,113,133,0.18)", "#FDA4AF", "LEGACY"),
            "CORRECTED_SINGLE_SEED": ("✦", "rgba(139,92,246,0.22)", "#C4B5FD", "VERIFIED"),
            "MULTI_SEED_VERIFIED": ("✓", "rgba(52,211,153,0.18)", "#6EE7B7", "MULTI"),
            "SINGLE_SEED_PLATFORM": ("◈", "rgba(56,189,248,0.18)", "#7DD3FC", "NEW"),
        }
        for r in reversed(runs):
            icon, bg, fg, tag = style_map.get(r.get("integrity_badge", ""), ("◈", "rgba(139,92,246,0.2)", "#DDD6FE", "RUN"))
            feed_items.append({
                "icon": icon,
                "bg": bg,
                "fg": fg,
                "title": r["display_name"],
                "sub": f"{r['run_id']} · {len(r.get('models', []))} models indexed",
                "tag": tag,
            })
        render_activity_feed(feed_items[:5])
        orb_caption = "Local Training Mode" if runtime_env.enable_training else "Local Read-Only Monitor"
        st.markdown(
            f'<div class="vl-orb-wrap" aria-hidden="true"><div class="vl-orb">✦</div>'
            f'<div class="vl-orb-caption">{html.escape(orb_caption)}</div></div>',
            unsafe_allow_html=True,
        )

# Sleek instant-launch bar
with st.container(border=True):
    l_col, r1, r2, r3 = st.columns([2.2, 1.0, 1.0, 1.0])
    with l_col:
        st.markdown(
            '<div style="padding:0.2rem 0.25rem;">'
            '<div style="font-size:0.98rem;font-weight:700;color:#FFFFFF;">Instant Workspace Launch</div>'
            '<div style="font-size:0.78rem;color:#A59BC4;">Open pre-trained VAE checkpoints read-only without retraining.</div>'
            '</div>',
            unsafe_allow_html=True,
        )
    with r1:
        st.page_link("pages/1_VAE_Studio.py", label="🎨 VAE Studio")
    with r2:
        st.page_link("pages/3_Synthetic_Generator.py", label="✨ Generator")
    with r3:
        st.page_link("pages/7_Experiment_Comparison.py", label="📈 Compare")

render_section_header("Research Pipeline", "Leakage-free evaluation workflow across all archived benchmarks")
render_flow_diagram([
    "MNIST (54k / 6k / 10k)",
    "Conv VAE (z = 16D)",
    "Latent Sampling (5k)",
    "Proxy Filter (≥ 0.80)",
    "5-Way CNN Comparison",
    "McNemar + Holm Tests",
])

render_section_header("All Workspaces", "Navigate to any interactive studio, diagnostic view, or registry tool")
nav_rows = [
    [
        ("VAE Studio", "Original vs. reconstruction, linear/SLERP interpolation, and latent traversals.", "pages/1_VAE_Studio.py"),
        ("Latent Space Explorer", "PCA, t-SNE, and cached UMAP embeddings with KL posterior-collapse diagnostics.", "pages/2_Latent_Space_Explorer.py"),
        ("Synthetic Generator", "Parameter-fingerprinted class-conditioned & prior sampling with PNG/NPZ export.", "pages/3_Synthetic_Generator.py"),
        ("Quality & Filtering", "Threshold simulator, imbalance curves, FID & memorization.", "pages/4_Quality_and_Filtering.py"),
    ],
    [
        ("Class-Wise Analysis", "Vectorized pre-filter confusion matrix, per-class F1, and worst-digit diagnostics.", "pages/5_Class_Wise_Analysis.py"),
        ("Model Training Lab", "Guardrailed isolated runs under runs/ with step matching and checkpointing.", "pages/6_Model_Training_Lab.py"),
        ("Experiment Comparison", "Interactive 5-way metrics, curves, McNemar/Holm tests, and integrity badges.", "pages/7_Experiment_Comparison.py"),
        ("Model Registry", "Browse model versions, SHA-256 checksums, configs, and baseline integrity.", "pages/8_Model_Registry.py"),
    ],
]
for row in nav_rows:
    cols = st.columns(4)
    for col, (label, desc, path) in zip(cols, row):
        with col:
            with st.container(border=True):
                st.markdown('<span class="vl-ws-card" style="display:none;"></span>', unsafe_allow_html=True)
                st.markdown(f"**{label}**")
                st.caption(desc)
                st.page_link(path, label=f"Open {label} →")

render_section_header("Scientific Integrity Snapshot", "Archived historical experiments remain strictly immutable and clearly badged")
render_callout(
    "All original notebooks/, experiments/, models/, evaluation/, and outputs/ are preserved read-only. Legacy confounded runs are explicitly separated from leakage-free benchmarks.",
    tone="info",
    title="Integrity Guarantee",
)

for r in runs:
    with st.container(border=True):
        top_l, top_r = st.columns([3.2, 1.8])
        with top_l:
            st.markdown(
                f"<strong>{html.escape(str(r.get('display_name', '')))}</strong>  "
                f"<span class='vl-mono-pill'>{html.escape(str(r.get('run_id', '')))}</span>",
                unsafe_allow_html=True,
            )
            st.caption(f"Source: `{r['source_dir']}`  ·  Split: {r.get('split', 'custom')}")
        with top_r:
            st.markdown(
                f'<div style="text-align:right;">{format_badge_html(r.get("integrity_badge", ""))}</div>',
                unsafe_allow_html=True,
            )
        st.caption(r.get("integrity_note", ""))
        if r.get("summary_rows"):
            df_display = pd.DataFrame(r["summary_rows"]).copy()
            # Display-only precision formatting (does not alter stored registry metrics)
            pct_fmt = {
                col: "{:.2f}"
                for col in df_display.columns
                if "(%)" in col and pd.api.types.is_numeric_dtype(df_display[col])
            }
            st.dataframe(
                df_display.style.format(pct_fmt) if pct_fmt else df_display,
                width="stretch",
                hide_index=True,
            )
