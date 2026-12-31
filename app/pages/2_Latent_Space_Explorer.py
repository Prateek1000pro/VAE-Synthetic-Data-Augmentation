"""Page 2: Latent Space Visualization & Posterior Collapse Diagnostics."""

from __future__ import annotations

import numpy as np
import streamlit as st

from components.shared import get_cached_latent_projection, get_generative_report, get_latent_cache, init_page
from components.theme import render_callout, render_kpi_row, render_page_header, render_section_header
from vae_aug.visualization.plotly_charts import make_kl_per_dim_chart, make_latent_scatter_chart

init_page("Latent Space Explorer", page_icon="🧭")

render_page_header(
    title="Latent Space Explorer",
    subtitle="Interactive 2D manifold projections (PCA, t-SNE, cached UMAP) and per-dimension KL posterior-collapse diagnostics.",
    eyebrow="REPRESENTATION ANALYSIS · 16D LATENT SPACE",
    badge_key="CORRECTED_SINGLE_SEED",
)

cache = get_latent_cache()
report = get_generative_report()

if not cache:
    render_callout("Latent cache not found. Run `python scripts/run_quality_analytics.py` to generate cached projections.", tone="warning", title="Cache Missing")
    st.stop()

z_mean = cache["z_mean"]
labels = cache["labels"]

st.sidebar.markdown("---")
method = st.sidebar.selectbox("Projection Method", ["PCA", "t-SNE", "UMAP"], index=0)
selected_digits = st.sidebar.multiselect("Highlight / filter digits", list(range(10)), default=list(range(10)))

mask = np.isin(labels, selected_digits)
if not np.any(mask):
    render_callout("Select at least one digit class in the sidebar to render the projection.", tone="warning")
    st.stop()

kl_diag = report.get("kl_posterior_collapse", {})
clust = report.get("latent_cluster_metrics", {})
collapsed = kl_diag.get("collapsed_dims", [])

render_kpi_row([
    {"label": "Visible Samples", "value": f"{int(mask.sum()):,}", "delta": f"{len(selected_digits)} / 10 classes"},
    {"label": "Active Latent Units", "value": f"{kl_diag.get('active_units', 0)} / {kl_diag.get('total_dims', 16)}", "delta": "Healthy manifold" if not collapsed else f"{len(collapsed)} collapsed", "tone": "good" if not collapsed else "warn"},
    {"label": "Mean Total KL", "value": f"{kl_diag.get('kl_total_mean', 0.0):.2f} nats", "delta": "β = 1.0"},
    {"label": "Silhouette Score", "value": f"{clust.get('silhouette_score', 0.0):.3f}", "delta": "Unsupervised overlap"},
])

if method == "PCA":
    emb = cache["pca_2d"][mask]
    meta = report.get("latent_projections", {}).get("pca", {})
    ev = meta.get("total_explained_variance", 0.0) * 100.0
    title = f"PCA of 16D Latent Space (Explained Variance: {ev:.1f}%)"
    xl, yl = "PC1", "PC2"
elif method == "t-SNE":
    emb = cache["tsne_2d"][mask]
    title = "t-SNE of 16D Latent Space (2,000 Validation Digits)"
    xl, yl = "t-SNE 1", "t-SNE 2"
else:
    emb_all, meta = get_cached_latent_projection(z_mean, method="umap", random_state=42, cache_id="corrected_val_2000")
    emb = emb_all[mask]
    if meta.get("fallback_from") == "umap":
        render_callout("umap-learn is not installed in this environment — displaying PCA fallback.", tone="info")
        xl, yl = "PC1", "PC2"
        title = "Latent Space (UMAP unavailable — PCA fallback)"
    else:
        xl, yl = "UMAP 1", "UMAP 2"
        title = "UMAP of 16D Latent Space (Cached)"

render_section_header("2D Manifold Projection", f"Method: {method}  ·  Hover points to inspect digit cluster separation")
with st.container(border=True):
    st.plotly_chart(make_latent_scatter_chart(emb, labels[mask], title=title, x_label=xl, y_label=yl), width="stretch")

if kl_diag.get("kl_per_dim"):
    render_section_header("Posterior Collapse Diagnostics", "Per-dimension mean KL divergence (nats) across the 16D latent space")
    with st.container(border=True):
        st.plotly_chart(make_kl_per_dim_chart(kl_diag["kl_per_dim"]), width="stretch")
    if collapsed:
        render_callout(f"Potentially collapsed latent dimensions detected: {collapsed}", tone="warning")
    else:
        render_callout("All 16 latent dimensions remain active (variance > 0.01 across validation encodings).", tone="success", title="Healthy Representation")
