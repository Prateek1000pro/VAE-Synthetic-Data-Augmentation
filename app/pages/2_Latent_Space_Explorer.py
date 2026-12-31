"""Page 2: Latent Space Visualization & Posterior Collapse Diagnostics."""

from __future__ import annotations

import numpy as np
import streamlit as st

from components.shared import (
    get_cached_latent_projection,
    get_generative_report,
    get_latent_cache,
    get_run_latent_encodings,
    get_run_vae_info,
    init_page,
    invalidate_run_state,
    render_run_selector,
    verify_and_load_run_vae,
)
from components.theme import render_callout, render_kpi_row, render_page_header, render_section_header
from vae_aug.registry.manager import resolve_run_split_config
from vae_aug.visualization.plotly_charts import make_kl_per_dim_chart, make_latent_scatter_chart

init_page("Latent Space Explorer", page_icon="🧭")

selected_run = render_run_selector(
    label="Select VAE Run",
    filter_fn=lambda r: get_run_vae_info(r) is not None,
    key="latent_explorer_run",
    preferred_run_id="corrected_v2_seed42",
)
if selected_run is None:
    st.error("No runs with saved VAE encoder/decoder models found in registry.")
    st.stop()

run_id = selected_run["run_id"]
badge = selected_run.get("integrity_badge", "")
# UX-M1: Run-scoped widget key guarantees rendered chart and sidebar selectbox stay 100% synced
method_key = f"latent_selected_method_{run_id}"
if st.session_state.get("latent_active_run_id") != run_id:
    for old_k in [k for k in list(st.session_state.keys()) if k.startswith("latent_selected_method_") and k != method_key]:
        st.session_state.pop(old_k, None)
    st.session_state.pop("latent_selected_method", None)
    st.session_state["latent_active_run_id"] = run_id

# Fast path: reuse verified precomputed cache for corrected_v2_seed42 (zero unnecessary model load)
cache = get_latent_cache() if run_id == "corrected_v2_seed42" else {}
report = get_generative_report() if run_id == "corrected_v2_seed42" else {}

use_precomputed = bool(cache)
if use_precomputed:
    z_mean = cache["z_mean"]
    labels = cache["labels"]
    latent_dim = int(z_mean.shape[1])
    kl_diag = report.get("kl_posterior_collapse", {})
    clust = report.get("latent_cluster_metrics", {})
    cache_id = f"precomputed_{run_id}"
    random_state = 42
    split_note = selected_run.get("split", "54k / 6k / 10k stratified")
else:
    try:
        _enc, _dec, vae_meta = verify_and_load_run_vae(selected_run)
    except (FileNotFoundError, ValueError, OSError, RuntimeError) as exc:
        render_callout(
            f"Could not validate or load VAE checkpoints for `{run_id}`: {exc}",
            tone="danger",
            title="Checkpoint Load Error",
        )
        st.stop()
    if vae_meta["hash_status"] == "METADATA_MISSING":
        render_callout(
            f"Checkpoint hash metadata is missing for role(s) {vae_meta['missing_hash_roles']}. Loaded in legacy compatibility mode (integrity not verified against manifest).",
            tone="warning",
            title="Hash Metadata Missing",
        )
    enc_path = vae_meta["encoder_path"]
    dec_path = vae_meta["decoder_path"]
    pair_key = vae_meta["pair_cache_key"]
    try:
        split_cfg = resolve_run_split_config(selected_run)
        if split_cfg["seed"] is None or split_cfg["val_size"] is None:
            raise ValueError(f"Run {run_id!r} lacks recorded seed/val_size split metadata.")
        val_size = int(split_cfg["val_size"])
        seed = int(split_cfg["seed"])
        stratify = bool(split_cfg["stratified"])
    except ValueError as exc:
        if badge == "LEGACY_CONFOUNDED":
            render_callout(
                f"{exc} Showing a reference 54k/6k stratified validation subset for exploratory inspection only.",
                tone="warning",
                title="Legacy Confounded Run",
            )
            val_size, seed, stratify = 6000, 42, True
        else:
            render_callout(str(exc), tone="danger", title="Invalid Run Split Metadata")
            st.stop()

    try:
        enc_data = get_run_latent_encodings(
            encoder_path=enc_path,
            decoder_path=dec_path,
            encoder_hash=pair_key,
            val_size=val_size,
            seed=seed,
            stratify=stratify,
        )
    except (FileNotFoundError, ValueError, OSError, RuntimeError) as exc:
        render_callout(f"Failed to encode latent representations for `{run_id}`: {exc}", tone="danger", title="Latent Encoding Error")
        st.stop()
    z_mean = enc_data["z_mean"]
    labels = enc_data["labels"]
    latent_dim = int(enc_data["latent_dim"])
    kl_diag = enc_data["kl_diagnostics"]
    clust = enc_data["cluster_metrics"]
    cache_id = f"{run_id}_{pair_key}_{val_size}_{seed}"
    random_state = seed
    split_note = f"seed={seed}, val_size={val_size}, stratified={stratify}"

render_page_header(
    title="Latent Space Explorer",
    subtitle=f"Interactive 2D manifold projections (PCA, t-SNE, cached UMAP) and per-dimension KL diagnostics for {latent_dim}D latent space.",
    eyebrow=f"REPRESENTATION ANALYSIS · {latent_dim}D LATENT SPACE · {run_id}",
    badge_key=badge,
)

if badge == "LEGACY_CONFOUNDED" and use_precomputed:
    render_callout("Archived confounded run — validation leakage affected the original pipeline.", tone="warning", title="Archived Run Warning")

st.sidebar.markdown("---")
method = st.sidebar.selectbox("Projection Method", ["PCA", "t-SNE", "UMAP"], index=0, key=method_key)
selected_digits = st.sidebar.multiselect("Highlight / filter digits", list(range(10)), default=list(range(10)))

mask = np.isin(labels, selected_digits)
if not np.any(mask):
    render_callout("Select at least one digit class in the sidebar to render the projection.", tone="warning")
    st.stop()

collapsed = kl_diag.get("collapsed_dims", [])

render_kpi_row([
    {"label": "Visible Samples", "value": f"{int(mask.sum()):,}", "delta": f"{len(selected_digits)} / 10 classes · {split_note}"},
    {"label": "Active Latent Units", "value": f"{kl_diag.get('active_units', 0)} / {kl_diag.get('total_dims', latent_dim)}", "delta": "Healthy manifold" if not collapsed else f"{len(collapsed)} collapsed", "tone": "good" if not collapsed else "warn"},
    {"label": "Mean Total KL", "value": f"{kl_diag.get('kl_total_mean', 0.0):.2f} nats", "delta": f"{latent_dim}D representation"},
    {"label": "Silhouette Score", "value": f"{clust.get('silhouette_score', 0.0):.3f}", "delta": "Unsupervised overlap"},
])

if method == "PCA":
    if use_precomputed and "pca_2d" in cache:
        emb = cache["pca_2d"][mask]
        meta = report.get("latent_projections", {}).get("pca", {})
    else:
        emb_all, meta = get_cached_latent_projection(z_mean, method="pca", random_state=random_state, cache_id=cache_id)
        emb = emb_all[mask]
    ev = meta.get("total_explained_variance", 0.0) * 100.0
    title = f"PCA of {latent_dim}D Latent Space (Explained Variance: {ev:.1f}%)"
    xl, yl = "PC1", "PC2"
elif method == "t-SNE":
    if use_precomputed and "tsne_2d" in cache:
        emb = cache["tsne_2d"][mask]
    else:
        emb_all, _meta = get_cached_latent_projection(z_mean, method="tsne", random_state=random_state, cache_id=cache_id)
        emb = emb_all[mask]
    title = f"t-SNE of {latent_dim}D Latent Space ({len(z_mean):,} Validation Digits)"
    xl, yl = "t-SNE 1", "t-SNE 2"
else:
    emb_all, meta = get_cached_latent_projection(z_mean, method="umap", random_state=random_state, cache_id=cache_id)
    emb = emb_all[mask]
    if meta.get("fallback_from") == "umap":
        render_callout("umap-learn is not installed in this environment — displaying PCA fallback.", tone="info")
        xl, yl = "PC1", "PC2"
        title = f"{latent_dim}D Latent Space (UMAP unavailable — PCA fallback)"
    else:
        xl, yl = "UMAP 1", "UMAP 2"
        title = f"UMAP of {latent_dim}D Latent Space (Cached)"

render_section_header("2D Manifold Projection", f"Method: {method}  ·  Run: {run_id}  ·  Hover points to inspect digit cluster separation")
with st.container(border=True):
    st.plotly_chart(make_latent_scatter_chart(emb, labels[mask], title=title, x_label=xl, y_label=yl), width="stretch")

if kl_diag.get("kl_per_dim"):
    render_section_header("Posterior Collapse Diagnostics", f"Per-dimension mean KL divergence (nats) across the {latent_dim}D latent space")
    with st.container(border=True):
        st.plotly_chart(make_kl_per_dim_chart(kl_diag["kl_per_dim"]), width="stretch")
    if collapsed:
        render_callout(f"Potentially collapsed latent dimensions detected: {collapsed}", tone="warning")
    else:
        render_callout(
            f"All {latent_dim} latent dimensions pass the active-unit variance criterion (posterior mean variance > 0.01 across validation encodings). "
            "Note: mean KL divergence (nats, plotted above) is a separate metric and can be near 0.01–0.02 nats even for active units.",
            tone="success",
            title="Healthy Representation",
        )
