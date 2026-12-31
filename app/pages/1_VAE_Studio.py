"""Page 1: Interactive VAE Studio (Reconstruction, Interpolation, Latent Traversal)."""

from __future__ import annotations

import numpy as np
import streamlit as st

from components.shared import (
    get_mnist_splits,
    get_run_mnist_splits,
    get_run_vae_info,
    images_to_grid_png,
    init_page,
    invalidate_run_state,
    render_run_selector,
    verify_and_load_run_vae,
)
from components.theme import (
    render_callout,
    render_flow_diagram,
    render_kpi_row,
    render_page_header,
    render_section_header,
)
from vae_aug.evaluation.generative import compute_mse, compute_psnr, compute_ssim_batch
from vae_aug.generation.sampler import interpolate_latents, reconstruct_images, traverse_latent_dimension

init_page("VAE Studio", page_icon="🎨")

selected_run = render_run_selector(
    label="Select VAE Run",
    filter_fn=lambda r: get_run_vae_info(r) is not None,
    key="vae_studio_run",
    preferred_run_id="corrected_v2_seed42",
)
if selected_run is None:
    st.error("No runs with saved VAE encoder/decoder models found in registry.")
    st.stop()

invalidate_run_state(selected_run["run_id"], "vae_studio_active_run_id", ["vae_trav_dim"])

st.sidebar.markdown("---")
use_mean = st.sidebar.toggle("Deterministic reconstruction (z_mean)", value=True, help="Toggle off to observe stochastic sampling noise.")
seed = st.sidebar.number_input("Seed (when stochastic)", min_value=0, max_value=9999, value=42)

try:
    encoder, decoder, vae_meta = verify_and_load_run_vae(selected_run)
except (FileNotFoundError, ValueError, OSError, RuntimeError) as exc:
    render_callout(
        f"Could not validate or load VAE checkpoints for `{selected_run['run_id']}`: {exc}",
        tone="danger",
        title="Checkpoint Load Error",
    )
    st.stop()

enc_hash = vae_meta["encoder_sha256_prefix"]
dec_hash = vae_meta["decoder_sha256_prefix"]
latent_dim = int(vae_meta["latent_dim"])

render_page_header(
    title="VAE Studio",
    subtitle=f"Inspect encoder-decoder reconstructions, interpolate smoothly across the {latent_dim}D manifold, and probe single latent axes.",
    eyebrow=f"MODEL INSPECTION · {selected_run['run_id']} · {latent_dim}D",
    badge_key=selected_run.get("integrity_badge"),
)

if vae_meta["hash_status"] == "METADATA_MISSING":
    render_callout(
        f"Checkpoint hash metadata is missing for role(s) {vae_meta['missing_hash_roles']} in this manifest. Loaded in legacy compatibility mode (integrity not verified against manifest).",
        tone="warning",
        title="Hash Metadata Missing",
    )

with st.expander("Architecture & Checkpoint Metadata", expanded=False):
    render_flow_diagram([
        "Input (28×28×1)",
        "Conv2D(32, s=2)",
        "Conv2D(64, s=2)",
        "Dense(128)",
        f"μ, log σ² ({latent_dim}D)",
        "Dense(7×7×64)",
        "DeConv(64→32)",
        "Sigmoid (28×28×1)",
    ])
    c1, c2, c3 = st.columns(3)
    c1.caption(f"**Enc / Dec SHA-256:** `{enc_hash}` / `{dec_hash}` ({vae_meta['hash_status']})")
    c2.caption(f"**Split:** {selected_run.get('split', '—')}")
    c3.caption(f"**Latent Dimension:** `{latent_dim}D` · Loss: Spatial-sum BCE + KL")

try:
    splits = get_run_mnist_splits(selected_run)
except ValueError as exc:
    if selected_run.get("integrity_badge") == "LEGACY_CONFOUNDED":
        render_callout(
            f"{exc} Showing a reference 54k/6k stratified validation split for visual inspection only.",
            tone="warning",
            title="Legacy Split Metadata Unavailable",
        )
        splits = get_mnist_splits(val_size=6000, seed=42, stratify=True)
    else:
        render_callout(str(exc), tone="danger", title="Invalid Run Split Metadata")
        st.stop()
x_val, y_val = splits["x_val"], splits["y_val"]

tab1, tab2, tab3 = st.tabs(["Original vs. Reconstructed", "Latent Interpolation", "Latent Dimension Traversal"])

with tab1:
    ctrl1, ctrl2, ctrl3 = st.columns([2, 1.5, 2])
    n_samples = ctrl1.slider("Number of validation images", 4, 20, 10)
    digit_filter = ctrl2.selectbox("Filter by digit", ["All"] + [str(i) for i in range(10)], index=0)
    if digit_filter != "All":
        mask = y_val == int(digit_filter)
        pool_x, pool_y = x_val[mask], y_val[mask]
    else:
        pool_x, pool_y = x_val, y_val
    offset = ctrl3.slider("Sample offset", 0, max(0, len(pool_x) - n_samples), 0)

    batch_x = pool_x[offset : offset + n_samples]
    recon, _mu, _lv = reconstruct_images(encoder, decoder, batch_x, use_mean=use_mean, seed=int(seed))

    mse = compute_mse(batch_x, recon)
    psnr = compute_psnr(batch_x, recon)
    ssim = compute_ssim_batch(batch_x, recon)
    finite_psnr = psnr[np.isfinite(psnr)]

    render_kpi_row([
        {"label": "Batch Mean MSE", "value": f"{float(np.mean(mse)):.5f}", "delta": "Pixel squared error"},
        {"label": "Batch Mean PSNR", "value": f"{float(np.mean(finite_psnr)):.2f} dB" if len(finite_psnr) else "∞", "delta": "Higher is sharper", "tone": "good"},
        {"label": "Batch Mean SSIM", "value": f"{float(np.mean(ssim)):.4f}", "delta": "Structural similarity", "tone": "good"},
        {"label": "Inference Mode", "value": "z_mean" if use_mean else f"z (seed {int(seed)})", "delta": "Deterministic" if use_mean else "Stochastic"},
    ])

    render_section_header("Side-by-Side Comparison", "Top row: original MNIST validation digits  ·  Bottom row: VAE reconstructions")
    with st.container(border=True):
        combined = np.concatenate([batch_x, recon], axis=0)
        st.image(images_to_grid_png(combined, cols=n_samples, scale=3), width="stretch")

with tab2:
    col_a, col_b, col_c, col_d = st.columns(4)
    idx_a = col_a.number_input("Start image index (val)", 0, len(x_val) - 1, 0)
    idx_b = col_b.number_input("End image index (val)", 0, len(x_val) - 1, 1)
    mode = col_c.selectbox("Interpolation mode", ["linear", "slerp"])
    steps = col_d.slider("Steps", 5, 20, 10)

    imgs_interp, _ = interpolate_latents(encoder, decoder, x_val[int(idx_a)], x_val[int(idx_b)], steps=steps, mode=mode)
    render_section_header("Manifold Transition", f"Digit {int(y_val[int(idx_a)])} → Digit {int(y_val[int(idx_b)])} via {mode.upper()} interpolation")
    with st.container(border=True):
        st.image(images_to_grid_png(imgs_interp, cols=steps, scale=3), width="stretch")

with tab3:
    t1, t2, t3, t4 = st.columns(4)
    base_idx = t1.number_input("Base val image index", 0, len(x_val) - 1, 5)
    dim = t2.slider("Latent dimension (z_i)", 0, max(0, latent_dim - 1), 0, key="vae_trav_dim") if latent_dim > 1 else 0
    span = t3.slider("Sweep range (±σ)", 1.0, 5.0, 3.0, step=0.5)
    t_steps = t4.slider("Traversal steps", 5, 15, 11)

    _r, base_mu, _lv = reconstruct_images(encoder, decoder, x_val[int(base_idx) : int(base_idx) + 1], use_mean=True)
    trav_imgs, vals = traverse_latent_dimension(decoder, base_mu[0], dim=dim, min_val=-span, max_val=span, steps=t_steps)
    render_section_header("Single-Axis Traversal", f"Base digit {int(y_val[int(base_idx)])}  ·  z[{dim}] swept from {vals[0]:.2f} to {vals[-1]:.2f}")
    with st.container(border=True):
        st.image(images_to_grid_png(trav_imgs, cols=t_steps, scale=3), width="stretch")
