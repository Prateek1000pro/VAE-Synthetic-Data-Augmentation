"""Page 3: Synthetic Handwritten Digit Generator with parameter fingerprinting & cached latents."""

from __future__ import annotations

import hashlib
import html
import json
import streamlit as st

from components.shared import (
    arrays_to_npz_bytes,
    get_per_class_latent_pool,
    get_run_per_class_latent_pool,
    get_run_vae_info,
    images_to_grid_png,
    init_page,
    invalidate_run_state,
    render_run_selector,
    verify_and_load_run_vae,
)
from components.theme import render_callout, render_kpi_row, render_page_header, render_section_header
from vae_aug.generation.sampler import generate_from_cached_latents, sample_from_prior

init_page("Synthetic Generator", page_icon="✨")


def _fingerprint(params: dict) -> str:
    payload = json.dumps(params, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


selected_run = render_run_selector(
    label="Select VAE Run",
    filter_fn=lambda r: get_run_vae_info(r) is not None,
    key="synth_gen_run",
    preferred_run_id="corrected_v2_seed42",
)
if selected_run is None:
    st.error("No runs with saved VAE encoder/decoder models found in registry.")
    st.stop()

invalidate_run_state(
    selected_run["run_id"],
    "synth_gen_active_run_id",
    ["gen_imgs", "gen_lbls", "gen_fingerprint", "gen_params", "prior_imgs", "prior_latents", "prior_fingerprint"],
)

render_page_header(
    title="Synthetic Generator",
    subtitle="Deterministic, parameter-fingerprinted digit synthesis from cached per-class latent pools or the Gaussian prior.",
    eyebrow=f"GENERATION STUDIO · {selected_run['run_id']}",
    badge_key=selected_run.get("integrity_badge"),
)

st.sidebar.markdown("---")
mode = st.sidebar.radio("Generation Mode", ["Class-Conditioned (Latent Perturbation)", "Random Prior N(0, σ²I)"])
seed = int(st.sidebar.number_input("Random Seed", 0, 99999, 42))

try:
    _encoder, decoder, vae_meta = verify_and_load_run_vae(selected_run)
except (FileNotFoundError, ValueError, OSError, RuntimeError) as exc:
    render_callout(
        f"Could not validate or load VAE checkpoints for `{selected_run['run_id']}`: {exc}",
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
enc_hash = vae_meta["pair_cache_key"]
latent_dim = int(vae_meta["latent_dim"])

if mode.startswith("Class-Conditioned"):
    digits = sorted(st.sidebar.multiselect("Digits to generate", list(range(10)), default=list(range(10))))
    per_class = int(st.sidebar.slider("Samples per class", 1, 50, 10))
    noise_std = float(st.sidebar.slider("Latent perturbation σ", 0.0, 2.0, 0.5, step=0.05))
    use_full_pool = bool(st.sidebar.toggle("Use full real training pool (~5,400/class)", value=True, help="Uncheck for legacy 500/class cap."))

    if not digits:
        render_callout("Select at least one digit class in the sidebar to generate samples.", tone="warning")
        st.stop()

    params = {
        "run_id": selected_run["run_id"],
        "encoder_hash": enc_hash,
        "mode": "class_conditioned",
        "digits": digits,
        "per_class": per_class,
        "noise_std": round(noise_std, 4),
        "seed": seed,
        "use_full_pool": use_full_pool,
    }
    fp = _fingerprint(params)

    action_l, action_r = st.columns([1.4, 3.6])
    force_regen = action_l.button("Regenerate Samples", type="primary")
    action_r.markdown(f'<div style="padding-top:0.55rem;"><span class="vl-mono-pill">fingerprint: {html.escape(fp)}</span></div>', unsafe_allow_html=True)

    # Regenerate whenever ANY parameter fingerprint changes (eliminates stale state!)
    if force_regen or st.session_state.get("gen_fingerprint") != fp:
        try:
            class_latents = get_run_per_class_latent_pool(selected_run, enc_path, dec_path, enc_hash)
        except ValueError as exc:
            if selected_run.get("integrity_badge") == "LEGACY_CONFOUNDED":
                render_callout(
                    f"{exc} Encoding reference 54k/6k stratified training pool for visual exploration only.",
                    tone="warning",
                    title="Legacy Split Metadata Unavailable",
                )
                class_latents = get_per_class_latent_pool(enc_path, dec_path, enc_hash, val_size=6000, seed=42, stratify=True)
            else:
                render_callout(str(exc), tone="danger", title="Invalid Run Split Metadata")
                st.stop()
        imgs, lbls = generate_from_cached_latents(
            decoder=decoder,
            class_latents=class_latents,
            samples_per_class=per_class,
            noise_stddev=noise_std,
            seed=seed,
            use_full_pool=use_full_pool,
            target_classes=digits,
        )
        st.session_state["gen_imgs"] = imgs
        st.session_state["gen_lbls"] = lbls
        st.session_state["gen_fingerprint"] = fp
        st.session_state["gen_params"] = params

    imgs, lbls = st.session_state["gen_imgs"], st.session_state["gen_lbls"]
    render_kpi_row([
        {"label": "Generated Samples", "value": f"{len(imgs):,}", "delta": f"{len(digits)} classes × {per_class}"},
        {"label": "Source Latent Pool", "value": "Full (~5.4k/cls)" if use_full_pool else "Legacy (500/cls)", "delta": "Cached z_mean", "tone": "good" if use_full_pool else "warn"},
        {"label": "Perturbation Stddev (σ)", "value": f"{noise_std:.2f}", "delta": "Gaussian noise"},
        {"label": "Random Seed", "value": str(seed), "delta": "Isolated NumPy RNG"},
    ])

    render_section_header("Generated Image Gallery", f"Auto-synced with sidebar controls  ·  SHA-256 fingerprint {fp}")
    with st.container(border=True):
        cols = min(per_class, 10)
        png_bytes = images_to_grid_png(imgs, cols=cols, scale=3)
        st.image(png_bytes, width="stretch")

    d1, d2 = st.columns(2)
    d1.download_button("Download Grid (PNG)", png_bytes, file_name=f"synthetic_{fp}.png", mime="image/png")
    d2.download_button(
        "Download Arrays (NPZ)",
        arrays_to_npz_bytes(images=imgs, labels=lbls),
        file_name=f"synthetic_{fp}.npz",
        mime="application/octet-stream",
    )
else:
    n_samples = int(st.sidebar.slider("Number of samples", 4, 100, 25))
    prior_std = float(st.sidebar.slider("Prior stddev σ", 0.2, 2.5, 1.0, step=0.1))
    params = {
        "run_id": selected_run["run_id"],
        "encoder_hash": enc_hash,
        "latent_dim": latent_dim,
        "mode": "prior",
        "n_samples": n_samples,
        "prior_std": round(prior_std, 4),
        "seed": seed,
    }
    fp = _fingerprint(params)

    action_l, action_r = st.columns([1.4, 3.6])
    force_prior = action_l.button("Regenerate Prior Samples", type="primary")
    action_r.markdown(f'<div style="padding-top:0.55rem;"><span class="vl-mono-pill">fingerprint: {html.escape(fp)}</span></div>', unsafe_allow_html=True)

    if force_prior or st.session_state.get("prior_fingerprint") != fp:
        imgs, latents = sample_from_prior(decoder, num_samples=n_samples, latent_dim=latent_dim, stddev=prior_std, seed=seed)
        st.session_state["prior_imgs"] = imgs
        st.session_state["prior_latents"] = latents
        st.session_state["prior_fingerprint"] = fp

    imgs, latents = st.session_state["prior_imgs"], st.session_state["prior_latents"]
    render_kpi_row([
        {"label": "Generated Samples", "value": f"{len(imgs):,}", "delta": "Unconditioned prior"},
        {"label": "Prior Stddev σ", "value": f"{prior_std:.1f}", "delta": "N(0, σ²I)"},
        {"label": "Random Seed", "value": str(seed), "delta": "Isolated NumPy RNG"},
    ])
    render_section_header("Random Prior Gallery", f"Decoded from isotropic Gaussian latent draws  ·  fingerprint {fp}")
    with st.container(border=True):
        png_bytes = images_to_grid_png(imgs, cols=min(n_samples, 10), scale=3)
        st.image(png_bytes, width="stretch")
    d1, d2 = st.columns(2)
    d1.download_button("Download Prior Grid (PNG)", png_bytes, file_name=f"prior_{fp}.png", mime="image/png")
    d2.download_button(
        "Download Arrays (NPZ)",
        arrays_to_npz_bytes(images=imgs, latents=latents),
        file_name=f"prior_{fp}.npz",
        mime="application/octet-stream",
    )
