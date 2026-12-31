"""Page 6: Guardrailed Model Training Lab (writes strictly under runs/<run_id>/)."""

from __future__ import annotations

import streamlit as st

from components.shared import get_registry, init_page
from components.theme import render_callout, render_page_header, render_section_header
from vae_aug.config import load_platform_config
from vae_aug.pipelines.runner import run_controlled_experiment
from vae_aug.registry.manager import write_registry_index

init_page("Model Training Lab", page_icon="🧪")

render_page_header(
    title="Model Training Lab",
    subtitle="Launch isolated, deterministic single- or multi-seed experiments strictly inside runs/<run_id>/.",
    eyebrow="EXPERIMENT ORCHESTRATION · GUARDRAILED",
    badge_key="SINGLE_SEED_PLATFORM",
)

render_callout(
    "Full CPU training can take several minutes. Keep Smoke Test Mode enabled to validate configs rapidly. Historical outputs/ is strictly protected and never written.",
    tone="warning",
    title="Compute & Isolation Notice",
)

cfg = load_platform_config()

with st.container(border=True):
    with st.form("training_form"):
        render_section_header("Run Configuration", "Define experiment identity, variants, and random seeds")
        col1, col2 = st.columns(2)
        with col1:
            run_prefix = st.text_input("Run Name Prefix", value="lab_exp")
            smoke_test = st.checkbox("Smoke Test Mode (600 train, 1 epoch, fast)", value=True)
            variants = st.multiselect("Variants to Train", ["A", "B", "C", "D", "E"], default=["A", "B", "C"])
            seeds_str = st.text_input("Random Seeds (comma-separated)", value="42")
        with col2:
            vae_epochs = st.number_input("VAE Epochs", 1, 50, 10)
            cnn_epochs = st.number_input("CNN Epochs", 1, 30, 5)
            syn_per_class = st.number_input("Synthetic Samples / Class", 5, 1000, 500)
            conf_thr = st.slider("Confidence Filter Threshold", 0.10, 0.99, 0.80, step=0.05)

        render_section_header("Scientific Controls", "Toggle fairness, diversity, and validation safeguards")
        o1, o2, o3, o4 = st.columns(4)
        step_matched = o1.checkbox("Step-Matched Budget", value=True)
        best_val_ckpt = o2.checkbox("Best-Val Checkpointing", value=True)
        full_pool = o3.checkbox("Full Real Pool (>500/class)", value=True)
        balance_filter = o4.checkbox("Balance Filtered Classes", value=False)

        st.markdown("---")
        confirm = st.checkbox("I confirm this run writes only to a new `runs/` directory and leaves `outputs/` untouched.")
        submitted = st.form_submit_button("Launch Isolated Run", type="primary")

if submitted:
    if not confirm:
        render_callout("Please tick the confirmation checkbox before launching training.", tone="danger", title="Confirmation Required")
    elif not variants:
        render_callout("Select at least one variant (A–E) to train.", tone="danger", title="Invalid Selection")
    else:
        try:
            seeds = [int(s.strip()) for s in seeds_str.split(",") if s.strip()]
        except ValueError:
            render_callout("Seeds must be comma-separated integers (e.g. 42, 123, 2024).", tone="danger", title="Invalid Seeds")
            st.stop()

        progress = st.progress(0.0, text="Initializing isolated run...")

        def _cb(msg: str, pct: float):
            progress.progress(min(max(pct, 0.0), 1.0), text=msg)

        res = run_controlled_experiment(
            cfg=cfg,
            seeds=seeds,
            variants=variants,
            run_prefix=run_prefix,
            smoke_test=smoke_test,
            step_matched=step_matched,
            use_best_val_checkpoint=best_val_ckpt,
            use_full_pool=full_pool,
            balance_per_class=balance_filter,
            confidence_threshold=conf_thr,
            vae_epochs_override=int(vae_epochs),
            cnn_epochs_override=int(cnn_epochs),
            synthetic_per_class_override=int(syn_per_class),
            progress_cb=_cb,
        )
        write_registry_index()
        get_registry.clear()
        render_callout(f"Run complete! Saved isolated v1.1 manifest and per-seed artifacts to {res['run_dir']}.", tone="success", title="Training Complete")
        st.dataframe(res["summary_df"], width="stretch", hide_index=True)
