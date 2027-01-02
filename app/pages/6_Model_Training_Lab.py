"""Page 6: Guardrailed Model Training Lab (writes strictly under runs/<run_id>/)."""

from __future__ import annotations

from typing import List
import streamlit as st

from components.shared import get_registry, init_page
from components.theme import render_callout, render_page_header, render_section_header
from vae_aug.config import TrainingDisabledError, is_training_enabled, load_platform_config
from vae_aug.pipelines.runner import run_controlled_experiment
from vae_aug.registry.manager import LockAcquisitionError, validate_run_prefix, write_registry_index


def parse_and_validate_seeds(seeds_str: str) -> List[int]:
    """Parses comma-separated integer seeds and rejects empty, malformed, invalid, or duplicate values."""
    if not isinstance(seeds_str, str) or not seeds_str.strip():
        raise ValueError("Please provide at least one integer random seed (e.g. 42, 123, 2024).")
    raw_tokens = seeds_str.split(",")
    if not any(raw.strip() for raw in raw_tokens):
        raise ValueError("Please provide at least one integer random seed (e.g. 42, 123, 2024).")
    tokens: List[str] = []
    for raw in raw_tokens:
        tok = raw.strip()
        if not tok:
            raise ValueError(
                f"Malformed seeds list {seeds_str!r}: empty token around comma. "
                "Use comma-separated integers such as '42' or '42, 123'."
            )
        tokens.append(tok)
    parsed: List[int] = []
    for tok in tokens:
        try:
            parsed.append(int(tok))
        except ValueError as exc:
            raise ValueError(f"Invalid seed {tok!r}: seeds must be comma-separated integers.") from exc
    if len(set(parsed)) != len(parsed):
        raise ValueError(f"Duplicate seeds are not allowed: {parsed}.")
    return parsed


def infer_mode_label(smoke_test: bool, seeds_str: str) -> str:
    """Derives run mode label from validated seed count instead of raw comma presence."""
    if smoke_test:
        return "Smoke Test"
    try:
        parsed = parse_and_validate_seeds(seeds_str)
    except ValueError:
        return "Invalid Seeds"
    return "Multi-Seed" if len(parsed) > 1 else "Single-Seed"


def execute_training_request(
    *,
    cfg,
    seeds: List[int],
    variants: List[str],
    run_prefix: str,
    smoke_test: bool,
    step_matched: bool,
    use_best_val_checkpoint: bool,
    use_full_pool: bool,
    balance_per_class: bool,
    confidence_threshold: float,
    vae_epochs: int,
    cnn_epochs: int,
    syn_per_class: int,
    progress_cb=None,
    runner_fn=run_controlled_experiment,
    indexer_fn=write_registry_index,
):
    """Runs an isolated experiment with safe indexing and explicit failure propagation."""
    res = runner_fn(
        cfg=cfg,
        seeds=seeds,
        variants=variants,
        run_prefix=run_prefix,
        smoke_test=smoke_test,
        step_matched=step_matched,
        use_best_val_checkpoint=use_best_val_checkpoint,
        use_full_pool=use_full_pool,
        balance_per_class=balance_per_class,
        confidence_threshold=confidence_threshold,
        vae_epochs_override=int(vae_epochs),
        cnn_epochs_override=int(cnn_epochs),
        synthetic_per_class_override=int(syn_per_class),
        auto_index=False,
        progress_cb=progress_cb,
    )
    if res.get("manifest", {}).get("status") != "COMPLETED":
        raise RuntimeError(
            f"Run did not complete cleanly (status={res.get('manifest', {}).get('status')!r})."
        )
    index_error = None
    try:
        indexer_fn()
    except Exception as idx_exc:
        index_error = f"{type(idx_exc).__name__}: {idx_exc}"
    if index_error:
        res = {**res, "index_error": index_error}
    return res


init_page("Model Training Lab", page_icon="🧪")

cfg = load_platform_config()
training_enabled = is_training_enabled()
is_running = bool(st.session_state.get("training_in_progress", False))

render_page_header(
    title="Model Training Lab",
    subtitle="Launch isolated, deterministic single- or multi-seed experiments strictly inside runs/<run_id>/.",
    eyebrow="EXPERIMENT ORCHESTRATION · GUARDRAILED",
)

if not training_enabled:
    render_callout(
        "Training is disabled in read-only deployment mode (ENABLE_TRAINING=false). "
        "To run isolated local experiments, set ENABLE_TRAINING=true and restart the application.",
        tone="warning",
        title="Read-Only Deployment Mode",
    )

render_callout(
    "Full CPU training can take several minutes. Keep Smoke Test Mode enabled to validate configs rapidly. Historical outputs/ is strictly protected and never written.",
    tone="warning",
    title="Compute & Isolation Notice",
)

if is_running:
    render_callout(
        "A training run is currently active. Please wait for it to finish before starting another run.",
        tone="info",
        title="Run In Progress",
    )

with st.container(border=True):
    with st.form("training_form"):
        render_section_header("Run Configuration", "Define experiment identity, variants, and random seeds")
        col1, col2 = st.columns(2)
        with col1:
            run_prefix = st.text_input("Run Name Prefix", value="lab_exp")
            smoke_test = st.checkbox("Smoke Test Mode (600 train, 1 epoch, fast)", value=True)
            variants = st.multiselect("Variants to Train", ["A", "B", "C", "D", "E"], default=["A", "B", "C"])
            seeds_str = st.text_input("Random Seeds (comma-separated)", value=str(cfg.random_seed))
        with col2:
            vae_epochs = st.number_input("VAE Epochs", 1, 50, int(cfg.vae.epochs))
            cnn_epochs = st.number_input("CNN Epochs", 1, 30, int(cfg.cnn.epochs))
            syn_per_class = st.number_input("Synthetic Samples / Class", 5, 1000, int(cfg.sampling.synthetic_per_class))
            conf_thr = st.slider("Confidence Filter Threshold", 0.10, 0.99, float(cfg.filtering.confidence_threshold), step=0.05)

        render_section_header("Scientific Controls", "Toggle fairness, diversity, and validation safeguards")
        o1, o2, o3, o4 = st.columns(4)
        step_matched = o1.checkbox("Step-Matched Budget", value=bool(cfg.cnn.step_matched))
        best_val_ckpt = o2.checkbox("Best-Val Checkpointing", value=bool(cfg.cnn.use_best_val_checkpoint))
        full_pool = o3.checkbox("Full Real Pool (>500/class)", value=bool(cfg.sampling.use_full_pool))
        balance_filter = o4.checkbox("Balance Filtered Classes", value=bool(cfg.filtering.balance_per_class))

        mode_label = infer_mode_label(smoke_test, seeds_str)
        st.caption(
            f"Configured defaults from YAML — VAE: `{cfg.vae.latent_dim}D`, `β={cfg.vae.beta:g}`, `epochs={cfg.vae.epochs}` · "
            f"CNN: `epochs={cfg.cnn.epochs}`, `batch={cfg.cnn.batch_size}` · Filter: `τ={cfg.filtering.confidence_threshold:.2f}` · Mode: **{mode_label}**"
        )

        st.markdown("---")
        confirm = st.checkbox(
            "I confirm this run writes only to a new `runs/` directory and leaves `outputs/` untouched.",
            disabled=not training_enabled,
        )
        submitted = st.form_submit_button(
            "Launch Isolated Run",
            type="primary",
            disabled=(is_running or not training_enabled),
        )

if submitted:
    st.session_state.pop("last_training_result", None)
    st.session_state.pop("last_training_error", None)
    if not training_enabled:
        render_callout(
            "Submission blocked: training is disabled in read-only deployment mode (ENABLE_TRAINING=false).",
            tone="danger",
            title="Read-Only Mode",
        )
    elif is_running:
        render_callout("Submission blocked: another training run is currently in progress.", tone="warning", title="Duplicate Submission Prevented")
    elif not confirm:
        render_callout("Please tick the confirmation checkbox before launching training.", tone="danger", title="Confirmation Required")
    elif not variants:
        render_callout("Select at least one variant (A–E) to train.", tone="danger", title="Invalid Selection")
    else:
        try:
            safe_prefix = validate_run_prefix(run_prefix.strip() or "lab_exp")
            seeds = parse_and_validate_seeds(seeds_str)
        except ValueError as input_exc:
            st.session_state["last_training_error"] = {"status": "INVALID_INPUT", "message": str(input_exc)}
            err_title = "Invalid Run Prefix" if "prefix" in str(input_exc).lower() else "Invalid Seeds"
            render_callout(str(input_exc), tone="danger", title=err_title)
            st.stop()

        progress = st.progress(0.0, text="Initializing isolated run...")

        def _cb(msg: str, pct: float):
            progress.progress(min(max(pct, 0.0), 1.0), text=msg)

        st.session_state["training_in_progress"] = True
        try:
            res = execute_training_request(
                cfg=cfg,
                seeds=seeds,
                variants=variants,
                run_prefix=safe_prefix,
                smoke_test=smoke_test,
                step_matched=step_matched,
                use_best_val_checkpoint=best_val_ckpt,
                use_full_pool=full_pool,
                balance_per_class=balance_filter,
                confidence_threshold=conf_thr,
                vae_epochs=int(vae_epochs),
                cnn_epochs=int(cnn_epochs),
                syn_per_class=int(syn_per_class),
                progress_cb=_cb,
            )
            get_registry.clear()
            schema_ver = res["manifest"].get("schema_version", "unknown")
            st.session_state["last_training_result"] = {
                "status": res["manifest"].get("status", "COMPLETED"),
                "run_id": res["manifest"].get("run_id", ""),
                "run_dir": str(res["run_dir"]),
                "index_error": res.get("index_error"),
            }
            progress.progress(1.0, text="Run COMPLETED")
            render_callout(
                f"Status: COMPLETED — saved isolated v{schema_ver} manifest and per-seed artifacts to {res['run_dir']}.",
                tone="success",
                title="Training Complete",
            )
            if res.get("index_error"):
                render_callout(
                    f"Run completed and saved, but registry indexing reported: {res['index_error']}",
                    tone="warning",
                    title="Registry Index Warning",
                )
            st.dataframe(res["summary_df"], width="stretch", hide_index=True)
        except TrainingDisabledError as disabled_exc:
            st.session_state["last_training_error"] = {
                "status": "DISABLED",
                "type": type(disabled_exc).__name__,
                "message": str(disabled_exc),
            }
            progress.progress(0.0, text="Training disabled (read-only mode)")
            render_callout(str(disabled_exc), tone="danger", title="Read-Only Deployment Mode")
        except LockAcquisitionError as lock_exc:
            st.session_state["last_training_error"] = {
                "status": "LOCKED",
                "type": type(lock_exc).__name__,
                "message": str(lock_exc),
            }
            progress.progress(0.0, text="Another run is active")
            render_callout(
                "Another training run is currently holding the cross-process lock. Wait for it to finish before launching a new run.",
                tone="warning",
                title="Training Already Active",
            )
        except Exception as exc:
            st.session_state["last_training_error"] = {
                "status": "FAILED",
                "type": type(exc).__name__,
                "message": str(exc),
            }
            progress.progress(0.0, text="Run FAILED")
            render_callout(
                f"Status: FAILED ({type(exc).__name__}: {exc}). No incomplete run has been marked successful.",
                tone="danger",
                title="Training Failed",
            )
        finally:
            st.session_state["training_in_progress"] = False
