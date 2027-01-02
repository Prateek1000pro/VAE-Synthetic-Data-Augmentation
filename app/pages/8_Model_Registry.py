"""Page 8: Model Version Registry, SHA-256 Fingerprints & Baseline Integrity Verification."""

from __future__ import annotations

from pathlib import Path
import pandas as pd
import streamlit as st

from components.shared import REPO_ROOT, get_registry, init_page, render_badge
from components.theme import render_callout, render_kpi_row, render_page_header, render_section_header
from vae_aug.config import load_runtime_env_config
from vae_aug.health import build_health_report
from vae_aug.registry.manager import verify_baseline_manifest, write_registry_index


@st.cache_data(ttl=60, max_entries=4, show_spinner=False)
def _get_lightweight_health(repo_root_str: str, environment: str, training_enabled: bool) -> dict:
    """Cached lightweight deployment health report keyed by runtime mode (never runs SHA-256)."""
    _ = (environment, training_enabled)
    return build_health_report(repo_root=Path(repo_root_str), verify_hashes=False)


init_page("Model Registry", page_icon="🗂️")

render_page_header(
    title="Model Registry",
    subtitle="Versioned inventory of archived & new models, SHA-256 checksums, metadata diffs, and baseline freeze integrity.",
    eyebrow="GOVERNANCE & PROVENANCE · REGISTRY",
)

registry = get_registry()
runs = registry.get("runs", [])
total_models = sum(len(r.get("models", [])) for r in runs)
archived_cnt = sum(1 for r in runs if r.get("read_only", False))

render_kpi_row([
    {"label": "Registered Runs", "value": str(len(runs)), "delta": f"{archived_cnt} archived · {len(runs) - archived_cnt} new"},
    {"label": "Tracked Models", "value": str(total_models), "delta": "SHA-256 fingerprinted", "tone": "good"},
    {"label": "Index Schema", "value": f"v{registry.get('schema_version', '1.0')}", "delta": "registry/index.json"},
])

runtime_env = load_runtime_env_config()
training_enabled = runtime_env.enable_training
c_top1, c_top2 = st.columns(2)
if c_top1.button("Refresh Registry Index", type="primary", disabled=not training_enabled):
    try:
        write_registry_index(repo_root=REPO_ROOT)
        get_registry.clear()
        _get_lightweight_health.clear()
        st.session_state.pop("page8_verified_health", None)
    except (OSError, ValueError, RuntimeError) as exc:
        render_callout(f"Failed to refresh `registry/index.json`: {exc}", tone="danger", title="Registry Refresh Failed")
    else:
        render_callout("Refreshed `registry/index.json` (read-only scan of outputs/ and runs/).", tone="success")
if not training_enabled:
    c_top1.caption("Registry refresh disabled in read-only deployment mode.")

if c_top2.button("Verify Frozen Baseline SHA-256"):
    try:
        report = verify_baseline_manifest(repo_root=REPO_ROOT)
    except (FileNotFoundError, ValueError) as exc:
        render_callout(str(exc), tone="danger", title="Integrity Check Error")
    else:
        if report["ok"] and not report["approved_modified"]:
            render_callout(
                f"All {report['total_files']} baseline files match their Phase 0 SHA-256 checksums!",
                tone="success",
                title="Integrity Verified",
            )
        elif report["ok"]:
            approved_list = ", ".join(report["approved_modified"])
            render_callout(
                f"{report['unchanged_count']}/{report['total_files']} baseline files match Phase 0 SHA-256 checksums. "
                f"Approved modifications: {approved_list}. Zero unexpected edits or missing files.",
                tone="info",
                title="Research Integrity Verified",
            )
            if report.get("approved_reasons"):
                with st.expander("Approved Baseline Modification Rationale", expanded=False):
                    for path_key, reason in report["approved_reasons"].items():
                        st.markdown(f"- `{path_key}`: {reason}")
        else:
            render_callout(
                f"Missing: {len(report['missing'])} | Unexpectedly modified: {len(report['unexpected_modified'])} | "
                f"Hash errors: {len(report['hash_errors'])}",
                tone="danger",
                title="Integrity Mismatch",
            )
            if report["missing"]:
                st.write("Missing:", report["missing"])
            if report["unexpected_modified"]:
                st.write("Unexpectedly modified:", report["unexpected_modified"])
            if report["hash_errors"]:
                st.write("Hash errors:", report["hash_errors"])

diagnostics = registry.get("discovery_diagnostics", [])
if diagnostics:
    with st.expander(f"Registry Discovery Diagnostics ({len(diagnostics)} skipped)", expanded=False):
        st.dataframe(pd.DataFrame(diagnostics), width="stretch", hide_index=True)

with st.expander("Deployment Health & Artifact Readiness (Lightweight, No TF Load)", expanded=False):
    health = _get_lightweight_health(str(REPO_ROOT), runtime_env.environment, runtime_env.enable_training)
    st.caption("Cached Lightweight Status (no SHA-256) · TTL 60s")
    hc1, hc2, hc3, hc4 = st.columns(4)
    hc1.metric("App Status", health["app_status"].upper())
    hc2.metric("Artifact Status", health["artifact_status"].upper())
    hc3.metric("Mode", "Training" if health["training_enabled"] else "Read-Only")
    mnist_status = str((health.get("mnist_cache") or {}).get("status", "unknown")).upper()
    hc4.metric("MNIST Cache", mnist_status)
    if health["missing_models"] or health["missing_data"] or health["hash_mismatches"]:
        st.warning(
            f"Missing models: {len(health['missing_models'])} | "
            f"Missing data: {len(health['missing_data'])} | "
            f"Hash mismatches: {len(health['hash_mismatches'])}"
        )

    if st.button("Run Health Check with SHA-256", key="health_run_sha256_btn"):
        st.session_state["page8_verified_health"] = build_health_report(
            repo_root=REPO_ROOT, verify_hashes=True
        )

    verified_health = st.session_state.get("page8_verified_health")
    if isinstance(verified_health, dict):
        v_mismatches = len(verified_health.get("hash_mismatches") or [])
        v_data_ok = int(verified_health.get("data_hashes_verified_count", 0))
        v_data_untracked = int(verified_health.get("data_hashes_untracked_count", 0))
        v_tone = "success" if v_mismatches == 0 and verified_health.get("artifact_status") == "ready" else "danger"
        render_callout(
            f"Latest explicit SHA-256 check ({verified_health.get('checked_at_utc', 'unknown')}): "
            f"status={str(verified_health.get('artifact_status', 'unknown')).upper()}, "
            f"mismatches={v_mismatches}, "
            f"data hashes verified={v_data_ok}, untracked={v_data_untracked}.",
            tone=v_tone,
            title="Latest Explicit SHA-256 Verification",
        )

    feat_rows = [
        {"Feature": k, "Available": "Yes" if v["available"] else "No", "Reason": v["reason"] or "Ready"}
        for k, v in health["feature_availability"].items()
    ]
    st.dataframe(
        pd.DataFrame(feat_rows),
        width="stretch",
        hide_index=True,
        column_config={
            "Feature": st.column_config.TextColumn("Feature", width="medium"),
            "Available": st.column_config.TextColumn("Available", width="small"),
            "Reason": st.column_config.TextColumn("Reason", width="large"),
        },
    )

render_section_header("Registered Experiment Versions", "Expand any run to inspect model weights, sizes, hashes, and configs")
for r in runs:
    with st.expander(f"{r['display_name']}  ·  `{r['run_id']}`"):
        head_l, head_r = st.columns([3, 1.5])
        with head_l:
            st.caption(f"**Source:** `{r['source_dir']}`  ·  **Read-Only:** `{r.get('read_only', False)}`  ·  **Split:** {r.get('split', 'custom')}")
        with head_r:
            render_badge(r.get("integrity_badge", ""))
        if r.get("models"):
            st.dataframe(pd.DataFrame(r["models"]), width="stretch", hide_index=True)
        if r.get("config"):
            st.markdown("**Experiment Config JSON**")
            st.json(r["config"])

render_section_header("Side-by-Side Run Comparison", "Quickly diff key metadata across any two registered runs")
if len(runs) >= 2:
    ids = [r["run_id"] for r in runs]
    sel_l, sel_r = st.columns(2)
    a_id = sel_l.selectbox("Run A", ids, index=0)
    b_id = sel_r.selectbox("Run B", ids, index=min(1, len(ids) - 1))
    ra = next(r for r in runs if r["run_id"] == a_id)
    rb = next(r for r in runs if r["run_id"] == b_id)
    ca, cb = st.columns(2)
    with ca:
        with st.container(border=True):
            st.markdown(f"**{a_id}**")
            render_badge(ra.get("integrity_badge", ""))
            st.json({"seed": ra.get("seed"), "split": ra.get("split"), "read_only": ra.get("read_only", False), "models": len(ra.get("models", []))})
    with cb:
        with st.container(border=True):
            st.markdown(f"**{b_id}**")
            render_badge(rb.get("integrity_badge", ""))
            st.json({"seed": rb.get("seed"), "split": rb.get("split"), "read_only": rb.get("read_only", False), "models": len(rb.get("models", []))})
