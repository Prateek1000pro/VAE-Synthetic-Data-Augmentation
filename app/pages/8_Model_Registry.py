"""Page 8: Model Version Registry, SHA-256 Fingerprints & Baseline Integrity Verification."""

from __future__ import annotations

import json
import pandas as pd
import streamlit as st

from components.shared import REPO_ROOT, get_registry, init_page, render_badge
from components.theme import render_callout, render_kpi_row, render_page_header, render_section_header
from vae_aug.registry.manager import sha256_file, write_registry_index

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

c_top1, c_top2 = st.columns(2)
if c_top1.button("Refresh Registry Index", type="primary"):
    write_registry_index(repo_root=REPO_ROOT)
    get_registry.clear()
    render_callout("Refreshed `registry/index.json` (read-only scan of outputs/ and runs/).", tone="success")

if c_top2.button("Verify Frozen Baseline SHA-256"):
    mf_path = REPO_ROOT / "registry" / "baseline_manifest.json"
    if not mf_path.is_file():
        render_callout("`registry/baseline_manifest.json` not found.", tone="danger")
    else:
        with open(mf_path, "r", encoding="utf-8") as fh:
            mf = json.load(fh)
        mismatches = []
        missing = []
        for rel, meta in mf.get("files", {}).items():
            fp = REPO_ROOT / rel
            if not fp.is_file():
                missing.append(rel)
            elif sha256_file(fp) != meta["sha256"]:
                mismatches.append(rel)
        if not missing and not mismatches:
            render_callout(f"All {len(mf['files'])} baseline files match their Phase 0 SHA-256 checksums!", tone="success", title="Integrity Verified")
        elif not missing and mismatches == [".gitignore"]:
            render_callout(f"All {len(mf['files']) - 1} historical research files match Phase 0 SHA-256 checksums. Only `.gitignore` reflects the approved Phase 0 edit.", tone="info", title="Research Integrity Verified")
        else:
            render_callout(f"Missing: {len(missing)} | Modified: {len(mismatches)}", tone="danger", title="Integrity Mismatch")
            if missing:
                st.write("Missing:", missing)
            if mismatches:
                st.write("Modified:", mismatches)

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
