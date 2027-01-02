"""Page 5: Class-Wise Synthetic Data & Classifier Error Analysis."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from components.shared import get_run_candidates, has_run_candidate_paths, init_page, render_run_selector
from components.theme import render_callout, render_kpi_row, render_page_header, render_section_header
from vae_aug.evaluation.classification import top_confusion_pairs
from vae_aug.visualization.plotly_charts import PALETTE, apply_vaelab_theme, make_confusion_matrix_heatmap

def _style_worst_class_df(df: pd.DataFrame):
    """Display-only formatting for per-class retention summary (source values unchanged)."""
    fmt: dict[str, str] = {}
    for int_col in ("digit", "candidates", "accepted", "rejected"):
        if int_col in df.columns and pd.api.types.is_numeric_dtype(df[int_col]):
            fmt[int_col] = "{:.0f}"
    if "retention_rate_pct" in df.columns and pd.api.types.is_numeric_dtype(df["retention_rate_pct"]):
        fmt["retention_rate_pct"] = "{:.1f}"
    if "mean_assigned_confidence" in df.columns and pd.api.types.is_numeric_dtype(df["mean_assigned_confidence"]):
        fmt["mean_assigned_confidence"] = "{:.4f}"
    return df.style.format(fmt) if fmt else df


init_page("Class-Wise Analysis", page_icon="📊")

selected_run = render_run_selector(
    label="Select Run for Analysis",
    filter_fn=lambda r: has_run_candidate_paths(r) or bool(r.get("detailed_metrics", {}).get("metrics_by_variant")),
    key="classwise_run",
    preferred_run_id="exp_b_5way_seed42",
)
if selected_run is None:
    render_callout("No runs with candidate metadata or per-class variant metrics found.", tone="warning")
    st.stop()

render_page_header(
    title="Class-Wise Analysis",
    subtitle="Pinpoint which digit classes exhibit the highest label drift, lowest F1 scores, and most frequent confusions.",
    eyebrow=f"ERROR & CLASS DIAGNOSTICS · {selected_run['run_id']}",
    badge_key=selected_run.get("integrity_badge"),
)

cand_run = selected_run if has_run_candidate_paths(selected_run) else render_run_selector(
    label="Select Synthetic Candidate Run",
    filter_fn=has_run_candidate_paths,
    key="classwise_cand_run",
    preferred_run_id="exp_a_filtered_seed42",
    show_context_header=False,
)

tab1, tab2, tab3 = st.tabs(["Synthetic Pre-Filter Confusion", "Per-Class F1 (Variants)", "Worst-Class Diagnostics"])

with tab1:
    cand_bundle = get_run_candidates(cand_run) if cand_run is not None else None
    if cand_bundle is None:
        render_callout("No scored synthetic candidate metadata available for this run.", tone="info")
    else:
        _imgs, _lbls, meta_df = cand_bundle
        assigned = meta_df["assigned_label"].to_numpy(dtype=np.int64)
        predicted = meta_df["predicted_label"].to_numpy(dtype=np.int64)
        if len(assigned) > 0:
            n_classes = int(max(int(assigned.max()), int(predicted.max())) + 1)
            cm = np.zeros((n_classes, n_classes), dtype=np.int64)
            np.add.at(cm, (assigned, predicted), 1)
        else:
            cm = np.zeros((0, 0), dtype=np.int64)
        off_diag = int(cm.sum() - np.trace(cm))
        agree_pct = float(np.trace(cm) / cm.sum() * 100.0) if cm.sum() else 0.0

        render_kpi_row([
            {"label": "Candidate Pool", "value": f"{int(cm.sum()):,}", "delta": cand_run["run_id"]},
            {"label": "Label Agreement", "value": f"{agree_pct:.1f}%", "delta": "Diagonal match", "tone": "good"},
            {"label": "Label Mismatches", "value": f"{off_diag:,}", "delta": "Off-diagonal drift", "tone": "warn"},
        ])

        normalize = st.toggle("Normalize rows (%)", value=False, key="prefilt_norm")
        left, right = st.columns([2.2, 1.3])
        with left:
            with st.container(border=True):
                st.plotly_chart(make_confusion_matrix_heatmap(cm, title="Pre-Filter Synthetic Label Consistency", normalize=normalize), width="stretch")
        with right:
            render_section_header("Top Confusion Pairs", "Most frequent assigned → predicted swaps")
            st.dataframe(pd.DataFrame(top_confusion_pairs(cm, top_k=10)), width="stretch", hide_index=True)

with tab2:
    mv = selected_run.get("detailed_metrics", {}).get("metrics_by_variant")
    if mv:
        rows = []
        for v_key, data in mv.items():
            for d_str, pm in data.get("per_class", {}).items():
                rows.append({"Variant": f"Variant {v_key}", "Digit": d_str, "F1 (%)": pm["f1_pct"], "Precision (%)": pm["precision_pct"], "Recall (%)": pm["recall_pct"]})
        if not rows:
            render_callout("Selected run does not contain per-class metric entries.", tone="info")
        else:
            df_cls = pd.DataFrame(rows)
            metric_col = st.selectbox("Select metric", ["F1 (%)", "Precision (%)", "Recall (%)"])
            fig = px.bar(
                df_cls,
                x="Digit",
                y=metric_col,
                color="Variant",
                barmode="group",
                color_discrete_sequence=PALETTE,
                title=f"Per-Class {metric_col} — {selected_run['run_id']}",
            )
            y_min = max(0.0, float(np.floor(df_cls[metric_col].min() - 1.0)))
            fig.update_layout(yaxis_range=[y_min, 100.2])
            with st.container(border=True):
                st.plotly_chart(apply_vaelab_theme(fig, height=430), width="stretch")
            render_section_header("Per-Class Metric Matrix", f"Exact {metric_col} by digit across variants")
            st.dataframe(df_cls.pivot(index="Digit", columns="Variant", values=metric_col).round(2), width="stretch")
    else:
        render_callout("Selected run does not include per-class variant metrics.", tone="info")

with tab3:
    fs = (cand_run or {}).get("filtering_summary", {}).get("per_class")
    if fs:
        cand_id = cand_run["run_id"]
        if cand_id != selected_run["run_id"]:
            render_callout(
                f"Filtering summary is loaded from candidate run {cand_id} (separate from selected comparison run {selected_run['run_id']}).",
                tone="info",
                title="Candidate Source Run",
            )
        else:
            st.caption(f"Source candidate run: `{cand_id}`")
        pc = pd.DataFrame(fs).T.sort_values("retention_rate_pct")
        worst = pc.iloc[0]
        best = pc.iloc[-1]
        render_kpi_row([
            {"label": "Hardest Digit", "value": f"Digit {int(worst['digit'])}", "delta": f"{worst['retention_rate_pct']:.1f}% retained", "tone": "bad"},
            {"label": "Easiest Digit", "value": f"Digit {int(best['digit'])}", "delta": f"{best['retention_rate_pct']:.1f}% retained", "tone": "good"},
            {"label": "Imbalance Gap", "value": f"{best['retention_rate_pct'] - worst['retention_rate_pct']:.1f} pp", "delta": "Best − Worst retention", "tone": "warn"},
        ])
        render_callout(
            f"Hardest digit for VAE generation: Digit {int(worst['digit'])} ({worst['retention_rate_pct']:.1f}% retained, mean conf {worst['mean_assigned_confidence']:.4f}).",
            tone="warning",
            title="Class Retention Warning",
        )
        st.dataframe(_style_worst_class_df(pc), width="stretch", hide_index=True)
    else:
        render_callout("No per-class filtering summary available for this run.", tone="info")
