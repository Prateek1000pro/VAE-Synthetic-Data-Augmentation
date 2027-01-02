"""Interactive Plotly figure builders styled with the futuristic violet-cyan VAE LAB theme."""

from __future__ import annotations

from typing import Any, Dict, List
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# Semantic futuristic violet-cyan-emerald palette
PALETTE = ["#A78BFA", "#38BDF8", "#34D399", "#F472B6", "#FBBF24", "#FB7185"]
SURFACE_BG = "#160D2E"
GRID_COLOR = "rgba(167, 139, 250, 0.11)"
TEXT_PRIMARY = "#F5F3FF"
TEXT_MUTED = "#A59BC4"


def apply_vaelab_theme(fig: go.Figure, height: int | None = None) -> go.Figure:
    """Applies consistent deep-purple futuristic styling without altering underlying data."""
    layout_kwargs: Dict[str, Any] = dict(
        template="plotly_dark",
        paper_bgcolor=SURFACE_BG,
        plot_bgcolor=SURFACE_BG,
        font=dict(family="Plus Jakarta Sans, Inter, Segoe UI, sans-serif", color=TEXT_PRIMARY, size=12),
        title=dict(font=dict(size=15, color="#FFFFFF"), x=0.02, xanchor="left"),
        legend=dict(
            bgcolor="rgba(22, 13, 46, 0.78)",
            bordercolor="rgba(167, 139, 250, 0.22)",
            borderwidth=1,
            font=dict(color=TEXT_PRIMARY, size=11),
        ),
        hoverlabel=dict(
            bgcolor="#1F1440",
            bordercolor="#8B5CF6",
            font=dict(family="Plus Jakarta Sans, sans-serif", color="#F5F3FF", size=12),
        ),
        xaxis=dict(gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR, tickfont=dict(color=TEXT_MUTED), linecolor="rgba(167,139,250,0.16)"),
        yaxis=dict(gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR, tickfont=dict(color=TEXT_MUTED), linecolor="rgba(167,139,250,0.16)"),
        margin=dict(t=56, b=44, l=54, r=24),
    )
    if height is not None:
        layout_kwargs["height"] = height
    fig.update_layout(**layout_kwargs)
    return fig


def make_area_trend_chart(
    x_vals: List[int],
    primary_y: List[float],
    primary_name: str,
    secondary_y: List[float] | None = None,
    secondary_name: str = "",
    title: str = "Training Dynamics",
    x_title: str = "Epoch",
    y_title: str = "Loss",
) -> go.Figure:
    """Signature smooth violet-area + dashed emerald overlay chart (Home dashboard)."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=x_vals,
            y=primary_y,
            mode="lines+markers",
            name=primary_name,
            line=dict(color="#A78BFA", width=3.0, shape="spline"),
            marker=dict(size=6, color="#C4B5FD", line=dict(width=1, color="#160D2E")),
            fill="tozeroy",
            fillcolor="rgba(139, 92, 246, 0.24)",
        )
    )
    if secondary_y is not None and secondary_name:
        fig.add_trace(
            go.Scatter(
                x=x_vals[: len(secondary_y)],
                y=secondary_y,
                mode="lines",
                name=secondary_name,
                line=dict(color="#34D399", width=2.2, dash="dash", shape="spline"),
            )
        )
    fig.update_layout(title=title, xaxis_title=x_title, yaxis_title=y_title, hovermode="x unified")
    return apply_vaelab_theme(fig, height=340)


def make_accuracy_bar_chart(
    names: List[str],
    accuracies_pct: List[float],
    title: str = "Test Accuracy Comparison",
    error_bars: List[float] | None = None,
    error_bar_label: str | None = None,
) -> go.Figure:
    err_note = f" ({error_bar_label})" if (error_bars and error_bar_label) else (" (±1 SD)" if error_bars else "")
    already_labeled = bool(error_bar_label and error_bar_label in title) or ("SD" in title) or ("CI" in title)
    chart_title = title if (not error_bars or already_labeled) else f"{title}{err_note}"
    hover_tpl = (
        f"%{{x}}: %{{y:.2f}}% ± %{{error_y.array:.2f}} ({error_bar_label or '±1 SD'})<extra></extra>"
        if error_bars
        else "%{x}: %{y:.2f}%<extra></extra>"
    )
    fig = go.Figure(
        data=[
            go.Bar(
                x=names,
                y=accuracies_pct,
                error_y=dict(type="data", array=error_bars, color="#DDD6FE", visible=True) if error_bars else None,
                marker=dict(
                    color=[PALETTE[i % len(PALETTE)] for i in range(len(names))],
                    line=dict(color="rgba(255,255,255,0.16)", width=1),
                ),
                text=[f"{v:.2f}%" for v in accuracies_pct],
                textposition="outside",
                textfont=dict(color="#F5F3FF", size=12),
                hovertemplate=hover_tpl,
            )
        ]
    )
    y_min = max(0.0, float(np.floor(min(accuracies_pct) - 0.5)))
    y_max = min(100.0, float(np.ceil(max(accuracies_pct) + 0.5)))
    fig.update_layout(title=chart_title, yaxis_title="Test Accuracy (%)", yaxis_range=[y_min, y_max])
    return apply_vaelab_theme(fig, height=400)


def make_training_curves_chart(histories: Dict[str, Dict[str, List[float]]], metric: str = "accuracy") -> go.Figure:
    fig = go.Figure()
    for i, (name, hist) in enumerate(histories.items()):
        color = PALETTE[i % len(PALETTE)]
        train_vals = hist.get(metric, [])
        val_vals = hist.get(f"val_{metric}", [])
        epochs = list(range(1, max(len(train_vals), len(val_vals)) + 1))
        scale = 100.0 if metric == "accuracy" else 1.0
        if train_vals:
            fig.add_trace(
                go.Scatter(
                    x=epochs[: len(train_vals)],
                    y=[v * scale for v in train_vals],
                    mode="lines+markers",
                    name=f"{name} (Train)",
                    line=dict(color=color, width=2.4, shape="spline"),
                    marker=dict(size=6),
                )
            )
        if val_vals:
            fig.add_trace(
                go.Scatter(
                    x=epochs[: len(val_vals)],
                    y=[v * scale for v in val_vals],
                    mode="lines+markers",
                    name=f"{name} (Val)",
                    line=dict(color=color, width=2.0, dash="dash", shape="spline"),
                    marker=dict(size=5, symbol="square"),
                )
            )
    ylabel = "Accuracy (%)" if metric == "accuracy" else "Loss"
    fig.update_layout(
        title=f"Training & Validation {metric.title()}",
        xaxis_title="Epoch",
        yaxis_title=ylabel,
        hovermode="x unified",
    )
    fig = apply_vaelab_theme(fig, height=420)
    fig.update_xaxes(dtick=1, tickformat="d")
    return fig


def make_confusion_matrix_heatmap(cm: np.ndarray, title: str = "Confusion Matrix", normalize: bool = False) -> go.Figure:
    mat = np.asarray(cm, dtype=np.float64)
    if normalize:
        row_sums = mat.sum(axis=1, keepdims=True)
        mat = np.divide(mat, row_sums, out=np.zeros_like(mat), where=row_sums != 0) * 100.0
        text_vals = [[f"{v:.1f}%" for v in row] for row in mat]
    else:
        text_vals = [[f"{int(v)}" for v in row] for row in mat]

    labels = [str(i) for i in range(mat.shape[0])]
    colorscale = [
        [0.0, "#160D2E"],
        [0.18, "#261650"],
        [0.50, "#5B21B6"],
        [0.78, "#8B5CF6"],
        [1.0, "#38BDF8"],
    ]
    fig = go.Figure(
        data=go.Heatmap(
            z=mat,
            x=labels,
            y=labels,
            text=text_vals,
            texttemplate="%{text}",
            textfont=dict(color="#FFFFFF", size=11),
            colorscale=colorscale,
            showscale=True,
            colorbar=dict(tickfont=dict(color=TEXT_MUTED)),
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title="Predicted Label",
        yaxis_title="True / Assigned Label",
        yaxis=dict(autorange="reversed"),
    )
    return apply_vaelab_theme(fig, height=500)


def make_latent_scatter_chart(
    emb_2d: np.ndarray,
    labels: np.ndarray,
    title: str = "Latent Space Projection",
    x_label: str = "Dim 1",
    y_label: str = "Dim 2",
) -> go.Figure:
    df = pd.DataFrame(
        {
            x_label: emb_2d[:, 0],
            y_label: emb_2d[:, 1],
            "Digit": [str(int(y)) for y in labels],
        }
    )
    digit_colors = [
        "#A78BFA", "#38BDF8", "#34D399", "#FBBF24", "#FB7185",
        "#C084FC", "#22D3EE", "#4ADE80", "#FB923C", "#E879F9",
    ]
    fig = px.scatter(
        df,
        x=x_label,
        y=y_label,
        color="Digit",
        title=title,
        opacity=0.82,
        color_discrete_sequence=digit_colors,
        category_orders={"Digit": [str(i) for i in range(10)]},
    )
    fig.update_traces(marker=dict(size=5.8, line=dict(width=0.35, color="rgba(12,7,26,0.5)")))
    return apply_vaelab_theme(fig, height=540)


def make_confidence_histogram(metadata_df: pd.DataFrame, threshold: float) -> go.Figure:
    df = metadata_df.copy()
    df["Status"] = np.where(df["accepted"], "Accepted", "Rejected")
    fig = px.histogram(
        df,
        x="assigned_confidence",
        color="Status",
        nbins=50,
        barmode="stack",
        color_discrete_map={"Accepted": "#34D399", "Rejected": "#FB7185"},
        title="Softmax Confidence Distribution for Assigned Label",
        labels={"assigned_confidence": "Softmax Confidence (Assigned Class)"},
    )
    fig.add_vline(
        x=threshold,
        line_dash="dash",
        line_color="#38BDF8",
        line_width=2.0,
        annotation_text=f"Threshold {threshold:.2f}",
        annotation_font_color="#7DD3FC",
        annotation_position="top left",
    )
    return apply_vaelab_theme(fig, height=400)


def _interpolate_hex_colors(
    values: List[float],
    low_rgb=(59, 7, 100),
    mid_rgb=(139, 92, 246),
    high_rgb=(56, 189, 248),
    mid_pos: float = 0.5,
) -> List[str]:
    """Maps numeric values cleanly to valid #RRGGBB hex strings (avoids Plotly numeric color warnings)."""
    if not values:
        return []
    arr = np.asarray(values, dtype=np.float64)
    if not np.any(np.isfinite(arr)):
        return [f"#{mid_rgb[0]:02x}{mid_rgb[1]:02x}{mid_rgb[2]:02x}"] * len(arr)
    lo = float(np.nanmin(arr))
    hi = float(np.nanmax(arr))
    span = hi - lo
    split = float(np.clip(mid_pos, 1e-6, 1.0 - 1e-6))
    hex_out: List[str] = []
    for v in arr:
        t = split if (not np.isfinite(v) or span <= 0.0) else float(np.clip((v - lo) / span, 0.0, 1.0))
        if t <= split:
            u = t / split
            r, g, b = (int(round(low_rgb[i] + u * (mid_rgb[i] - low_rgb[i]))) for i in range(3))
        else:
            u = (t - split) / (1.0 - split)
            r, g, b = (int(round(mid_rgb[i] + u * (high_rgb[i] - mid_rgb[i]))) for i in range(3))
        hex_out.append(f"#{r:02x}{g:02x}{b:02x}")
    return hex_out


def make_per_class_retention_chart(per_class_stats: Dict[str, Any]) -> go.Figure:
    rows = sorted(per_class_stats.values(), key=lambda x: x["digit"])
    digits = [str(r["digit"]) for r in rows]
    rates = [float(r["retention_rate_pct"]) for r in rows]
    # Preserve the rose -> violet (0.45) -> emerald gradient as explicit #RRGGBB strings
    bar_colors = _interpolate_hex_colors(
        rates,
        low_rgb=(251, 113, 133),   # #FB7185
        mid_rgb=(139, 92, 246),    # #8B5CF6
        high_rgb=(52, 211, 153),   # #34D399
        mid_pos=0.45,
    )
    fig = go.Figure(
        data=[
            go.Bar(
                x=digits,
                y=rates,
                marker=dict(
                    color=bar_colors,
                    line=dict(color="rgba(255,255,255,0.12)", width=0.8),
                ),
                text=[f"{v:.1f}%" for v in rates],
                textposition="outside",
                textfont=dict(color="#F5F3FF"),
                hovertemplate="Digit Class=%{x}<br>Retention Rate (%)=%{y:.2f}%<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        title="Per-Class Synthetic Retention Rate",
        xaxis_title="Digit Class",
        yaxis_title="Retention Rate (%)",
    )
    fig = apply_vaelab_theme(fig, height=400)
    fig.update_layout(
        xaxis=dict(type="category"),
        yaxis=dict(
            title=dict(text="Retention Rate (%)", standoff=10),
            range=[0, 112],
            automargin=True,
        ),
        margin=dict(l=74, r=24, t=56, b=46),
    )
    return fig


def make_kl_per_dim_chart(kl_per_dim: List[float]) -> go.Figure:
    dims = [f"z{i}" for i in range(len(kl_per_dim))]
    bar_colors = _interpolate_hex_colors(kl_per_dim)
    fig = go.Figure(
        data=[
            go.Bar(
                x=dims,
                y=kl_per_dim,
                marker=dict(
                    color=bar_colors,
                    line=dict(color="rgba(255,255,255,0.12)", width=0.8),
                ),
                text=[f"{v:.2f}" for v in kl_per_dim],
                textposition="outside",
                textfont=dict(color="#DDD6FE", size=10),
                hovertemplate="%{x}: %{y:.4f} nats<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        title="Per-Dimension KL Divergence (Posterior Collapse Diagnostic)",
        xaxis_title="Latent Dimension",
        yaxis_title="Mean KL (nats)",
    )
    return apply_vaelab_theme(fig, height=370)


def make_threshold_sweep_chart(sweep_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=sweep_df["threshold"],
            y=sweep_df["retention_rate_pct"],
            mode="lines+markers",
            name="Overall Retention (%)",
            line=dict(color="#34D399", width=2.6, shape="spline"),
            marker=dict(size=6),
            fill="tozeroy",
            fillcolor="rgba(52, 211, 153, 0.10)",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=sweep_df["threshold"],
            y=sweep_df["min_class_retention_pct"],
            mode="lines",
            name="Worst Class Retention (%)",
            line=dict(color="#FB7185", width=2.0, dash="dash", shape="spline"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=sweep_df["threshold"],
            y=sweep_df["max_class_retention_pct"],
            mode="lines",
            name="Best Class Retention (%)",
            line=dict(color="#38BDF8", width=2.0, dash="dot", shape="spline"),
        )
    )
    fig.update_layout(
        title="Confidence Threshold vs. Retention & Class Imbalance",
        xaxis_title="Confidence Threshold",
        yaxis_title="Retention Rate (%)",
        hovermode="x unified",
    )
    return apply_vaelab_theme(fig, height=380)
