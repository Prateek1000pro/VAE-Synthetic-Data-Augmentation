"""Static Matplotlib publication plots with Bugs B3, B4, and B5 fixed."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def plot_accuracy_comparison(
    labels: List[str],
    accuracies_pct: List[float],
    title: str = "Model Test Accuracy Comparison",
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """Configurable accuracy bar chart (fixes hardcoded label Bug B3)."""
    fig, ax = plt.subplots(figsize=(max(7, len(labels) * 1.9), 5))
    colors = ["#3b82f6", "#10b981", "#f59e0b", "#8b5cf6", "#ef4444"]
    bars = ax.bar(labels, accuracies_pct, color=colors[: len(labels)], edgecolor="#1f2937", width=0.58)
    y_min = max(0.0, float(np.floor(min(accuracies_pct) - 0.5)))
    y_max = min(100.0, float(np.ceil(max(accuracies_pct) + 0.5)))
    ax.set_ylim(y_min, y_max)
    ax.set_ylabel("Test Accuracy (%)")
    ax.set_title(title)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    for bar, val in zip(bars, accuracies_pct):
        ax.text(bar.get_x() + bar.get_width() / 2, val + (y_max - y_min) * 0.02, f"{val:.2f}%", ha="center", va="bottom", fontweight="bold")
    fig.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300)
    plt.close(fig)
    return fig


def plot_confidence_distribution(
    metadata_df: pd.DataFrame,
    threshold: float,
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """Confidence histogram with dynamic threshold label (fixes Bug B5)."""
    fig, ax = plt.subplots(figsize=(9, 5))
    acc = metadata_df[metadata_df["accepted"]]["assigned_confidence"]
    rej = metadata_df[~metadata_df["accepted"]]["assigned_confidence"]
    bins = np.linspace(0.0, 1.0, 51)
    ax.hist(
        [acc, rej],
        bins=bins,
        stacked=True,
        color=["#10b981", "#ef4444"],
        label=[
            f"Accepted (match & conf >= {threshold:.2f})",
            f"Rejected (mismatch or conf < {threshold:.2f})",
        ],
        edgecolor="#1f2937",
        alpha=0.85,
    )
    ax.axvline(threshold, color="black", linestyle="--", linewidth=2, label=f"Threshold ({threshold:.2f})")
    ax.set_xlabel("Softmax Confidence for Assigned Class")
    ax.set_ylabel("Candidate Count")
    ax.set_title("Candidate Synthetic Confidence Distribution")
    ax.legend(loc="upper left")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300)
    plt.close(fig)
    return fig


def plot_labeled_image_rows(
    top_images: np.ndarray,
    bottom_images: np.ndarray,
    top_row_label: str = "Accepted",
    bottom_row_label: str = "Rejected",
    top_titles: Optional[List[str]] = None,
    bottom_titles: Optional[List[str]] = None,
    suptitle: str = "Sample Comparison",
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """Two-row image grid preserving visible y-axis row labels (fixes Bug B4)."""
    cols = max(len(top_images), len(bottom_images), 1)
    fig, axes = plt.subplots(2, cols, figsize=(cols * 1.8, 4.4))
    if cols == 1:
        axes = np.expand_dims(axes, axis=1)

    for row_idx, (imgs, titles, row_label, color) in enumerate(
        [
            (top_images, top_titles or [], top_row_label, "#047857"),
            (bottom_images, bottom_titles or [], bottom_row_label, "#b91c1c"),
        ]
    ):
        for c in range(cols):
            ax = axes[row_idx, c]
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if c < len(imgs):
                ax.imshow(imgs[c].squeeze(), cmap="gray", vmin=0.0, vmax=1.0)
                if c < len(titles):
                    ax.set_title(titles[c], fontsize=8, color=color)
        axes[row_idx, 0].set_ylabel(row_label, fontsize=11, fontweight="bold", color=color)

    fig.suptitle(suptitle, fontsize=13)
    fig.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300)
    plt.close(fig)
    return fig
