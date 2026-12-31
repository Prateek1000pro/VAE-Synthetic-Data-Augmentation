"""Confidence-based, entropy-based, and class-balanced filtering for synthetic digits."""

from __future__ import annotations

from typing import Any, Dict, Tuple
import numpy as np
import pandas as pd


def score_candidates_with_classifier(
    classifier,
    candidate_images: np.ndarray,
    assigned_labels: np.ndarray,
    batch_size: int = 256,
) -> pd.DataFrame:
    """Computes proxy classifier predictions, confidences, and predictive entropy."""
    probs = np.asarray(classifier.predict(candidate_images, batch_size=batch_size, verbose=0), dtype=np.float32)
    pred_labels = np.argmax(probs, axis=1)
    idx = np.arange(len(assigned_labels))
    assigned_conf = probs[idx, assigned_labels.astype(int)]
    pred_conf = probs[idx, pred_labels]
    eps = 1e-12
    entropy = -np.sum(probs * np.log(np.clip(probs, eps, 1.0)), axis=1)

    return pd.DataFrame(
        {
            "candidate_index": idx.astype(int),
            "assigned_label": assigned_labels.astype(int),
            "predicted_label": pred_labels.astype(int),
            "assigned_confidence": assigned_conf.astype(float),
            "predicted_confidence": pred_conf.astype(float),
            "predictive_entropy": entropy.astype(float),
            "label_matches": (pred_labels == assigned_labels.astype(int)),
        }
    )


def apply_filter_metadata(
    metadata_df: pd.DataFrame,
    confidence_threshold: float = 0.80,
    require_label_match: bool = True,
    max_entropy: float | None = None,
    balance_per_class: bool = False,
    num_classes: int = 10,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Applies filtering rules to pre-scored metadata (fast enough for live Streamlit sliders).

    Validates threshold ranges, required columns, entropy column availability when
    ``max_entropy`` is requested, and ``candidate_index`` integrity.
    """
    thr = float(confidence_threshold)
    if not np.isfinite(thr) or not (0.0 <= thr <= 1.0):
        raise ValueError(f"confidence_threshold must be within [0.0, 1.0], got {confidence_threshold}.")

    if num_classes < 1:
        raise ValueError(f"num_classes must be positive, got {num_classes}.")

    required_cols = {"assigned_label", "assigned_confidence"}
    if require_label_match:
        required_cols.add("label_matches")
    missing_cols = sorted(required_cols - set(metadata_df.columns))
    if missing_cols:
        raise ValueError(f"metadata_df is missing required column(s): {missing_cols}.")

    if len(metadata_df) > 0:
        lbl_vals = metadata_df["assigned_label"]
        if lbl_vals.isna().any():
            raise ValueError("metadata_df['assigned_label'] contains missing (NaN) values.")
        if not np.issubdtype(lbl_vals.dtype, np.integer):
            raise ValueError(f"metadata_df['assigned_label'] must be integer dtype, got {lbl_vals.dtype}.")
        if ((lbl_vals < 0) | (lbl_vals >= num_classes)).any():
            raise ValueError(f"metadata_df['assigned_label'] values must be within [0, {num_classes - 1}].")

        conf_vals = metadata_df["assigned_confidence"].to_numpy(dtype=np.float64)
        if not np.all(np.isfinite(conf_vals)):
            raise ValueError("metadata_df['assigned_confidence'] contains NaN or infinite values.")
        if np.any((conf_vals < 0.0) | (conf_vals > 1.0)):
            raise ValueError("metadata_df['assigned_confidence'] values must be within [0.0, 1.0].")

    if "candidate_index" in metadata_df.columns and len(metadata_df) > 0:
        cidx = metadata_df["candidate_index"]
        if cidx.isna().any():
            raise ValueError("metadata_df['candidate_index'] contains missing (NaN) values.")
        if not np.issubdtype(cidx.dtype, np.integer):
            raise ValueError(f"metadata_df['candidate_index'] must be integer dtype, got {cidx.dtype}.")
        if (cidx < 0).any():
            raise ValueError("metadata_df['candidate_index'] contains negative values.")
        if cidx.duplicated().any():
            raise ValueError("metadata_df['candidate_index'] contains duplicate indices.")

    if max_entropy is not None:
        ent_thr = float(max_entropy)
        if not np.isfinite(ent_thr) or ent_thr < 0.0:
            raise ValueError(f"max_entropy must be a finite value >= 0.0, got {max_entropy}.")
        if "predictive_entropy" not in metadata_df.columns:
            raise ValueError(
                "max_entropy filtering requires the 'predictive_entropy' column in metadata_df, "
                "which is missing (e.g., archived Experiment A metadata predates entropy logging)."
            )

    df = metadata_df.copy()
    label_ok = df["label_matches"].astype(bool) if require_label_match else pd.Series(True, index=df.index)
    conf_ok = df["assigned_confidence"] >= thr
    if max_entropy is not None:
        ent_ok = df["predictive_entropy"] <= float(max_entropy)
    else:
        ent_ok = pd.Series(True, index=df.index)

    accepted = label_ok & conf_ok & ent_ok
    reasons = np.where(
        accepted,
        "accepted",
        np.where(~label_ok, "label_mismatch", np.where(~conf_ok, "low_confidence", "high_entropy")),
    )

    df["accepted"] = accepted.values
    df["rejection_reason"] = reasons

    if balance_per_class and df["accepted"].any():
        counts = df[df["accepted"]].groupby("assigned_label").size()
        present_counts = [int(counts.get(d, 0)) for d in range(num_classes)]
        min_quota = min((c for c in present_counts if c > 0), default=0)
        keep_idx = []
        for digit in range(num_classes):
            sub = df[(df["assigned_label"] == digit) & (df["accepted"])]
            if len(sub) > min_quota:
                sub = sub.sort_values("assigned_confidence", ascending=False).head(min_quota)
                dropped = df[(df["assigned_label"] == digit) & (df["accepted"])].index.difference(sub.index)
                df.loc[dropped, "accepted"] = False
                df.loc[dropped, "rejection_reason"] = "class_balance_cap"
            keep_idx.extend(sub.index.tolist())

    total = len(df)
    n_acc = int(df["accepted"].sum())
    n_rej = total - n_acc
    per_class = {}
    for d in range(num_classes):
        sub = df[df["assigned_label"] == d]
        dt = len(sub)
        da = int(sub["accepted"].sum())
        per_class[str(d)] = {
            "digit": d,
            "candidates": dt,
            "accepted": da,
            "rejected": dt - da,
            "retention_rate_pct": round((da / dt * 100.0) if dt else 0.0, 2),
            "mean_assigned_confidence": round(float(sub["assigned_confidence"].mean()) if dt else 0.0, 4),
        }

    summary = {
        "total_candidates": total,
        "total_accepted": n_acc,
        "total_rejected": n_rej,
        "retention_rate_pct": round((n_acc / total * 100.0) if total else 0.0, 2),
        "confidence_threshold": float(confidence_threshold),
        "require_label_match": bool(require_label_match),
        "balance_per_class": bool(balance_per_class),
        "rejection_counts": df["rejection_reason"].value_counts().to_dict(),
        "per_class": per_class,
    }
    return df, summary


def sweep_confidence_thresholds(
    metadata_df: pd.DataFrame,
    thresholds: np.ndarray | None = None,
    require_label_match: bool = True,
) -> pd.DataFrame:
    """Computes retention rate across a grid of confidence thresholds for trade-off curves."""
    grid = thresholds if thresholds is not None else np.linspace(0.10, 0.99, 19)
    rows = []
    for t in grid:
        _, s = apply_filter_metadata(metadata_df, confidence_threshold=float(t), require_label_match=require_label_match)
        rates = [v["retention_rate_pct"] for v in s["per_class"].values() if v["candidates"] > 0]
        rows.append(
            {
                "threshold": round(float(t), 2),
                "accepted": s["total_accepted"],
                "retention_rate_pct": s["retention_rate_pct"],
                "min_class_retention_pct": round(min(rates) if rates else 0.0, 2),
                "max_class_retention_pct": round(max(rates) if rates else 0.0, 2),
                "imbalance_gap_pp": round((max(rates) - min(rates)) if rates else 0.0, 2),
            }
        )
    return pd.DataFrame(rows)
