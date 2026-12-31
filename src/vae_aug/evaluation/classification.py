"""Unified classification metrics (deduplicates legacy metrics.py and Experiment B)."""

from __future__ import annotations

from typing import Any, Dict
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int = 10,
    digits: int = 4,
) -> Dict[str, Any]:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)

    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    rec = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))

    report_str = classification_report(y_true, y_pred, digits=digits, zero_division=0)
    report_dict = classification_report(y_true, y_pred, digits=digits, output_dict=True, zero_division=0)

    per_class = {}
    for d in range(num_classes):
        key = str(d)
        if key in report_dict:
            per_class[key] = {
                "precision_pct": float(report_dict[key]["precision"] * 100.0),
                "recall_pct": float(report_dict[key]["recall"] * 100.0),
                "f1_pct": float(report_dict[key]["f1-score"] * 100.0),
                "support": int(report_dict[key]["support"]),
            }

    return {
        "accuracy": acc,
        "accuracy_pct": acc * 100.0,
        "macro_precision_pct": prec * 100.0,
        "macro_recall_pct": rec * 100.0,
        "macro_f1_pct": f1 * 100.0,
        "classification_report": report_str,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def top_confusion_pairs(cm: np.ndarray, top_k: int = 10) -> list[Dict[str, Any]]:
    """Returns the top-k off-diagonal confusion pairs sorted by count."""
    cm_arr = np.asarray(cm, dtype=np.int64)
    pairs = []
    for i in range(cm_arr.shape[0]):
        for j in range(cm_arr.shape[1]):
            if i != j and cm_arr[i, j] > 0:
                pairs.append({"true": i, "predicted": j, "count": int(cm_arr[i, j])})
    pairs.sort(key=lambda x: x["count"], reverse=True)
    return pairs[:top_k]
