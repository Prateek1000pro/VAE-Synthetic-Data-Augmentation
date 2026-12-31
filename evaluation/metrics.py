"""Classification metrics and visualization functions.

Faithfully reproduced from notebooks/VAE_Synthetic_Data_Augmentation.ipynb.
"""

from typing import Dict, Any, Optional
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    digits: int = 4
) -> Dict[str, Any]:
    """Computes comprehensive classification metrics.

    Includes:
    - Accuracy
    - Macro precision, recall, and F1-score
    - Formatted classification report string and dictionary
    """
    acc = float(accuracy_score(y_true, y_pred))
    prec_macro = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    rec_macro = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    f1_macro = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

    report_str = classification_report(y_true, y_pred, digits=digits, zero_division=0)
    report_dict = classification_report(y_true, y_pred, digits=digits, output_dict=True, zero_division=0)

    return {
        "accuracy": acc,
        "accuracy_pct": acc * 100.0,
        "macro_precision_pct": prec_macro * 100.0,
        "macro_recall_pct": rec_macro * 100.0,
        "macro_f1_pct": f1_macro * 100.0,
        "classification_report": report_str,
        "classification_report_dict": report_dict,
    }


def compute_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray
) -> np.ndarray:
    """Computes the confusion matrix."""
    return confusion_matrix(y_true, y_pred)


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    title: str = "Confusion Matrix - VAE-Augmented CNN",
    save_path: Optional[Path] = None,
    show: bool = False
) -> plt.Figure:
    """Plots and optionally saves the confusion matrix using ConfusionMatrixDisplay."""
    cm = compute_confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(8, 8))
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=range(10)
    )
    disp.plot(cmap="Blues", values_format="d", ax=ax)
    ax.set_title(title)
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300)

    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig


def plot_accuracy_comparison(
    baseline_accuracy_pct: float,
    augmented_accuracy_pct: float,
    save_path: Optional[Path] = None,
    show: bool = False
) -> plt.Figure:
    """Plots baseline vs VAE-augmented accuracy bar chart (Cell 25 of notebook)."""
    models = ["Baseline CNN", "VAE-Augmented CNN"]
    accuracies = [baseline_accuracy_pct, augmented_accuracy_pct]

    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(models, accuracies)

    ax.set_ylabel("Test Accuracy (%)")
    ax.set_title("Baseline CNN vs VAE-Augmented CNN")

    # Set appropriate y limits around the values
    min_acc = min(accuracies)
    max_acc = max(accuracies)
    y_lower = max(0.0, np.floor(min_acc - 0.5))
    y_upper = min(100.0, np.ceil(max_acc + 0.5))
    ax.set_ylim(y_lower, y_upper)

    for bar, accuracy in zip(bars, accuracies):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            accuracy + 0.03,
            f"{accuracy:.2f}%",
            ha="center"
        )

    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300)

    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig


def format_results_table(
    baseline_metrics: Dict[str, Any],
    augmented_metrics: Dict[str, Any],
    baseline_train_images: int = 60000,
    augmented_train_images: int = 65000,
    synthetic_images: int = 5000,
) -> pd.DataFrame:
    """Formats comparison table as done in Cell 29 of the notebook."""
    results = {
        "Model": [
            "Baseline CNN",
            "VAE-Augmented CNN"
        ],
        "Training Images": [
            baseline_train_images,
            augmented_train_images
        ],
        "Synthetic Images": [
            0,
            synthetic_images
        ],
        "Test Accuracy (%)": [
            baseline_metrics["accuracy_pct"],
            augmented_metrics["accuracy_pct"]
        ],
        "Macro Precision (%)": [
            baseline_metrics["macro_precision_pct"],
            augmented_metrics["macro_precision_pct"]
        ],
        "Macro Recall (%)": [
            baseline_metrics["macro_recall_pct"],
            augmented_metrics["macro_recall_pct"]
        ],
        "Macro F1 (%)": [
            baseline_metrics["macro_f1_pct"],
            augmented_metrics["macro_f1_pct"]
        ]
    }
    df = pd.DataFrame(results)
    return df
