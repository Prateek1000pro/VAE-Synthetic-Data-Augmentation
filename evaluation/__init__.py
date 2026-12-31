"""Evaluation metrics and statistical testing modules."""

from evaluation.metrics import (
    compute_classification_metrics,
    compute_confusion_matrix,
    plot_confusion_matrix,
    plot_accuracy_comparison,
    format_results_table,
)
from evaluation.statistical_tests import run_mcnemar_test, build_contingency_table

__all__ = [
    "compute_classification_metrics",
    "compute_confusion_matrix",
    "plot_confusion_matrix",
    "plot_accuracy_comparison",
    "format_results_table",
    "run_mcnemar_test",
    "build_contingency_table",
]
