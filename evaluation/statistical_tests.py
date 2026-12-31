"""Statistical significance testing for model comparison.

Faithfully reproduced from notebooks/VAE_Synthetic_Data_Augmentation.ipynb (Cell 31).
Uses McNemar's test to compare baseline and VAE-augmented classifiers on identical test samples.
"""

from typing import Dict, Any, Tuple, List
import numpy as np


def build_contingency_table(
    baseline_pred: np.ndarray,
    augmented_pred: np.ndarray,
    y_test: np.ndarray
) -> Tuple[List[List[int]], Dict[str, int]]:
    """Builds the 2x2 McNemar contingency table based on sample correctness."""
    baseline_correct = (baseline_pred == y_test)
    augmented_correct = (augmented_pred == y_test)

    both_correct = int(np.sum(baseline_correct & augmented_correct))
    baseline_only = int(np.sum(baseline_correct & ~augmented_correct))
    augmented_only = int(np.sum(~baseline_correct & augmented_correct))
    both_wrong = int(np.sum(~baseline_correct & ~augmented_correct))

    table = [
        [both_correct, baseline_only],
        [augmented_only, both_wrong]
    ]

    breakdown = {
        "both_correct": both_correct,
        "baseline_only": baseline_only,
        "augmented_only": augmented_only,
        "both_wrong": both_wrong,
    }

    return table, breakdown


def run_mcnemar_test(
    baseline_pred: np.ndarray,
    augmented_pred: np.ndarray,
    y_test: np.ndarray,
    exact: bool = True,
    alpha: float = 0.05
) -> Dict[str, Any]:
    """Runs McNemar's test comparing baseline and augmented predictions.

    Uses statsmodels.stats.contingency_tables.mcnemar if installed.
    Falls back to scipy.stats.binomtest if statsmodels is not installed,
    which yields the exact same test statistic and p-value for exact=True.
    """
    table, breakdown = build_contingency_table(baseline_pred, augmented_pred, y_test)

    engine_used = "statsmodels"
    try:
        from statsmodels.stats.contingency_tables import mcnemar
        result = mcnemar(table, exact=exact)
        statistic = float(result.statistic)
        pvalue = float(result.pvalue)
    except ImportError:
        # Fallback to exact binomial calculation via scipy.stats
        from scipy.stats import binomtest
        engine_used = "scipy_exact_fallback"
        b = breakdown["baseline_only"]
        c = breakdown["augmented_only"]
        total_discordant = b + c
        k = min(b, c)

        if total_discordant == 0:
            statistic = 0.0
            pvalue = 1.0
        else:
            statistic = float(k)
            res = binomtest(k, total_discordant, 0.5)
            pvalue = float(res.pvalue)

    is_significant = bool(pvalue < alpha)

    return {
        "contingency_table": table,
        "breakdown": breakdown,
        "statistic": statistic,
        "pvalue": pvalue,
        "alpha": alpha,
        "is_significant": is_significant,
        "exact": exact,
        "engine": engine_used,
    }


def print_mcnemar_summary(result: Dict[str, Any]) -> None:
    """Prints formatted McNemar test output matching the notebook."""
    print("McNemar Test")
    print("------------")
    print(f"Test statistic: {result['statistic']}")
    print(f"p-value: {result['pvalue']}")
    if result["is_significant"]:
        print("Result: The difference is statistically significant.")
    else:
        print("Result: The difference is not statistically significant.")
