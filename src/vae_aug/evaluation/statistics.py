"""Statistical significance testing, Holm-Bonferroni correction, bootstrap CIs, and multi-seed stats."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple
import numpy as np
from scipy.stats import binomtest, t as student_t, wilcoxon


def build_contingency_table(
    baseline_pred: np.ndarray,
    other_pred: np.ndarray,
    y_true: np.ndarray,
) -> Tuple[List[List[int]], Dict[str, int]]:
    b_ok = np.asarray(baseline_pred) == np.asarray(y_true)
    o_ok = np.asarray(other_pred) == np.asarray(y_true)
    both_correct = int(np.sum(b_ok & o_ok))
    baseline_only = int(np.sum(b_ok & ~o_ok))
    other_only = int(np.sum(~b_ok & o_ok))
    both_wrong = int(np.sum(~b_ok & ~o_ok))
    return (
        [[both_correct, baseline_only], [other_only, both_wrong]],
        {
            "both_correct": both_correct,
            "baseline_only": baseline_only,
            "augmented_only": other_only,
            "both_wrong": both_wrong,
        },
    )


def run_mcnemar_test(
    baseline_pred: np.ndarray,
    other_pred: np.ndarray,
    y_true: np.ndarray,
    exact: bool = True,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Runs exact McNemar's test (statsmodels primary, scipy.stats.binomtest fallback)."""
    table, breakdown = build_contingency_table(baseline_pred, other_pred, y_true)
    engine = "statsmodels"
    try:
        from statsmodels.stats.contingency_tables import mcnemar

        res = mcnemar(table, exact=exact)
        statistic = float(res.statistic)
        pvalue = float(res.pvalue)
    except ImportError:
        engine = "scipy_exact_fallback"
        b = breakdown["baseline_only"]
        c = breakdown["augmented_only"]
        total = b + c
        k = min(b, c)
        if total == 0:
            statistic, pvalue = 0.0, 1.0
        else:
            statistic = float(k)
            pvalue = float(binomtest(k, total, 0.5).pvalue)

    return {
        "contingency_table": table,
        "breakdown": breakdown,
        "statistic": statistic,
        "pvalue": pvalue,
        "alpha": float(alpha),
        "is_significant": bool(pvalue < alpha),
        "exact": bool(exact),
        "engine": engine,
    }


def apply_holm_bonferroni(raw_pvalues: List[float], alpha: float = 0.05) -> Tuple[List[float], List[bool]]:
    """Step-down Holm-Bonferroni FWER correction."""
    if not raw_pvalues:
        return [], []
    try:
        from statsmodels.stats.multitest import multipletests

        reject, p_adj, _, _ = multipletests(raw_pvalues, alpha=alpha, method="holm")
        return [float(p) for p in p_adj], [bool(r) for r in reject]
    except ImportError:
        m = len(raw_pvalues)
        indexed = sorted(enumerate(raw_pvalues), key=lambda x: x[1])
        adj = [0.0] * m
        cur_max = 0.0
        for rank, (orig_idx, p) in enumerate(indexed):
            val = min(1.0, float(p) * (m - rank))
            cur_max = max(cur_max, val)
            adj[orig_idx] = cur_max
        return adj, [p < alpha for p in adj]


def paired_bootstrap_accuracy_delta_ci(
    baseline_pred: np.ndarray,
    other_pred: np.ndarray,
    y_true: np.ndarray,
    n_bootstrap: int = 2000,
    confidence: float = 0.95,
    seed: int = 42,
) -> Dict[str, float]:
    """Paired bootstrap CI for (other_accuracy - baseline_accuracy) in percentage points."""
    b_ok = (np.asarray(baseline_pred) == np.asarray(y_true)).astype(np.float64)
    o_ok = (np.asarray(other_pred) == np.asarray(y_true)).astype(np.float64)
    diff = (o_ok - b_ok) * 100.0
    n = len(diff)
    rng = np.random.default_rng(seed)

    # Fast multinomial/resampling in chunks to bound peak memory
    boots = np.empty(n_bootstrap, dtype=np.float64)
    chunk = 200
    for start in range(0, n_bootstrap, chunk):
        end = min(n_bootstrap, start + chunk)
        idx = rng.integers(0, n, size=(end - start, n))
        boots[start:end] = diff[idx].mean(axis=1)

    alpha = 1.0 - confidence
    return {
        "observed_delta_pp": float(diff.mean()),
        "ci_low_pp": float(np.percentile(boots, 100.0 * alpha / 2.0)),
        "ci_high_pp": float(np.percentile(boots, 100.0 * (1.0 - alpha / 2.0))),
        "confidence": float(confidence),
        "n_bootstrap": int(n_bootstrap),
    }


def aggregate_multiseed_scores(scores: List[float], confidence: float = 0.95) -> Dict[str, float]:
    """Computes mean, sample std, min, max, and Student-t CI across multiple seeds."""
    arr = np.asarray(scores, dtype=np.float64)
    n = len(arr)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    if n > 1 and std > 0.0:
        half = float(student_t.ppf((1.0 + confidence) / 2.0, df=n - 1) * std / np.sqrt(n))
    else:
        half = 0.0
    return {
        "n_seeds": int(n),
        "mean": mean,
        "std": std,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "ci_low": mean - half,
        "ci_high": mean + half,
    }


def compare_multiseed_paired(baseline_scores: List[float], other_scores: List[float]) -> Dict[str, Any]:
    """Paired Wilcoxon signed-rank summary across matched seeds."""
    a = np.asarray(baseline_scores, dtype=np.float64)
    b = np.asarray(other_scores, dtype=np.float64)
    diff = b - a
    if len(diff) < 2 or np.allclose(diff, 0.0):
        return {"mean_delta": float(np.mean(diff)), "wilcoxon_pvalue": 1.0, "statistic": 0.0}
    res = wilcoxon(diff)
    return {
        "mean_delta": float(np.mean(diff)),
        "std_delta": float(np.std(diff, ddof=1)),
        "statistic": float(res.statistic),
        "wilcoxon_pvalue": float(res.pvalue),
    }
