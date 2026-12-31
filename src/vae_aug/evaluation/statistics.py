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


def compare_multiseed_paired(
    baseline_scores: List[float],
    other_scores: List[float],
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Paired Wilcoxon signed-rank summary across matched seeds with explicit power metadata."""
    a = np.asarray(baseline_scores, dtype=np.float64)
    b = np.asarray(other_scores, dtype=np.float64)
    if a.ndim != 1 or b.ndim != 1 or len(a) != len(b):
        raise ValueError(f"Paired seed score lists must be 1D with equal length, got {a.shape} and {b.shape}.")
    if not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
        raise ValueError("Paired seed scores must all be finite (no NaN/Inf).")
    if not (0.0 < float(alpha) < 1.0):
        raise ValueError(f"alpha must be in (0.0, 1.0), got {alpha}.")

    diff = b - a
    n = len(diff)
    mean_delta = float(np.mean(diff)) if n > 0 else 0.0
    std_delta = float(np.std(diff, ddof=1)) if n > 1 else 0.0
    nonzero_count = int(np.sum(~np.isclose(diff, 0.0)))
    min_achievable_p = float(2.0 / (2 ** nonzero_count)) if nonzero_count > 0 else 1.0

    if n < 2:
        return {
            "n_seeds": int(n),
            "mean_delta": mean_delta,
            "std_delta": 0.0,
            "statistic": None,
            "wilcoxon_pvalue": None,
            "alpha": float(alpha),
            "min_achievable_pvalue": None,
            "sufficient_power_for_alpha": False,
            "status": "INSUFFICIENT_SEEDS",
        }
    if nonzero_count == 0:
        return {
            "n_seeds": int(n),
            "mean_delta": mean_delta,
            "std_delta": std_delta,
            "statistic": 0.0,
            "wilcoxon_pvalue": 1.0,
            "alpha": float(alpha),
            "min_achievable_pvalue": 1.0,
            "sufficient_power_for_alpha": False,
            "status": "ALL_ZERO_DIFF",
        }

    res = wilcoxon(diff, zero_method="wilcox")
    return {
        "n_seeds": int(n),
        "mean_delta": mean_delta,
        "std_delta": std_delta,
        "statistic": float(res.statistic),
        "wilcoxon_pvalue": float(res.pvalue),
        "alpha": float(alpha),
        "min_achievable_pvalue": min_achievable_p,
        "sufficient_power_for_alpha": bool(min_achievable_p < float(alpha)),
        "status": "OK",
    }


def _min_nonzero_seeds_for_exact_wilcoxon(threshold: float) -> int:
    """Smallest count of non-zero paired diffs k such that 2 / 2**k < threshold."""
    if not (0.0 < float(threshold) < 1.0):
        raise ValueError(f"threshold must be in (0.0, 1.0), got {threshold}.")
    k = 1
    while (2.0 / (2 ** k)) >= float(threshold):
        k += 1
    return k


def adjust_multiseed_paired_tests(
    tests_by_name: Dict[str, Dict[str, Any]],
    alpha: float = 0.05,
    planned_family_size: int | None = None,
) -> Dict[str, Dict[str, Any]]:
    """Applies step-down Holm-Bonferroni correction across the full *planned* hypothesis family.

    Untestable comparisons (e.g. ``INSUFFICIENT_SEEDS`` or missing/invalid p-values)
    remain counted in ``planned_family_size`` using an internal conservative placeholder
    of ``1.0`` SOLELY for Holm step-down ranking so excluding them cannot artificially
    relax thresholds for the remaining hypotheses. Their reported ``raw_p_value`` and
    ``adjusted_p_value`` remain ``None`` (never fabricated or shown as observed).

    Zero-difference comparisons (``ALL_ZERO_DIFF``) carry a valid observed p-value of
    ``1.0`` and are counted as testable members of the planned family.
    """
    if not (0.0 < float(alpha) < 1.0):
        raise ValueError(f"alpha must be in (0.0, 1.0), got {alpha}.")

    observed_count = len(tests_by_name)
    if planned_family_size is None:
        m_planned = observed_count
    else:
        if isinstance(planned_family_size, bool) or not isinstance(planned_family_size, int):
            raise ValueError(f"planned_family_size must be an integer, got {planned_family_size!r}.")
        if planned_family_size < observed_count:
            raise ValueError(
                f"planned_family_size ({planned_family_size}) cannot be smaller than "
                f"the number of comparison entries ({observed_count})."
            )
        m_planned = int(planned_family_size)

    testable_keys: List[str] = []
    testable_raw_ps: List[float] = []
    meta_by_key: Dict[str, Dict[str, Any]] = {}

    for k, entry in tests_by_name.items():
        status_in = entry.get("status")
        raw_p = entry.get("wilcoxon_pvalue")

        if status_in == "INSUFFICIENT_SEEDS":
            meta_by_key[k] = {
                "is_testable": False,
                "comparison_status": "INSUFFICIENT_SEEDS",
                "family_status": "UNTESTABLE_INSUFFICIENT_SEEDS",
                "raw_p": None,
                "exclusion_reason": "Insufficient paired seed observations for Wilcoxon test.",
            }
            continue

        if raw_p is None:
            meta_by_key[k] = {
                "is_testable": False,
                "comparison_status": "MISSING_PVALUE",
                "family_status": "UNTESTABLE_INVALID_PVALUE",
                "raw_p": None,
                "exclusion_reason": "Missing p-value; retained conservatively in planned family.",
            }
            continue

        if isinstance(raw_p, bool) or not isinstance(raw_p, (int, float, np.floating, np.integer)):
            meta_by_key[k] = {
                "is_testable": False,
                "comparison_status": "INVALID_PVALUE",
                "family_status": "UNTESTABLE_INVALID_PVALUE",
                "raw_p": None,
                "exclusion_reason": f"Non-numeric p-value {raw_p!r}; retained conservatively in planned family.",
            }
            continue

        p_float = float(raw_p)
        if not np.isfinite(p_float) or not (0.0 <= p_float <= 1.0):
            meta_by_key[k] = {
                "is_testable": False,
                "comparison_status": "INVALID_PVALUE",
                "family_status": "UNTESTABLE_INVALID_PVALUE",
                "raw_p": None,
                "exclusion_reason": f"Invalid p-value {raw_p!r} outside [0, 1]; retained conservatively in planned family.",
            }
            continue

        testable_keys.append(k)
        testable_raw_ps.append(p_float)
        meta_by_key[k] = {
            "is_testable": True,
            "comparison_status": str(status_in) if status_in else "OK",
            "family_status": "TESTED",
            "raw_p": p_float,
            "exclusion_reason": None,
        }

    testable_count = len(testable_keys)
    untestable_count = m_planned - testable_count
    first_holm_threshold = (float(alpha) / m_planned) if m_planned > 0 else None
    min_seeds_for_first_holm = (
        _min_nonzero_seeds_for_exact_wilcoxon(first_holm_threshold)
        if first_holm_threshold is not None
        else None
    )

    # Apply Holm-Bonferroni over the FULL planned family by padding untestable/missing
    # hypotheses with internal conservative placeholder 1.0 (never exposed as observed p).
    adj_map: Dict[str, Tuple[float, bool]] = {}
    if testable_raw_ps and m_planned > 0:
        holm_inputs = list(testable_raw_ps) + [1.0] * untestable_count
        adj_ps, rejects = apply_holm_bonferroni(holm_inputs, alpha=alpha)
        for k, ap, rej in zip(testable_keys, adj_ps[:testable_count], rejects[:testable_count]):
            adj_map[k] = (ap, rej)

    adjusted: Dict[str, Dict[str, Any]] = {}
    for k, entry in tests_by_name.items():
        m_info = meta_by_key[k]
        out = dict(entry)
        out["alpha"] = float(alpha)
        out["correction_method"] = "holm-bonferroni"
        out["planned_comparisons"] = m_planned
        out["testable_comparisons"] = testable_count
        out["untestable_comparisons"] = untestable_count
        out["planned_family_size"] = m_planned
        out["holm_family_size"] = m_planned
        out["first_holm_threshold"] = first_holm_threshold
        out["min_nonzero_seeds_for_first_holm"] = min_seeds_for_first_holm
        out["comparison_status"] = m_info["comparison_status"]
        out["family_status"] = m_info["family_status"]
        out["raw_p_value"] = m_info["raw_p"]
        out["raw_pvalue"] = m_info["raw_p"]

        raw_min_p = entry.get("min_achievable_pvalue")
        if m_info["is_testable"] and k in adj_map:
            ap, rej = adj_map[k]
            out["adjusted_p_value"] = ap
            out["holm_adjusted_pvalue"] = ap
            out["is_significant_holm"] = rej
            out["holm_placeholder_used"] = None
            out["exclusion_reason"] = None
            if raw_min_p is not None and first_holm_threshold is not None:
                out["min_achievable_adjusted_pvalue"] = min(1.0, float(raw_min_p) * m_planned)
                out["can_pass_first_holm_threshold"] = bool(float(raw_min_p) < first_holm_threshold)
            else:
                out["min_achievable_adjusted_pvalue"] = None
                out["can_pass_first_holm_threshold"] = False
        else:
            out["adjusted_p_value"] = None
            out["holm_adjusted_pvalue"] = None
            out["is_significant_holm"] = False
            out["holm_placeholder_used"] = 1.0
            out["exclusion_reason"] = m_info["exclusion_reason"]
            out["min_achievable_adjusted_pvalue"] = None
            out["can_pass_first_holm_threshold"] = False
        adjusted[k] = out
    return adjusted
