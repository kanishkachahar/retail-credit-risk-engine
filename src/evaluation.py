"""
Banking Credit Risk Evaluation Metrics.

Covers discrimination (KS Statistic, Gini Coefficient, ROC-AUC, PR-AUC),
calibration (Brier Score, Expected Calibration Error), decile lift tables,
and bootstrap 95% confidence intervals.
"""

from typing import Callable, Dict, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve


def ks_statistic(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Kolmogorov-Smirnov statistic: max(TPR - FPR)."""
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    return float(np.max(tpr - fpr))


def gini_coefficient(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Gini = 2 * ROC-AUC - 1."""
    return float(2.0 * roc_auc_score(y_true, y_prob) - 1.0)


def ece_score(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error across equal-width probability bins."""
    y_arr = np.asarray(y_true, dtype=float)
    p_arr = np.asarray(y_prob, dtype=float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_arr)
    for i in range(n_bins):
        if i == n_bins - 1:
            mask = (p_arr >= bins[i]) & (p_arr <= bins[i + 1])
        else:
            mask = (p_arr >= bins[i]) & (p_arr < bins[i + 1])
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        ece += (cnt / n) * abs(float(y_arr[mask].mean()) - float(p_arr[mask].mean()))
    return float(ece)


def ks_rating(ks: float) -> str:
    if ks < 0.20:
        return "Poor"
    if ks < 0.30:
        return "Fair"
    if ks < 0.40:
        return "Good"
    if ks < 0.60:
        return "Very Good"
    return "Excellent"


def evaluate_binary_model(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    model_name: str = "Model",
    split_name: str = "Test",
) -> Dict[str, object]:
    """Compute complete banking discrimination + calibration metrics."""
    y_arr = np.asarray(y_true, dtype=int)
    p_arr = np.asarray(y_prob, dtype=float)
    auc = float(roc_auc_score(y_arr, p_arr))
    ks = ks_statistic(y_arr, p_arr)
    gini = 2.0 * auc - 1.0
    pr_auc = float(average_precision_score(y_arr, p_arr))
    brier = float(brier_score_loss(y_arr, p_arr))
    ece = ece_score(y_arr, p_arr)
    dr = float(y_arr.mean())
    naive_brier = dr * (1.0 - dr)

    return {
        "model": model_name,
        "split": split_name,
        "n": int(len(y_arr)),
        "actual_default_rate": round(dr, 4),
        "mean_pred_pd": round(float(p_arr.mean()), 4),
        "ks": round(ks, 4),
        "ks_rating": ks_rating(ks),
        "gini": round(gini, 4),
        "roc_auc": round(auc, 4),
        "pr_auc": round(pr_auc, 4),
        "brier": round(brier, 4),
        "naive_brier": round(naive_brier, 4),
        "ece": round(ece, 4),
    }


def bootstrap_metric_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_bootstrap: int = 200,
    sample_size: Optional[int] = None,
    alpha: float = 0.05,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """
    Compute point estimate and (1-alpha) percentile bootstrap confidence interval.
    Resamples the full evaluation split (len(y_true)) by default so CI widths reflect
    true sample size rather than subsampling artificially.
    """
    y_arr = np.asarray(y_true, dtype=int)
    p_arr = np.asarray(y_prob, dtype=float)
    point = float(metric_fn(y_arr, p_arr))

    rng = np.random.default_rng(seed)
    n = len(y_arr)
    m = n if sample_size is None else min(n, int(sample_size))
    vals = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=m)
        if y_arr[idx].sum() == 0 or y_arr[idx].sum() == m:
            continue
        vals.append(float(metric_fn(y_arr[idx], p_arr[idx])))

    lo = float(np.percentile(vals, 100 * alpha / 2))
    hi = float(np.percentile(vals, 100 * (1 - alpha / 2)))
    return round(point, 4), round(lo, 4), round(hi, 4)


def decile_table(y_true: np.ndarray, y_prob: np.ndarray) -> pd.DataFrame:
    """Build 10-decile calibration and capture-rate table (Decile 1 = lowest risk, 10 = highest)."""
    df = pd.DataFrame({"pd": np.asarray(y_prob, dtype=float), "default": np.asarray(y_true, dtype=int)})
    df["decile"] = pd.qcut(df["pd"].rank(method="first"), q=10, labels=range(1, 11)).astype(int)
    tbl = (
        df.groupby("decile")
        .agg(
            n=("default", "count"),
            defaults=("default", "sum"),
            avg_pd=("pd", "mean"),
            actual_dr=("default", "mean"),
        )
        .reset_index()
    )
    tbl["avg_pd_pct"] = (tbl["avg_pd"] * 100).round(2)
    tbl["actual_dr_pct"] = (tbl["actual_dr"] * 100).round(2)
    tbl["calib_gap_pp"] = (tbl["avg_pd_pct"] - tbl["actual_dr_pct"]).round(2)
    total_defs = tbl["defaults"].sum()
    tbl["default_share_pct"] = (tbl["defaults"] / max(total_defs, 1) * 100).round(2)
    return tbl[["decile", "n", "defaults", "avg_pd_pct", "actual_dr_pct", "calib_gap_pp", "default_share_pct"]]
