"""
Population Stability Index (PSI) & Characteristic Stability Index (CSI) Monitoring.

Standard banking thresholds:
  < 0.10        -> GREEN  (Stable)
  0.10 to 0.25  -> AMBER  (Monitor / Investigate)
  >= 0.25       -> RED    (Significant Shift / Retrain Candidate)
"""

from typing import Optional
import numpy as np
import pandas as pd


def psi_status(value: float, amber: float = 0.10, red: float = 0.25) -> str:
    """Classify PSI/CSI value into GREEN / AMBER / RED traffic-light status."""
    if np.isnan(value):
        return "UNKNOWN"
    if value < amber:
        return "GREEN"
    if value < red:
        return "AMBER"
    return "RED"


def calculate_psi(
    expected: np.ndarray,
    actual: np.ndarray,
    buckets: int = 10,
    eps: float = 1e-6,
) -> float:
    """
    Calculate Population Stability Index (PSI) using quantile breakpoints
    derived strictly from the baseline (expected) distribution.
    """
    exp_arr = np.asarray(expected, dtype=float)
    act_arr = np.asarray(actual, dtype=float)
    exp_arr = exp_arr[~np.isnan(exp_arr)]
    act_arr = act_arr[~np.isnan(act_arr)]
    if len(exp_arr) == 0 or len(act_arr) == 0:
        return float("nan")

    quantiles = np.linspace(0.0, 100.0, buckets + 1)
    edges = np.unique(np.percentile(exp_arr, quantiles))
    if len(edges) < 2:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf

    exp_counts, _ = np.histogram(exp_arr, bins=edges)
    act_counts, _ = np.histogram(act_arr, bins=edges)

    exp_pct = np.where(exp_counts == 0, eps, exp_counts / exp_counts.sum())
    act_pct = np.where(act_counts == 0, eps, act_counts / act_counts.sum())

    psi_val = float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))
    return round(psi_val, 4)


def compute_csi(
    binner,
    feature: str,
    baseline_series: pd.Series,
    monitor_series: pd.Series,
    eps: float = 1e-6,
) -> float:
    """
    Compute Characteristic Stability Index (CSI) for a feature using the exact
    WOEBinner bins fitted on the training baseline.
    """
    if binner is None or feature not in binner.woe_maps_:
        if pd.api.types.is_numeric_dtype(baseline_series):
            return calculate_psi(baseline_series.to_numpy(), monitor_series.to_numpy(), eps=eps)
        return float("nan")

    if feature in binner.cat_feats_:
        cats = list(binner.woe_maps_[feature].keys())
        b = binner._normalize_cat(baseline_series, binner.missing_label)
        m = binner._normalize_cat(monitor_series, binner.missing_label)
        b_counts = np.array([(b == c).sum() for c in cats], dtype=float)
        m_counts = np.array([(m == c).sum() for c in cats], dtype=float)
    else:
        edges = np.array(binner.bins_[feature], dtype=float)
        edges[0] = -np.inf
        edges[-1] = np.inf
        b_vals = pd.to_numeric(baseline_series, errors="coerce").dropna().to_numpy()
        m_vals = pd.to_numeric(monitor_series, errors="coerce").dropna().to_numpy()
        b_counts, _ = np.histogram(b_vals, bins=edges)
        m_counts, _ = np.histogram(m_vals, bins=edges)
        b_counts = b_counts.astype(float)
        m_counts = m_counts.astype(float)

    b_pct = np.where(b_counts == 0, eps, b_counts / max(b_counts.sum(), 1.0))
    m_pct = np.where(m_counts == 0, eps, m_counts / max(m_counts.sum(), 1.0))
    return round(float(np.sum((m_pct - b_pct) * np.log(m_pct / b_pct))), 4)
