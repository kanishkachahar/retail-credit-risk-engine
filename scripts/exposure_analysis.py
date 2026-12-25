"""
Single-Borrower Exposure Comparison & Paired Bootstrap CI (2017 Mature OOT).

Loads saved models and validation-frozen thresholds strictly in read-only mode
(no retraining, no changes to models/ or reports/05_policy_thresholds.json):
  1. Compares XGB-Cutoff, a Validation-matched PD-only cutoff (same non-decline rate
     as Balanced on Validation), and Balanced (Approve + Review) on 2017 Mature OOT.
  2. Reports non-decline rate, total non-declined principal, 95th/99th percentile and
     maximum single-loan ECL, and actual/expected savings at the assumed 20% margin.
  3. Computes a 1,000-resample paired bootstrap 95% CI for (Balanced - XGB-Cutoff)
     actual savings on 2017 Mature OOT.

Outputs:
  - reports/05_exposure_comparison.csv
"""

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import load_config, resolve_path
from src.data_pipeline import FeaturePreprocessor
from src.expected_loss import ExpectedLossEngine


def _per_loan_actual_savings(
    decisions: np.ndarray,
    y_true: np.ndarray,
    ead: np.ndarray,
    lgd: float,
    margin: float,
    review_cost: float,
    review_recovery_eff: float,
) -> np.ndarray:
    """Return per-loan actual backtested savings vs Approve-All (sums to exact policy actual_savings)."""
    dec_m = decisions == "DECLINE"
    rev_m = decisions == "REVIEW"
    act_loss = y_true * ead * lgd
    opp_cost = (1.0 - y_true) * ead * margin
    # Declining avoids actual loss but incurs opportunity cost on good loans; review pays review_cost
    sav = np.where(dec_m, act_loss - opp_cost, 0.0)
    sav = np.where(rev_m, review_recovery_eff * act_loss - review_cost, sav)
    return sav


def main() -> None:
    cfg = load_config()
    proc_dir = resolve_path(cfg["paths"]["processed_dir"])
    models_dir = resolve_path(cfg["paths"]["models_dir"])
    reports_dir = resolve_path(cfg["paths"]["reports_dir"])
    target = cfg["data"]["target_column"]
    date_col = cfg["data"]["date_column"]
    el_cfg = cfg["expected_loss"]
    mature_cutoff = pd.Timestamp(cfg["monitoring"]["mature_oot_cutoff"])

    with open(reports_dir / "05_policy_thresholds.json", "r", encoding="utf-8") as f:
        thresholds = json.load(f)

    prep = FeaturePreprocessor.load(models_dir / "feature_preprocessor.pkl")
    cal_bundle = joblib.load(models_dir / "xgboost_challenger_calibrated.pkl")
    xgb_model = cal_bundle["xgb_model"]
    calibrator = cal_bundle["calibrator"]

    df_val = pd.read_csv(proc_dir / "val.csv", low_memory=False)
    df_test = pd.read_csv(proc_dir / "test.csv", low_memory=False)

    X_va = prep.transform_for_xgb(df_val)
    pd_va = calibrator.predict(xgb_model.predict_proba(X_va)[:, 1])
    ead_va = df_val["loan_amnt"].fillna(prep.train_numeric_medians_["loan_amnt"]).values

    engine = ExpectedLossEngine(el_cfg)
    ecl_va = engine.compute_ecl(pd_va, ead_va)

    bal_cfg = thresholds["constrained_ecl_thresholds"]["Balanced"]
    val_bal_decs = engine.apply_tier_policy(pd_va, ecl_va, bal_cfg)
    val_bal_non_dec_share = float((val_bal_decs != "DECLINE").mean())

    # Volume-matched PD-only cutoff frozen strictly on Validation
    pd_matched_cut = float(np.quantile(pd_va, val_bal_non_dec_share))
    xgb_top15_cut = float(bal_cfg["pd_review_threshold"])  # exact Val 85th percentile

    # Score 2017 Mature OOT
    mat_mask = (pd.to_datetime(df_test[date_col], errors="coerce") <= mature_cutoff).values
    df_m = df_test.loc[mat_mask].reset_index(drop=True)
    X_m = prep.transform_for_xgb(df_m)
    pd_m = calibrator.predict(xgb_model.predict_proba(X_m)[:, 1])
    y_m = df_m[target].values
    ead_m = df_m["loan_amnt"].fillna(prep.train_numeric_medians_["loan_amnt"]).values
    ecl_m = engine.compute_ecl(pd_m, ead_m)
    actl_m = engine.compute_actual_loss(y_m, ead_m)

    policies = [
        ("XGB-Cutoff", np.where(pd_m >= xgb_top15_cut, "DECLINE", "APPROVE")),
        ("PD-Only (Matched Volume)", np.where(pd_m >= pd_matched_cut, "DECLINE", "APPROVE")),
        ("Balanced (Approve + Review)", engine.apply_tier_policy(pd_m, ecl_m, bal_cfg)),
    ]

    rows = []
    decs_by_name = {}
    for label, decs in policies:
        decs_by_name[label] = decs
        non_dec = decs != "DECLINE"
        st = engine.evaluate_policy(label, label, decs, y_m, pd_m, ead_m, ecl_m, actl_m)
        ecls_kept = ecl_m[non_dec]
        rows.append(
            {
                "policy": label,
                "non_decline_pct": round(float(non_dec.mean() * 100.0), 2),
                "n_non_declined": int(non_dec.sum()),
                "principal_M": round(float(ead_m[non_dec].sum() / 1e6), 2),
                "p95_ecl_usd": round(float(np.percentile(ecls_kept, 95)), 2),
                "p99_ecl_usd": round(float(np.percentile(ecls_kept, 99)), 2),
                "max_ecl_usd": round(float(ecls_kept.max()), 2),
                "expected_savings_M": round(float(st["expected_savings"] / 1e6), 2),
                "actual_savings_M": round(float(st["actual_savings"] / 1e6), 2),
            }
        )

    out_df = pd.DataFrame(rows)
    out_path = reports_dir / "05_exposure_comparison.csv"
    out_df.to_csv(out_path, index=False)

    print("=" * 72)
    print(f"2017 MATURE OOT EXPOSURE COMPARISON (N = {len(y_m):,}, Val matched PD cut = {pd_matched_cut:.4f})")
    print("=" * 72)
    print(out_df.to_string(index=False))

    # Verify exact match with 05_policy_mature_vs_full.csv
    ref = pd.read_csv(reports_dir / "05_policy_mature_vs_full.csv").set_index("policy_code")
    bal_act_ref = round(float(ref.loc["Balanced", "actual_savings_mature"] / 1e6), 2)
    xgb_act_ref = round(float(ref.loc["XGB-Cutoff", "actual_savings_mature"] / 1e6), 2)
    assert abs(out_df.loc[out_df["policy"] == "Balanced (Approve + Review)", "actual_savings_M"].iloc[0] - bal_act_ref) <= 0.01
    assert abs(out_df.loc[out_df["policy"] == "XGB-Cutoff", "actual_savings_M"].iloc[0] - xgb_act_ref) <= 0.01

    # Paired bootstrap 95% CI (1,000 resamples) for Balanced minus XGB-Cutoff actual savings
    bal_per_loan = _per_loan_actual_savings(
        decs_by_name["Balanced (Approve + Review)"],
        y_m,
        ead_m,
        engine.lgd,
        engine.assumed_lifetime_margin,
        engine.review_cost,
        engine.review_recovery_eff,
    )
    xgb_per_loan = _per_loan_actual_savings(
        decs_by_name["XGB-Cutoff"],
        y_m,
        ead_m,
        engine.lgd,
        engine.assumed_lifetime_margin,
        engine.review_cost,
        engine.review_recovery_eff,
    )
    diff_per_loan = bal_per_loan - xgb_per_loan
    point_diff_M = float(diff_per_loan.sum() / 1e6)

    rng = np.random.default_rng(42)
    n = len(diff_per_loan)
    n_boot = 1000
    boot_diffs_M = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boot_diffs_M[b] = diff_per_loan[idx].sum() / 1e6

    ci_lo, ci_hi = np.percentile(boot_diffs_M, [2.5, 97.5])
    print(
        f"\nPaired Bootstrap (1,000 resamples) — Balanced minus XGB-Cutoff Actual Savings (2017 Mature OOT):"
        f"\n  Point diff = ${point_diff_M:+.2f}M | 95% CI = [${ci_lo:+.2f}M, ${ci_hi:+.2f}M]"
    )
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
