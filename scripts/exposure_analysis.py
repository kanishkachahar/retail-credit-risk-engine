"""
Single-Borrower Exposure Comparison & Paired Bootstrap CIs (2017 Mature OOT).

Loads saved models and validation-frozen thresholds strictly in read-only mode
(no retraining, no changes to models/ or reports/05_policy_thresholds.json):
  1. Compares XGB-Cutoff, a Validation volume-matched PD-only cutoff, a Validation
     principal-matched PD-only cutoff, and Balanced (Approve + Review) on 2017 Mature OOT.
  2. Reports non-decline rate, principal, realised loss per $100 lent, 95th/99th
     percentile and maximum single-loan ECL, and expected/backtested savings at the
     assumed 20% lifetime margin and 60% LGD.
  3. Computes 1,000-resample paired bootstrap 95% CIs for Balanced minus each PD-only
     policy, both by loan and by origination month (11 monthly clusters in 2017 OOT).

Outputs:
  - reports/05_exposure_comparison.csv
  - reports/05_exposure_bootstrap.csv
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


def _per_loan_backtested_savings(
    decisions: np.ndarray,
    y_true: np.ndarray,
    ead: np.ndarray,
    lgd: float,
    margin: float,
    review_cost: float,
    review_recovery_eff: float,
) -> np.ndarray:
    """Return per-loan backtested savings vs Approve-All (sums to exact policy actual_savings)."""
    dec_m = decisions == "DECLINE"
    rev_m = decisions == "REVIEW"
    act_loss = y_true * ead * lgd
    opp_cost = (1.0 - y_true) * ead * margin
    sav = np.where(dec_m, act_loss - opp_cost, 0.0)
    sav = np.where(rev_m, review_recovery_eff * act_loss - review_cost, sav)
    return sav


def _find_principal_matched_pd_cutoff(pd_va: np.ndarray, ead_va: np.ndarray, target_principal: float) -> float:
    """Find the lowest PD threshold on Validation whose kept loans (PD < cut) match target_principal."""
    order = np.argsort(pd_va, kind="mergesort")
    pd_sorted = pd_va[order]
    cum_ead = np.cumsum(ead_va[order])
    idx = int(np.searchsorted(cum_ead, target_principal, side="left"))
    idx = min(max(idx, 0), len(pd_sorted) - 1)
    return float(pd_sorted[idx])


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
    val_bal_non_dec = val_bal_decs != "DECLINE"
    val_bal_non_dec_share = float(val_bal_non_dec.mean())
    val_bal_principal = float(ead_va[val_bal_non_dec].sum())

    # Freeze both matched PD-only cutoffs strictly on Validation
    xgb_top15_cut = float(bal_cfg["pd_review_threshold"])  # exact Val 85th percentile
    pd_matched_vol_cut = float(np.quantile(pd_va, val_bal_non_dec_share))
    pd_matched_prin_cut = _find_principal_matched_pd_cutoff(pd_va, ead_va, val_bal_principal)

    # Score 2017 Mature OOT
    te_dates = pd.to_datetime(df_test[date_col], errors="coerce")
    mat_mask = (te_dates <= mature_cutoff).values
    df_m = df_test.loc[mat_mask].reset_index(drop=True)
    months_m = pd.to_datetime(df_m[date_col], errors="coerce").dt.to_period("M").astype(str).values
    X_m = prep.transform_for_xgb(df_m)
    pd_m = calibrator.predict(xgb_model.predict_proba(X_m)[:, 1])
    y_m = df_m[target].values
    ead_m = df_m["loan_amnt"].fillna(prep.train_numeric_medians_["loan_amnt"]).values
    ecl_m = engine.compute_ecl(pd_m, ead_m)
    actl_m = engine.compute_actual_loss(y_m, ead_m)

    policies = [
        ("XGB-Cutoff", np.where(pd_m >= xgb_top15_cut, "DECLINE", "APPROVE")),
        ("PD-Only (Matched Volume)", np.where(pd_m >= pd_matched_vol_cut, "DECLINE", "APPROVE")),
        ("PD-Only (Matched Principal)", np.where(pd_m >= pd_matched_prin_cut, "DECLINE", "APPROVE")),
        ("Balanced (Approve + Review)", engine.apply_tier_policy(pd_m, ecl_m, bal_cfg)),
    ]

    rows = []
    decs_by_name = {}
    for label, decs in policies:
        decs_by_name[label] = decs
        non_dec = decs != "DECLINE"
        st = engine.evaluate_policy(label, label, decs, y_m, pd_m, ead_m, ecl_m, actl_m)
        ecls_kept = ecl_m[non_dec]
        prin_kept = float(ead_m[non_dec].sum())
        loss_kept = float(actl_m[non_dec].sum())
        loss_per_100 = (loss_kept / prin_kept * 100.0) if prin_kept > 0 else 0.0
        rows.append(
            {
                "policy": label,
                "non_decline_pct": round(float(non_dec.mean() * 100.0), 2),
                "n_non_declined": int(non_dec.sum()),
                "principal_M": round(prin_kept / 1e6, 2),
                "realised_loss_per_100_lent": round(loss_per_100, 2),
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

    print("=" * 78)
    print(
        f"2017 MATURE OOT EXPOSURE COMPARISON (N = {len(y_m):,})\n"
        f"Val PD cuts: XGB-Cutoff={xgb_top15_cut:.4f} | Vol-Matched={pd_matched_vol_cut:.4f} | Prin-Matched={pd_matched_prin_cut:.4f}"
    )
    print("=" * 78)
    print(out_df.to_string(index=False))

    # Verify exact match with 05_policy_mature_vs_full.csv
    ref = pd.read_csv(reports_dir / "05_policy_mature_vs_full.csv").set_index("policy_code")
    bal_act_ref = round(float(ref.loc["Balanced", "actual_savings_mature"] / 1e6), 2)
    xgb_act_ref = round(float(ref.loc["XGB-Cutoff", "actual_savings_mature"] / 1e6), 2)
    assert abs(out_df.loc[out_df["policy"] == "Balanced (Approve + Review)", "actual_savings_M"].iloc[0] - bal_act_ref) <= 0.01
    assert abs(out_df.loc[out_df["policy"] == "XGB-Cutoff", "actual_savings_M"].iloc[0] - xgb_act_ref) <= 0.01

    # Paired bootstrap 95% CIs (1,000 resamples): by loan AND by month (11 monthly clusters)
    bal_per_loan = _per_loan_backtested_savings(
        decs_by_name["Balanced (Approve + Review)"],
        y_m,
        ead_m,
        engine.lgd,
        engine.assumed_lifetime_margin,
        engine.review_cost,
        engine.review_recovery_eff,
    )
    unique_months = sorted(np.unique(months_m))
    n_months = len(unique_months)
    n_loans = len(y_m)
    n_boot = 1000

    boot_rows = []
    for idx_comp, comp_name in enumerate(["XGB-Cutoff", "PD-Only (Matched Volume)", "PD-Only (Matched Principal)"]):
        comp_per_loan = _per_loan_backtested_savings(
            decs_by_name[comp_name],
            y_m,
            ead_m,
            engine.lgd,
            engine.assumed_lifetime_margin,
            engine.review_cost,
            engine.review_recovery_eff,
        )
        diff = bal_per_loan - comp_per_loan
        point_diff_M = float(diff.sum() / 1e6)

        # (a) Loan-level paired bootstrap
        rng_l = np.random.default_rng(42 + idx_comp)
        loan_boots = np.empty(n_boot, dtype=float)
        for b in range(n_boot):
            sample_idx = rng_l.integers(0, n_loans, size=n_loans)
            loan_boots[b] = diff[sample_idx].sum() / 1e6
        l_lo, l_hi = np.percentile(loan_boots, [2.5, 97.5])
        boot_rows.append(
            {
                "comparison": f"Balanced minus {comp_name}",
                "resample_unit": "loan",
                "n_units": n_loans,
                "n_resamples": n_boot,
                "point_diff_M": round(point_diff_M, 2),
                "ci_low_M": round(float(l_lo), 2),
                "ci_high_M": round(float(l_hi), 2),
                "excludes_zero_5pct": bool((l_lo > 0) or (l_hi < 0)),
            }
        )

        # (b) Monthly block paired bootstrap (11 monthly clusters in 2017 OOT)
        monthly_sums = np.array([diff[months_m == m].sum() / 1e6 for m in unique_months], dtype=float)
        rng_m = np.random.default_rng(142 + idx_comp)
        month_boots = np.empty(n_boot, dtype=float)
        for b in range(n_boot):
            m_idx = rng_m.integers(0, n_months, size=n_months)
            month_boots[b] = monthly_sums[m_idx].sum()
        m_lo, m_hi = np.percentile(month_boots, [2.5, 97.5])
        boot_rows.append(
            {
                "comparison": f"Balanced minus {comp_name}",
                "resample_unit": "month",
                "n_units": n_months,
                "n_resamples": n_boot,
                "point_diff_M": round(point_diff_M, 2),
                "ci_low_M": round(float(m_lo), 2),
                "ci_high_M": round(float(m_hi), 2),
                "excludes_zero_5pct": bool((m_lo > 0) or (m_hi < 0)),
            }
        )

    boot_df = pd.DataFrame(boot_rows)
    boot_path = reports_dir / "05_exposure_bootstrap.csv"
    boot_df.to_csv(boot_path, index=False)

    print("\nPaired Bootstrap 95% CIs (2017 Mature OOT Backtested Savings, $M):")
    print(boot_df.to_string(index=False))
    print(f"\nSaved {out_path} and {boot_path}")


if __name__ == "__main__":
    main()
