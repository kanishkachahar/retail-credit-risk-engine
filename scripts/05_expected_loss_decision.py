"""
Stage 05: Expected Credit Loss (ECL = PD x EAD x LGD) & Constrained Policy Engine.

Evaluates 7 underwriting policies on the untouched OOT Test split using
thresholds strictly frozen from the Validation split:
  A            : Approve All (baseline)
  B            : LR Scorecard top-15% decline cutoff
  C            : XGBoost top-15% decline cutoff
  Unconstrained: Analytical minimum-cost EL policy (operationally unviable)
  Growth       : Constrained EL 85% Approve /  5% Review / 10% Decline
  Balanced     : Constrained EL 80% Approve /  5% Review / 15% Decline  [RECOMMENDED]
  Conservative : Constrained EL 75% Approve / 10% Review / 15% Decline

Outputs:
  - reports/05_risk_band_summary.csv
  - reports/05_policy_comparison.csv
  - reports/05_pd_decile_table.csv
  - reports/05_policy_thresholds.json
  - reports/05_policy_comparison.png
"""

import json
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import load_config, resolve_path
from src.data_pipeline import FeaturePreprocessor
from src.evaluation import decile_table
from src.expected_loss import ExpectedLossEngine
from src.scorecard import CreditScorecard


def main() -> None:
    cfg = load_config()
    proc_dir = resolve_path(cfg["paths"]["processed_dir"])
    models_dir = resolve_path(cfg["paths"]["models_dir"])
    reports_dir = resolve_path(cfg["paths"]["reports_dir"])
    target = cfg["data"]["target_column"]
    el_cfg = cfg["expected_loss"]

    print("=" * 72)
    print("STAGE 05: EXPECTED CREDIT LOSS (ECL) & CONSTRAINED DECISION POLICIES")
    print("=" * 72)

    df_val = pd.read_csv(proc_dir / "val.csv", low_memory=False)
    df_test = pd.read_csv(proc_dir / "test.csv", low_memory=False)
    va_woe = pd.read_csv(proc_dir / "val_woe.csv")
    te_woe = pd.read_csv(proc_dir / "test_woe.csv")
    woe_feats = [c for c in va_woe.columns if c != target]

    prep = FeaturePreprocessor.load(models_dir / "feature_preprocessor.pkl")
    sc = CreditScorecard.load(models_dir / "logistic_scorecard.pkl")
    cal_bundle = joblib.load(models_dir / "xgboost_challenger_calibrated.pkl")
    xgb_model = cal_bundle["xgb_model"]
    calibrator = cal_bundle["calibrator"]

    X_va = prep.transform_for_xgb(df_val)
    X_te = prep.transform_for_xgb(df_test)
    y_va = df_val[target].values
    y_te = df_test[target].values

    pd_va = calibrator.predict(xgb_model.predict_proba(X_va)[:, 1])
    pd_te = calibrator.predict(xgb_model.predict_proba(X_te)[:, 1])
    lr_va = sc.predict_proba(va_woe[woe_feats], calibrated=True)
    lr_te = sc.predict_proba(te_woe[woe_feats], calibrated=True)

    ead_va = df_val["loan_amnt"].fillna(prep.train_numeric_medians_["loan_amnt"]).values
    ead_te = df_test["loan_amnt"].fillna(prep.train_numeric_medians_["loan_amnt"]).values

    engine = ExpectedLossEngine(el_cfg)
    ecl_va = engine.compute_ecl(pd_va, ead_va)
    ecl_te = engine.compute_ecl(pd_te, ead_te)
    actl_te = engine.compute_actual_loss(y_te, ead_te)

    # 1. PD Decile Table & Risk Band Summary
    dec_df = decile_table(y_te, pd_te)
    dec_df.to_csv(reports_dir / "05_pd_decile_table.csv", index=False)

    band_df = engine.risk_band_summary(pd_te, ead_te, y_te)
    band_df.to_csv(reports_dir / "05_risk_band_summary.csv", index=False)
    print("\nOOT Risk Band Summary:")
    print(band_df.to_string(index=False))

    # 2. Freeze ALL Policy Thresholds on Validation Split ONLY
    lr_val_cut = float(np.percentile(lr_va, 85))
    xgb_val_cut = float(np.percentile(pd_va, 85))

    thresholds = {
        "lgd": engine.lgd,
        "review_cost": engine.review_cost,
        "review_recovery_eff": engine.review_recovery_eff,
        "decline_opp_cost": engine.decline_opp_cost,
        "lr_top15_pd_cutoff": round(lr_val_cut, 6),
        "xgb_top15_pd_cutoff": round(xgb_val_cut, 6),
        "constrained_ecl_thresholds": {},
    }

    policy_decisions = {
        ("Approve-All", "Approve All (Baseline)"): np.full(len(y_te), "APPROVE"),
        ("LR-Cutoff", "LR Scorecard Cutoff (Top-15% Decline)"): np.where(lr_te >= lr_val_cut, "DECLINE", "APPROVE"),
        ("XGB-Cutoff", "XGBoost Cutoff (Top-15% Decline)"): np.where(pd_te >= xgb_val_cut, "DECLINE", "APPROVE"),
        ("Unconstrained", "Unconstrained Min-Cost EL"): engine.apply_unconstrained_min_cost(pd_te, ead_te),
    }

    for pcode, pspec in el_cfg["policies"].items():
        rev_t, dec_t = engine.fit_constrained_thresholds(
            ecl_va, approve_pct=float(pspec["approve_pct"]), review_pct=float(pspec["review_pct"])
        )
        thresholds["constrained_ecl_thresholds"][pcode] = {
            "review_threshold": rev_t,
            "decline_threshold": dec_t,
            "target_approve_pct": pspec["approve_pct"],
            "target_review_pct": pspec["review_pct"],
            "target_decline_pct": pspec["decline_pct"],
        }
        rec_tag = " [RECOMMENDED]" if pcode == el_cfg["recommended_policy"] else ""
        label = (
            f"Constrained EL {pcode} "
            f"({int(pspec['approve_pct']*100)}/{int(pspec['review_pct']*100)}/{int(pspec['decline_pct']*100)}){rec_tag}"
        )
        policy_decisions[(pcode, label)] = engine.apply_ecl_policy(ecl_te, rev_t, dec_t)

    # Save frozen thresholds JSON (consumed by Stage 06, Stage 07, and Streamlit App)
    with open(reports_dir / "05_policy_thresholds.json", "w", encoding="utf-8") as f:
        json.dump(thresholds, f, indent=2)

    # Save lightweight OOT sample (25k rows) for real-time Macro Stress-Testing in Streamlit
    rng = np.random.default_rng(42)
    sample_n = min(25_000, len(y_te))
    s_idx = np.sort(rng.choice(len(y_te), size=sample_n, replace=False))
    stress_df = pd.DataFrame(
        {
            "calibrated_pd": np.round(pd_te[s_idx], 5),
            "loan_amnt": np.round(ead_te[s_idx], 2),
            "actual_default": y_te[s_idx].astype(int),
        }
    )
    stress_df.to_csv(reports_dir / "05_oot_stress_sample.csv", index=False)

    # 3. Evaluate all 7 policies on OOT Test
    rows = []
    for (code, name), decs in policy_decisions.items():
        rows.append(engine.evaluate_policy(code, name, decs, y_te, ecl_te, actl_te))
    policy_df = pd.DataFrame(rows)
    policy_df.to_csv(reports_dir / "05_policy_comparison.csv", index=False)

    print("\n7-Policy Comparison on OOT Test (Validation-Frozen Thresholds):")
    cols = [
        "policy_code", "approve_pct", "review_pct", "decline_pct",
        "approved_bad_rate_pct", "expected_savings", "actual_savings", "exp_cost_per_loan",
    ]
    print(policy_df[cols].to_string(index=False))

    # 4. Visualization (Policy Savings + Approved Bad Rate + Decision Mix)
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))

    viable = policy_df[policy_df["policy_code"] != "Unconstrained"].reset_index(drop=True)
    x = np.arange(len(viable))
    w = 0.36

    # (a) Expected vs Actual Savings ($M)
    axes[0].bar(x - w / 2, viable["expected_savings"] / 1e6, width=w, color="#2E86AB", label="Expected Savings ($M)")
    axes[0].bar(x + w / 2, viable["actual_savings"] / 1e6, width=w, color="#27AE60", label="Backtested Actual Savings ($M)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(viable["policy_code"], rotation=20, ha="right", fontweight="bold", fontsize=8.5)
    axes[0].set_ylabel("Savings vs Approve-All ($ Millions)")
    axes[0].set_title("Policy Savings vs Approve-All (OOT Test)", fontweight="bold")
    axes[0].legend(fontsize=8.5)

    # (b) Approved Bad Rate
    bar_c = ["#95A5A6" if c == "Approve-All" else ("#27AE60" if c == "Balanced" else "#3498DB") for c in viable["policy_code"]]
    axes[1].bar(viable["policy_code"], viable["approved_bad_rate_pct"], color=bar_c, alpha=0.9)
    axes[1].tick_params(axis="x", rotation=20, labelsize=8.5)
    axes[1].set_ylabel("Approved Portfolio Bad Rate (%)")
    axes[1].set_title("Approved Pool Default Rate by Policy", fontweight="bold")
    for idx, val in enumerate(viable["approved_bad_rate_pct"]):
        axes[1].text(idx, val + 0.3, f"{val:.1f}%", ha="center", fontsize=9)

    # (c) Stacked Decision Mix
    axes[2].bar(viable["policy_code"], viable["approve_pct"], color="#27AE60", label="APPROVE")
    axes[2].bar(viable["policy_code"], viable["review_pct"], bottom=viable["approve_pct"], color="#F39C12", label="REVIEW")
    axes[2].bar(
        viable["policy_code"],
        viable["decline_pct"],
        bottom=viable["approve_pct"] + viable["review_pct"],
        color="#E74C3C",
        label="DECLINE",
    )
    axes[2].tick_params(axis="x", rotation=20, labelsize=8.5)
    axes[2].set_ylabel("Share of Applications (%)")
    axes[2].set_title("Decision Mix Across Policies", fontweight="bold")
    axes[2].legend(loc="lower right", fontsize=8.5)

    plt.tight_layout()
    plt.savefig(reports_dir / "05_policy_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("\nSaved Stage 05 outputs successfully.")


if __name__ == "__main__":
    main()
