"""
Stage 07: Model Explainability — LR WOE Adverse-Action Reason Codes + XGBoost SHAP.

Produces:
  - Intrinsic linear WOE reason codes for every DECLINE and REVIEW applicant in OOT Test
  - Global & local SHAP explainability for the XGBoost Challenger (stratified 5,000-row sample)
  - Side-by-side feature ranking agreement between LR Scorecard (IV / |coef|) and XGBoost (SHAP)
  - Sample applicant explanation walkthrough (Approve / Review / Decline cases)

Outputs:
  - reports/07_reason_code_frequency.csv
  - reports/07_shap_global_importance.csv
  - reports/07_sample_explanations.csv
  - reports/07_lr_vs_xgb_feature_rank.csv
  - reports/07_shap_summary.png
  - reports/07_shap_bar.png
  - reports/07_shap_dependence_fico.png
  - reports/07_shap_dependence_loan_to_revenue.png
  - reports/07_shap_dependence_dti.png
  - reports/07_shap_dependence_loan_amnt.png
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
import shap

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.binning import WOEBinner
from src.config import load_config, resolve_path
from src.data_pipeline import FeaturePreprocessor
from src.expected_loss import ExpectedLossEngine
from src.explainability import AdverseActionExplainer
from src.scorecard import CreditScorecard


def main() -> None:
    cfg = load_config()
    proc_dir = resolve_path(cfg["paths"]["processed_dir"])
    models_dir = resolve_path(cfg["paths"]["models_dir"])
    reports_dir = resolve_path(cfg["paths"]["reports_dir"])
    target = cfg["data"]["target_column"]

    print("=" * 72)
    print("STAGE 07: ADVERSE-ACTION REASON CODES & SHAP EXPLAINABILITY")
    print("=" * 72)

    df_te = pd.read_csv(proc_dir / "test.csv", low_memory=False).reset_index(drop=True)
    te_woe = pd.read_csv(proc_dir / "test_woe.csv").reset_index(drop=True)
    woe_feats = [c for c in te_woe.columns if c != target]

    prep = FeaturePreprocessor.load(models_dir / "feature_preprocessor.pkl")
    binner = WOEBinner.load(models_dir / "woe_binner.pkl")
    sc = CreditScorecard.load(models_dir / "logistic_scorecard.pkl")
    cal_bundle = joblib.load(models_dir / "xgboost_challenger_calibrated.pkl")
    xgb_model = cal_bundle["xgb_model"]
    calibrator = cal_bundle["calibrator"]

    with open(reports_dir / "05_policy_thresholds.json", "r", encoding="utf-8") as f:
        rec_policy = cfg["expected_loss"]["recommended_policy"]
        rec_cfg = json.load(f)["constrained_ecl_thresholds"][rec_policy]
    rec_rev = float(rec_cfg["review_threshold"])
    rec_dec = float(rec_cfg["decline_threshold"])

    X_te_xgb = prep.transform_for_xgb(df_te)
    pd_xgb = calibrator.predict(xgb_model.predict_proba(X_te_xgb)[:, 1])
    pd_lr = sc.predict_proba(te_woe[woe_feats], calibrated=True)
    scores_lr = sc.predict_score(te_woe[woe_feats])

    engine = ExpectedLossEngine(cfg["expected_loss"])
    ead_te = df_te["loan_amnt"].fillna(prep.train_numeric_medians_["loan_amnt"]).values
    ecl_te = engine.compute_ecl(pd_xgb, ead_te)
    policy_decs = engine.apply_ecl_policy(ecl_te, rec_rev, rec_dec)

    # 1. Batch LR WOE Adverse Action Reason Codes for all DECLINE + REVIEW cases
    explainer_lr = AdverseActionExplainer(sc, cfg["reason_codes"])
    reasons_df = explainer_lr.explain_batch(te_woe[woe_feats], policy_decs, only_adverse=True)
    print(f"Generated LR reason codes for {len(reasons_df):,} DECLINE/REVIEW OOT applications.")

    all_r = pd.concat([reasons_df["reason_1"], reasons_df["reason_2"], reasons_df["reason_3"]])
    freq_df = all_r.value_counts().reset_index()
    freq_df.columns = ["feature", "count"]
    freq_df["share_pct"] = (freq_df["count"] / freq_df["count"].sum() * 100).round(2)
    freq_df["label"] = freq_df["feature"].map(cfg["reason_codes"]["feature_labels"]).fillna(freq_df["feature"])
    freq_df.to_csv(reports_dir / "07_reason_code_frequency.csv", index=False)
    print("\nTop Adverse-Action Reason Code Frequency:")
    print(freq_df.to_string(index=False))

    # 2. XGBoost Global SHAP (stratified 5,000-row sample from OOT Test)
    y_te = df_te[target].values
    rng = np.random.default_rng(42)
    idx_pos = np.where(y_te == 1)[0]
    idx_neg = np.where(y_te == 0)[0]
    n_pos = min(2500, len(idx_pos))
    n_neg = min(2500, len(idx_neg))
    sample_idx = np.sort(
        np.concatenate([rng.choice(idx_pos, n_pos, replace=False), rng.choice(idx_neg, n_neg, replace=False)])
    )
    X_shap = X_te_xgb.iloc[sample_idx].copy()
    print(f"\nComputing TreeSHAP values on stratified sample of {len(X_shap):,} OOT loans...")
    tree_explainer = shap.TreeExplainer(xgb_model)
    shap_values = tree_explainer.shap_values(X_shap)
    if isinstance(shap_values, list):
        shap_values = shap_values[1]

    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    shap_global = (
        pd.DataFrame(
            {
                "feature": [c.replace("_enc", "") for c in X_shap.columns],
                "encoded_col": list(X_shap.columns),
                "mean_abs_shap": np.round(mean_abs_shap, 4),
            }
        )
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    shap_global["rank_shap"] = np.arange(1, len(shap_global) + 1)
    shap_global.to_csv(reports_dir / "07_shap_global_importance.csv", index=False)
    print("\nXGBoost Global SHAP Importance:")
    print(shap_global[["rank_shap", "feature", "mean_abs_shap"]].to_string(index=False))

    # 3. Feature Importance Agreement: LR WOE IV vs XGBoost SHAP
    iv_df = binner.get_iv_summary()[["feature", "iv"]].copy()
    iv_df["rank_iv"] = np.arange(1, len(iv_df) + 1)
    rank_comp = pd.merge(
        shap_global[["feature", "mean_abs_shap", "rank_shap"]],
        iv_df,
        on="feature",
        how="outer",
    ).sort_values("rank_shap")
    rank_comp.to_csv(reports_dir / "07_lr_vs_xgb_feature_rank.csv", index=False)

    # 4. Sample Local Explanations (5 representative applicants spanning Approve/Review/Decline)
    sample_cases = []
    case_specs = [
        ("Low-Risk Approve", np.where((policy_decs == "APPROVE") & (pd_xgb < 0.12))[0]),
        ("Typical Approve", np.where((policy_decs == "APPROVE") & (pd_xgb >= 0.15) & (pd_xgb <= 0.22))[0]),
        ("Borderline Review", np.where(policy_decs == "REVIEW")[0]),
        ("High-Risk Decline", np.where((policy_decs == "DECLINE") & (pd_xgb >= 0.35))[0]),
        ("Large-Exposure Decline", np.where((policy_decs == "DECLINE") & (ead_te >= 25000))[0]),
    ]
    used = set()
    for case_label, candidates in case_specs:
        pick = None
        for idx in candidates:
            if int(idx) not in used:
                pick = int(idx)
                used.add(pick)
                break
        if pick is None:
            continue
        single_exp = explainer_lr.explain_single(te_woe[woe_feats].iloc[pick], int(scores_lr[pick]), str(policy_decs[pick]))
        r_list = [f"{r['feature']} ({r['score_points_impact']:+.1f} pts)" for r in single_exp["top_reasons"]]
        sample_cases.append(
            {
                "case_profile": case_label,
                "row_index": pick,
                "actual_default": int(y_te[pick]),
                "fico_n": round(float(df_te.loc[pick, "fico_n"]), 1) if "fico_n" in df_te.columns else np.nan,
                "dti_n": round(float(df_te.loc[pick, "dti_n"]), 2) if "dti_n" in df_te.columns else np.nan,
                "loan_amnt": round(float(ead_te[pick]), 0),
                "revenue": round(float(df_te.loc[pick, "revenue"]), 0) if "revenue" in df_te.columns else np.nan,
                "loan_to_revenue": round(float(df_te.loc[pick, "loan_to_revenue"]), 3),
                "lr_score": int(scores_lr[pick]),
                "pd_lr_cal": round(float(pd_lr[pick]), 4),
                "pd_xgb_cal": round(float(pd_xgb[pick]), 4),
                "ecl_usd": round(float(ecl_te[pick]), 2),
                "policy_decision": str(policy_decs[pick]),
                "top_3_reason_codes": " | ".join(r_list),
            }
        )
    sample_df = pd.DataFrame(sample_cases)
    sample_df.to_csv(reports_dir / "07_sample_explanations.csv", index=False)

    # 5. SHAP Plots (clean, readable, matching dashboard tabs)
    display_names = [c.replace("_enc", "") for c in X_shap.columns]

    # Beeswarm summary
    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, X_shap, feature_names=display_names, show=False, max_display=10)
    plt.title("XGBoost SHAP Summary (OOT Stratified Sample)", fontweight="bold")
    plt.tight_layout()
    plt.savefig(reports_dir / "07_shap_summary.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Global bar plot
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(9, 5.5))
    sg_plot = shap_global.sort_values("mean_abs_shap", ascending=True)
    ax.barh(sg_plot["feature"], sg_plot["mean_abs_shap"], color="#E74C3C", alpha=0.88)
    ax.set_xlabel("Mean |SHAP Value| (Log-Odds Impact)")
    ax.set_title("Global Feature Importance via TreeSHAP (OOT Test)", fontweight="bold")
    for idx, val in enumerate(sg_plot["mean_abs_shap"]):
        ax.text(val + 0.004, idx, f"{val:.3f}", va="center", fontsize=8.5)
    plt.tight_layout()
    plt.savefig(reports_dir / "07_shap_bar.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Dependence plots for top 4 numeric risk drivers
    dep_specs = [
        ("fico_n", "07_shap_dependence_fico.png", "SHAP Dependence: FICO Score (fico_n)"),
        ("loan_to_revenue", "07_shap_dependence_loan_to_revenue.png", "SHAP Dependence: Loan-to-Revenue Ratio"),
        ("dti_n", "07_shap_dependence_dti.png", "SHAP Dependence: Debt-to-Income (dti_n)"),
        ("loan_amnt", "07_shap_dependence_loan_amnt.png", "SHAP Dependence: Loan Amount ($)"),
    ]
    for col, fname, title in dep_specs:
        if col not in X_shap.columns:
            continue
        col_idx = list(X_shap.columns).index(col)
        fig, ax = plt.subplots(figsize=(8, 4.8))
        x_vals = X_shap[col].values
        s_vals = shap_values[:, col_idx]
        # Clip extreme 99.5th percentile on x for clean visuals
        hi = np.nanpercentile(x_vals, 99.5)
        lo = np.nanpercentile(x_vals, 0.5)
        mask = (x_vals >= lo) & (x_vals <= hi)
        sc_plot = ax.scatter(x_vals[mask], s_vals[mask], c=s_vals[mask], cmap="coolwarm", s=8, alpha=0.55)
        ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
        ax.set_xlabel(col)
        ax.set_ylabel("SHAP Value (Impact on Log-Odds of Default)")
        ax.set_title(title, fontweight="bold")
        plt.colorbar(sc_plot, ax=ax, label="SHAP Value")
        plt.tight_layout()
        plt.savefig(reports_dir / fname, dpi=150, bbox_inches="tight")
        plt.close()

    print("\nSaved Stage 07 outputs successfully.")


if __name__ == "__main__":
    main()
