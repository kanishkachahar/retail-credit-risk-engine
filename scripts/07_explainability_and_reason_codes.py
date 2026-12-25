"""
Stage 07: Decision-Aligned Explainability — XGBoost TreeSHAP + Exposure-Trigger Reason Codes.

Produces:
  - Decision-aligned adverse-action reason codes for every DECLINE and REVIEW OOT
    applicant via the single shared `XGBoostReasonCodeExplainer` (raw XGBoost log-odds
    TreeSHAP before Isotonic calibration + explicit exposure reason when ECL triggers)
  - Strict risk-increasing filtering (SHAP > 0 only; empty [] for APPROVE)
  - Fair-lending guardrail: `addr_state` excluded from customer-facing reasons and
    logged in an internal governance table (`07_internal_fair_lending_state_audit.csv`)
  - Global & dependence TreeSHAP plots + LR IV vs XGBoost SHAP rank comparison
  - Representative sample walkthrough including PD-only decline, ECL-only decline,
    BOTH decline, Review, and Approve

Outputs:
  - reports/07_reason_code_frequency.csv
  - reports/07_trigger_breakdown.csv
  - reports/07_internal_fair_lending_state_audit.csv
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
from src.explainability import XGBoostReasonCodeExplainer
from src.scorecard import CreditScorecard


def main() -> None:
    cfg = load_config()
    proc_dir = resolve_path(cfg["paths"]["processed_dir"])
    models_dir = resolve_path(cfg["paths"]["models_dir"])
    reports_dir = resolve_path(cfg["paths"]["reports_dir"])
    target = cfg["data"]["target_column"]

    print("=" * 72)
    print("STAGE 07: DECISION-ALIGNED SHAP REASON CODES & EXPLAINABILITY")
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
        thresh_json = json.load(f)
        rec_policy = thresh_json.get("recommended_policy", cfg["expected_loss"]["recommended_policy"])
        rec_cfg = thresh_json["constrained_ecl_thresholds"][rec_policy]

    X_te_xgb = prep.transform_for_xgb(df_te).reset_index(drop=True)
    pd_xgb = calibrator.predict(xgb_model.predict_proba(X_te_xgb)[:, 1])
    pd_lr = sc.predict_proba(te_woe[woe_feats], calibrated=True)
    scores_lr = sc.predict_score(te_woe[woe_feats])

    engine = ExpectedLossEngine(cfg["expected_loss"])
    ead_te = df_te["loan_amnt"].fillna(prep.train_numeric_medians_["loan_amnt"]).values
    ecl_te = engine.compute_ecl(pd_xgb, ead_te)
    policy_decs, policy_triggers = engine.diagnose_policy_trigger(pd_xgb, ecl_te, rec_cfg)

    # Trigger breakdown across OOT Test
    trig_rows = []
    for dec_lbl in ["APPROVE", "REVIEW", "DECLINE"]:
        for tr_lbl in ["NONE", "PD", "ECL", "BOTH"]:
            cnt = int(((policy_decs == dec_lbl) & (policy_triggers == tr_lbl)).sum())
            if cnt > 0:
                trig_rows.append(
                    {
                        "decision": dec_lbl,
                        "trigger": tr_lbl,
                        "n_loans": cnt,
                        "share_pct": round(cnt / len(policy_decs) * 100.0, 2),
                    }
                )
    trig_df = pd.DataFrame(trig_rows)
    trig_df.to_csv(reports_dir / "07_trigger_breakdown.csv", index=False)
    print(f"\nDecision & Trigger Breakdown ({rec_policy} Tier, OOT Test):")
    print(trig_df.to_string(index=False))

    # 1. Decision-Aligned Reason Codes via ONE shared TreeSHAP explainer
    # Note: SHAP operates on raw XGBoost log-odds (before Isotonic calibration).
    xgb_explainer = XGBoostReasonCodeExplainer(xgb_model, list(X_te_xgb.columns), cfg["reason_codes"])
    reasons_df, state_audit_df = xgb_explainer.explain_batch(
        X_te_xgb, policy_decs, policy_triggers, only_adverse=True
    )
    print(f"\nGenerated decision-aligned TreeSHAP + ECL reason codes for {len(reasons_df):,} DECLINE/REVIEW OOT loans.")
    state_audit_df.to_csv(reports_dir / "07_internal_fair_lending_state_audit.csv", index=False)
    print("\nInternal Fair-Lending Audit (addr_state excluded from customer-facing reasons):")
    print(state_audit_df.to_string(index=False))

    # Verify zero negative/zero SHAP values ever emitted and zero addr_state ever emitted
    for k in range(1, int(cfg["reason_codes"].get("top_n", 3)) + 1):
        col_r = f"reason_{k}"
        col_s = f"reason_{k}_shap"
        assert "addr_state" not in set(reasons_df[col_r].values), "addr_state leaked into customer reasons!"
        non_null_s = reasons_df[col_s].dropna()
        assert (non_null_s > 0).all(), f"Non-positive SHAP value found in {col_s}!"

    all_r = pd.concat([reasons_df["reason_1"], reasons_df["reason_2"], reasons_df["reason_3"]])
    all_r = all_r[all_r != ""]
    freq_df = all_r.value_counts().reset_index()
    freq_df.columns = ["feature", "count"]
    freq_df["share_pct"] = (freq_df["count"] / freq_df["count"].sum() * 100.0).round(2)
    freq_df["label"] = freq_df["feature"].map(cfg["reason_codes"]["feature_labels"]).fillna(freq_df["feature"])
    freq_df.to_csv(reports_dir / "07_reason_code_frequency.csv", index=False)
    print("\nCustomer-Facing Adverse-Action Reason Code Frequency (SHAP > 0 + Exposure Limit):")
    print(freq_df.to_string(index=False))

    # 2. Global XGBoost TreeSHAP (stratified 5,000-row sample from OOT Test)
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
    print(f"\nComputing global TreeSHAP summary on stratified sample of {len(X_shap):,} OOT loans...")
    shap_values = xgb_explainer._compute_shap_matrix(X_shap)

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

    # 4. Sample Local Explanations (PD-only Decline, ECL-only Decline, BOTH Decline, Review, Approve)
    sample_cases = []
    case_specs = [
        ("PD-Only Decline", np.where((policy_decs == "DECLINE") & (policy_triggers == "PD"))[0]),
        ("ECL-Only Decline", np.where((policy_decs == "DECLINE") & (policy_triggers == "ECL"))[0]),
        ("PD + ECL Decline", np.where((policy_decs == "DECLINE") & (policy_triggers == "BOTH"))[0]),
        ("Borderline Review", np.where(policy_decs == "REVIEW")[0]),
        ("Low-Risk Approve", np.where((policy_decs == "APPROVE") & (pd_xgb < 0.12))[0]),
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
        single_exp = xgb_explainer.explain_single(
            X_te_xgb.iloc[[pick]], str(policy_decs[pick]), str(policy_triggers[pick])
        )
        r_list = []
        for r in single_exp["reasons"]:
            if r["shap_log_odds"] is None:
                r_list.append(f"{r['feature']} ({r['label']})")
            else:
                r_list.append(f"{r['feature']} (SHAP {r['shap_log_odds']:+.3f})")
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
                "pd_xgb_cal": round(float(pd_xgb[pick]), 4),
                "ecl_usd": round(float(ecl_te[pick]), 2),
                "policy_decision": str(policy_decs[pick]),
                "decision_trigger": str(policy_triggers[pick]),
                "adverse_reason_codes": " | ".join(r_list) if r_list else "None (Approved)",
            }
        )
    sample_df = pd.DataFrame(sample_cases)
    sample_df.to_csv(reports_dir / "07_sample_explanations.csv", index=False)
    print("\nSample Applicant Decision & Reason-Code Walkthrough:")
    print(
        sample_df[
            ["case_profile", "fico_n", "dti_n", "loan_amnt", "pd_xgb_cal", "ecl_usd", "policy_decision", "decision_trigger", "adverse_reason_codes"]
        ].to_string(index=False)
    )

    # 5. SHAP Plots (raw XGBoost log-odds space before Isotonic calibration)
    display_names = [c.replace("_enc", "") for c in X_shap.columns]

    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, X_shap, feature_names=display_names, show=False, max_display=10)
    plt.title("XGBoost TreeSHAP Summary (Raw Log-Odds, OOT Sample)", fontweight="bold")
    plt.tight_layout()
    plt.savefig(reports_dir / "07_shap_summary.png", dpi=150, bbox_inches="tight")
    plt.close()

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(9, 5.5))
    sg_plot = shap_global.sort_values("mean_abs_shap", ascending=True)
    ax.barh(sg_plot["feature"], sg_plot["mean_abs_shap"], color="#E74C3C", alpha=0.88)
    ax.set_xlabel("Mean |SHAP Value| (Raw XGBoost Log-Odds Impact)")
    ax.set_title("Global Feature Importance via TreeSHAP (OOT Test)", fontweight="bold")
    for idx, val in enumerate(sg_plot["mean_abs_shap"]):
        ax.text(val + 0.004, idx, f"{val:.3f}", va="center", fontsize=8.5)
    plt.tight_layout()
    plt.savefig(reports_dir / "07_shap_bar.png", dpi=150, bbox_inches="tight")
    plt.close()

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
        hi = np.nanpercentile(x_vals, 99.5)
        lo = np.nanpercentile(x_vals, 0.5)
        mask = (x_vals >= lo) & (x_vals <= hi)
        sc_plot = ax.scatter(x_vals[mask], s_vals[mask], c=s_vals[mask], cmap="coolwarm", s=8, alpha=0.55)
        ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
        ax.set_xlabel(col)
        ax.set_ylabel("SHAP Value (Raw XGBoost Log-Odds Impact)")
        ax.set_title(title, fontweight="bold")
        plt.colorbar(sc_plot, ax=ax, label="SHAP Value")
        plt.tight_layout()
        plt.savefig(reports_dir / fname, dpi=150, bbox_inches="tight")
        plt.close()

    print("\nSaved Stage 07 outputs successfully.")


if __name__ == "__main__":
    main()
