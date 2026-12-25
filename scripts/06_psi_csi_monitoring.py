"""
Stage 06: Production-Style PSI / CSI Stability & Monthly Cohort Monitoring.

Baseline: Training period (first 70% chronologically).
Monitors: Validation, OOT Test, and every monthly origination cohort using
validation-frozen Balanced-tier thresholds (never recalculated monthly so drift is visible).

Outputs:
  - reports/06_psi_summary.csv
  - reports/06_csi_summary.csv
  - reports/06_monthly_monitoring.csv
  - reports/06_alert_summary.csv
  - reports/06_monitoring_summary.json
  - reports/06_monthly_auc_ks.png
  - reports/06_policy_decision_mix.png
  - reports/06_monthly_calibration.png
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
from sklearn.metrics import brier_score_loss, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.binning import WOEBinner
from src.config import load_config, resolve_path
from src.data_pipeline import FeaturePreprocessor
from src.evaluation import evaluate_binary_model, ks_statistic
from src.expected_loss import ExpectedLossEngine
from src.monitoring import calculate_psi, compute_csi, psi_status
from src.scorecard import CreditScorecard


def main() -> None:
    cfg = load_config()
    proc_dir = resolve_path(cfg["paths"]["processed_dir"])
    models_dir = resolve_path(cfg["paths"]["models_dir"])
    reports_dir = resolve_path(cfg["paths"]["reports_dir"])
    target = cfg["data"]["target_column"]
    date_col = cfg["data"]["date_column"]
    mon_cfg = cfg["monitoring"]

    print("=" * 72)
    print("STAGE 06: PSI / CSI STABILITY & MONTHLY COHORT MONITORING")
    print("=" * 72)

    df_tr = pd.read_csv(proc_dir / "train.csv", low_memory=False)
    df_va = pd.read_csv(proc_dir / "val.csv", low_memory=False)
    df_te = pd.read_csv(proc_dir / "test.csv", low_memory=False)
    tr_woe = pd.read_csv(proc_dir / "train_woe.csv")
    va_woe = pd.read_csv(proc_dir / "val_woe.csv")
    te_woe = pd.read_csv(proc_dir / "test_woe.csv")
    woe_feats = [c for c in tr_woe.columns if c != target]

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
    rec_rev = float(rec_cfg["review_threshold"])
    rec_dec = float(rec_cfg["decline_threshold"])
    rec_pd_rev = float(rec_cfg["pd_review_threshold"])
    rec_pd_dec = float(rec_cfg["pd_decline_threshold"])

    engine = ExpectedLossEngine(cfg["expected_loss"])
    loan_med = prep.train_numeric_medians_["loan_amnt"]

    # Score all three splits
    df_tr["split"] = "Train"
    df_va["split"] = "Validation"
    df_te["split"] = "OOT Test"
    df_all = pd.concat([df_tr, df_va, df_te], ignore_index=True)
    df_all[date_col] = pd.to_datetime(df_all[date_col], errors="coerce")
    df_all["period"] = df_all[date_col].dt.to_period("M").astype(str)

    X_all = prep.transform_for_xgb(df_all)
    df_all["xgb_cal_pd"] = calibrator.predict(xgb_model.predict_proba(X_all)[:, 1])
    ead_all = df_all["loan_amnt"].fillna(loan_med).values
    df_all["ecl"] = engine.compute_ecl(df_all["xgb_cal_pd"].values, ead_all)
    df_all["policy_dec"] = engine.apply_tier_policy(
        df_all["xgb_cal_pd"].values, df_all["ecl"].values, rec_cfg
    )

    # LR Scores & calibrated PD for PSI tracking and Mature vs Full OOT comparison
    lr_score_tr = sc.predict_score(tr_woe[woe_feats])
    lr_score_va = sc.predict_score(va_woe[woe_feats])
    lr_score_te = sc.predict_score(te_woe[woe_feats])
    df_all["lr_score"] = np.concatenate([lr_score_tr, lr_score_va, lr_score_te])

    lr_pd_tr = sc.predict_proba(tr_woe[woe_feats], calibrated=True)
    lr_pd_va = sc.predict_proba(va_woe[woe_feats], calibrated=True)
    lr_pd_te = sc.predict_proba(te_woe[woe_feats], calibrated=True)
    df_all["lr_cal_pd"] = np.concatenate([lr_pd_tr, lr_pd_va, lr_pd_te])

    tr_mask = df_all["split"] == "Train"
    va_mask = df_all["split"] == "Validation"
    te_mask = df_all["split"] == "OOT Test"

    # 0. Mature OOT (<= Dec 2017, main view) vs Full OOT Period side-by-side
    # Because the dataset contains only finished loans, 2018 originations are heavily
    # right-censored toward early prepayments; 2017 and validation loans may also be partly immature.
    mature_cutoff = pd.Timestamp(mon_cfg.get("mature_oot_cutoff", "2017-12-31"))
    te_df_full = df_all.loc[te_mask].copy()
    te_df_mature = te_df_full[te_df_full[date_col] <= mature_cutoff].copy()

    maturity_rows = []
    for view_label, sub_df in [
        (f"Mature OOT (<= {mature_cutoff.strftime('%Y-%m')}) [Main View]", te_df_mature),
        ("Full OOT (2017-02 to 2018-12)", te_df_full),
    ]:
        y_sub = sub_df[target].values
        for mdl_label, pd_col in [
            ("LR Scorecard (Calibrated)", "lr_cal_pd"),
            ("XGBoost Challenger (Isotonic)", "xgb_cal_pd"),
        ]:
            ev = evaluate_binary_model(y_sub, sub_df[pd_col].values, mdl_label, view_label)
            maturity_rows.append(
                {
                    "oot_view": view_label,
                    "model": mdl_label,
                    "n_loans": ev["n"],
                    "default_rate_pct": round(ev["actual_default_rate"] * 100.0, 2),
                    "mean_pred_pd_pct": round(ev["mean_pred_pd"] * 100.0, 2),
                    "ks": ev["ks"],
                    "roc_auc": ev["roc_auc"],
                    "gini": ev["gini"],
                    "brier": ev["brier"],
                    "ece": ev["ece"],
                }
            )
    maturity_df = pd.DataFrame(maturity_rows)
    maturity_df.to_csv(reports_dir / "06_oot_maturity_comparison.csv", index=False)
    print(f"\nOOT Maturity Comparison (Mature Cutoff <= {mature_cutoff.strftime('%Y-%m-%d')} vs Full OOT):")
    print(maturity_df.to_string(index=False))

    # 1. PSI Summary (Train -> Validation, Train -> OOT Test)
    psi_rows = []
    for metric_name, col in [
        ("XGB Calibrated PD", "xgb_cal_pd"),
        ("Expected Credit Loss (ECL)", "ecl"),
        ("LR Scorecard Score (300-900)", "lr_score"),
    ]:
        psi_val = calculate_psi(df_all.loc[tr_mask, col].values, df_all.loc[va_mask, col].values)
        psi_tst = calculate_psi(df_all.loc[tr_mask, col].values, df_all.loc[te_mask, col].values)
        psi_rows.append(
            {
                "metric": metric_name,
                "psi_train_to_val": psi_val,
                "status_val": psi_status(psi_val, mon_cfg["psi_amber"], mon_cfg["psi_red"]),
                "psi_train_to_test": psi_tst,
                "status_test": psi_status(psi_tst, mon_cfg["psi_amber"], mon_cfg["psi_red"]),
            }
        )
    psi_df = pd.DataFrame(psi_rows)
    psi_df.to_csv(reports_dir / "06_psi_summary.csv", index=False)
    print("\nPSI Stability Summary:")
    print(psi_df.to_string(index=False))

    # 2. CSI Summary across all selected scorecard features + core numerics
    csi_feats = sorted(set(binner.selected_feats_ + prep.numeric_cols))
    csi_rows = []
    for feat in csi_feats:
        if feat not in df_all.columns:
            continue
        csi_val = compute_csi(binner, feat, df_all.loc[tr_mask, feat], df_all.loc[va_mask, feat])
        csi_tst = compute_csi(binner, feat, df_all.loc[tr_mask, feat], df_all.loc[te_mask, feat])
        csi_rows.append(
            {
                "feature": feat,
                "csi_train_to_val": csi_val,
                "status_val": psi_status(csi_val, mon_cfg["csi_amber"], mon_cfg["csi_red"]),
                "csi_train_to_test": csi_tst,
                "status_test": psi_status(csi_tst, mon_cfg["csi_amber"], mon_cfg["csi_red"]),
            }
        )
    csi_df = pd.DataFrame(csi_rows).sort_values("csi_train_to_test", ascending=False).reset_index(drop=True)
    csi_df.to_csv(reports_dir / "06_csi_summary.csv", index=False)
    print("\nCSI Feature Stability Summary:")
    print(csi_df.to_string(index=False))

    # 3. Validation Baselines for Alert Thresholds
    y_va = df_all.loc[va_mask, target].values
    pd_va = df_all.loc[va_mask, "xgb_cal_pd"].values
    val_auc = float(roc_auc_score(y_va, pd_va))
    val_ks = ks_statistic(y_va, pd_va)
    val_approve_rate = float((df_all.loc[va_mask, "policy_dec"] == "APPROVE").mean())

    # 4. Monthly Cohort Tracking
    base_pd = df_all.loc[tr_mask, "xgb_cal_pd"].values
    base_ecl = df_all.loc[tr_mask, "ecl"].values

    monthly_rows = []
    alerts = []
    min_defs = int(mon_cfg["min_defaults_monthly"])

    for period, grp in df_all[df_all["period"] != "NaT"].groupby("period", sort=True):
        y_m = grp[target].values
        pd_m = grp["xgb_cal_pd"].values
        ecl_m = grp["ecl"].values
        dec_m = grp["policy_dec"].values
        n_m = len(grp)
        n_def = int(y_m.sum())
        split_mode = str(grp["split"].mode().iloc[0])

        auc_m = ks_m = brier_m = np.nan
        if n_def >= min_defs and n_def < n_m:
            auc_m = round(float(roc_auc_score(y_m, pd_m)), 4)
            ks_m = round(ks_statistic(y_m, pd_m), 4)
            brier_m = round(float(brier_score_loss(y_m, pd_m)), 4)

        psi_pd_m = calculate_psi(base_pd, pd_m)
        psi_ecl_m = calculate_psi(base_ecl, ecl_m)
        mean_pd_m = float(pd_m.mean())
        actual_dr_m = float(y_m.mean())
        calib_gap_m = mean_pd_m - actual_dr_m
        apr_rate_m = float((dec_m == "APPROVE").mean())
        rev_rate_m = float((dec_m == "REVIEW").mean())
        dec_rate_m = float((dec_m == "DECLINE").mean())

        monthly_rows.append(
            {
                "period": period,
                "split": split_mode,
                "n_loans": n_m,
                "n_defaults": n_def,
                "actual_dr_pct": round(actual_dr_m * 100, 2),
                "mean_pred_pd_pct": round(mean_pd_m * 100, 2),
                "calib_gap_pp": round(calib_gap_m * 100, 2),
                "auc": auc_m,
                "ks": ks_m,
                "brier": brier_m,
                "psi_pd": psi_pd_m,
                "psi_ecl": psi_ecl_m,
                "approve_pct": round(apr_rate_m * 100, 2),
                "review_pct": round(rev_rate_m * 100, 2),
                "decline_pct": round(dec_rate_m * 100, 2),
            }
        )

        # Generate structured monitoring alerts
        if psi_pd_m >= mon_cfg["psi_red"]:
            alerts.append({"period": period, "split": split_mode, "severity": "RED", "rule": "PD PSI >= 0.25", "value": psi_pd_m})
        elif psi_pd_m >= mon_cfg["psi_amber"]:
            alerts.append({"period": period, "split": split_mode, "severity": "AMBER", "rule": "PD PSI >= 0.10", "value": psi_pd_m})

        if not np.isnan(auc_m) and (val_auc - auc_m) >= mon_cfg["auc_drop_abs"]:
            alerts.append({"period": period, "split": split_mode, "severity": "AMBER", "rule": "AUC drop >= 0.03 vs Val", "value": round(val_auc - auc_m, 4)})

        if not np.isnan(ks_m) and (val_ks - ks_m) / max(val_ks, 1e-6) >= mon_cfg["ks_drop_rel"]:
            alerts.append({"period": period, "split": split_mode, "severity": "RED", "rule": "KS relative drop >= 20%", "value": ks_m})

        if abs(calib_gap_m) >= mon_cfg["calib_gap_abs"] and n_m >= 200:
            alerts.append({"period": period, "split": split_mode, "severity": "AMBER", "rule": "|Calib Gap| >= 3 pp", "value": round(calib_gap_m * 100, 2)})

        if abs(apr_rate_m - val_approve_rate) >= mon_cfg["policy_shift_abs"] and n_m >= 200:
            alerts.append({"period": period, "split": split_mode, "severity": "AMBER", "rule": "Approve rate shift >= 5 pp", "value": round((apr_rate_m - val_approve_rate) * 100, 2)})

    monthly_df = pd.DataFrame(monthly_rows)
    monthly_df.to_csv(reports_dir / "06_monthly_monitoring.csv", index=False)

    alerts_df = pd.DataFrame(alerts) if alerts else pd.DataFrame(columns=["period", "split", "severity", "rule", "value"])
    alerts_df.to_csv(reports_dir / "06_alert_summary.csv", index=False)

    # Alert breakdown by split (including Train 2007-2011 vs 2012+ and OOT 2017 vs 2018)
    alert_split_rows = []
    for sp_label, mask_expr in [
        ("Train (2007-2011)", (alerts_df["split"] == "Train") & (alerts_df["period"] <= "2011-12")),
        ("Train (2012-2016)", (alerts_df["split"] == "Train") & (alerts_df["period"] >= "2012-01")),
        ("Train (Total)", alerts_df["split"] == "Train"),
        ("Validation (2016-2017)", alerts_df["split"] == "Validation"),
        ("OOT Test (2017 Mature)", (alerts_df["split"] == "OOT Test") & (alerts_df["period"] <= "2017-12")),
        ("OOT Test (2018 Immature)", (alerts_df["split"] == "OOT Test") & (alerts_df["period"] >= "2018-01")),
        ("OOT Test (Total)", alerts_df["split"] == "OOT Test"),
    ]:
        sub_a = alerts_df[mask_expr]
        n_red = int((sub_a["severity"] == "RED").sum())
        n_amb = int((sub_a["severity"] == "AMBER").sum())
        alert_split_rows.append(
            {
                "period_group": sp_label,
                "red_alerts": n_red,
                "amber_alerts": n_amb,
                "total_alerts": n_red + n_amb,
            }
        )
    alert_by_split_df = pd.DataFrame(alert_split_rows)
    alert_by_split_df.to_csv(reports_dir / "06_alert_by_split.csv", index=False)
    print("\nMonitoring Alerts Split by Period & Severity:")
    print(alert_by_split_df.to_string(index=False))

    alerts_by_split_dict = {
        r["period_group"]: {"red": int(r["red_alerts"]), "amber": int(r["amber_alerts"]), "total": int(r["total_alerts"])}
        for _, r in alert_by_split_df.iterrows()
    }

    summary = {
        "n_monthly_windows": int(len(monthly_df)),
        "mature_oot_cutoff": mature_cutoff.strftime("%Y-%m-%d"),
        "mature_oot_rows": int(len(te_df_mature)),
        "full_oot_rows": int(len(te_df_full)),
        "recommended_policy": rec_policy,
        "policy_thresholds": {
            "review": rec_rev,
            "decline": rec_dec,
            "pd_review": rec_pd_rev,
            "pd_decline": rec_pd_dec,
        },
        "validation_baseline": {
            "auc": round(val_auc, 4),
            "ks": round(val_ks, 4),
            "approve_pct": round(val_approve_rate * 100, 2),
        },
        "psi_train_to_test": {
            r["metric"]: r["psi_train_to_test"] for _, r in psi_df.iterrows()
        },
        "total_alerts": int(len(alerts_df)),
        "red_alerts": int((alerts_df["severity"] == "RED").sum()) if len(alerts_df) else 0,
        "amber_alerts": int((alerts_df["severity"] == "AMBER").sum()) if len(alerts_df) else 0,
        "alerts_by_split": alerts_by_split_dict,
    }
    with open(reports_dir / "06_monitoring_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\nTracked {len(monthly_df)} monthly cohorts | Alerts: {summary['red_alerts']} RED, {summary['amber_alerts']} AMBER")

    # 5. Monitoring Plots (3 clean figures matching dashboard tabs)
    plt.style.use("seaborn-v0_8-whitegrid")
    plot_m = monthly_df[monthly_df["n_loans"] >= 100].reset_index(drop=True)
    x_idx = np.arange(len(plot_m))
    tick_step = max(1, len(plot_m) // 12)
    tick_pos = x_idx[::tick_step]
    tick_lbl = plot_m["period"].iloc[::tick_step].tolist()

    # Plot 1: Monthly AUC & KS
    fig, axes = plt.subplots(2, 1, figsize=(14, 7), sharex=True)
    axes[0].plot(x_idx, plot_m["auc"], color="#2E86AB", linewidth=1.8, label="Monthly ROC-AUC")
    axes[0].axhline(val_auc, color="#27AE60", linestyle="--", label=f"Validation Baseline ({val_auc:.4f})")
    axes[0].axhline(val_auc - mon_cfg["auc_drop_abs"], color="#E74C3C", linestyle=":", label="Alert Threshold (-0.03)")
    axes[0].set_ylabel("ROC-AUC")
    axes[0].set_title("Monthly Discrimination Monitoring (AUC & KS)", fontweight="bold")
    axes[0].legend(fontsize=8.5)

    axes[1].plot(x_idx, plot_m["ks"], color="#8E44AD", linewidth=1.8, label="Monthly KS")
    axes[1].axhline(val_ks, color="#27AE60", linestyle="--", label=f"Validation Baseline ({val_ks:.4f})")
    axes[1].axhline(val_ks * (1 - mon_cfg["ks_drop_rel"]), color="#E74C3C", linestyle=":", label="Alert Threshold (-20%)")
    axes[1].set_ylabel("KS Statistic")
    axes[1].set_xticks(tick_pos)
    axes[1].set_xticklabels(tick_lbl, rotation=35, ha="right", fontsize=8.5)
    axes[1].legend(fontsize=8.5)
    plt.tight_layout()
    plt.savefig(reports_dir / "06_monthly_auc_ks.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Plot 2: Monthly Frozen-Threshold Policy Decision Mix
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.stackplot(
        x_idx,
        plot_m["approve_pct"],
        plot_m["review_pct"],
        plot_m["decline_pct"],
        labels=["APPROVE %", "REVIEW %", "DECLINE %"],
        colors=["#27AE60", "#F39C12", "#E74C3C"],
        alpha=0.85,
    )
    ax.set_xticks(tick_pos)
    ax.set_xticklabels(tick_lbl, rotation=35, ha="right", fontsize=8.5)
    ax.set_ylabel("Portfolio Share (%)")
    ax.set_title(f"Monthly {rec_policy} Policy Decision Mix (Validation-Frozen Thresholds)", fontweight="bold")
    ax.legend(loc="lower left")
    plt.tight_layout()
    plt.savefig(reports_dir / "06_policy_decision_mix.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Plot 3: Monthly Calibration Tracking (Mean Predicted PD vs Actual DR)
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(x_idx, plot_m["actual_dr_pct"], color="#E74C3C", linewidth=1.8, label="Observed Default Rate (%)")
    ax.plot(x_idx, plot_m["mean_pred_pd_pct"], color="#2E86AB", linewidth=1.8, linestyle="--", label="Mean Calibrated PD (%)")
    ax.fill_between(x_idx, plot_m["actual_dr_pct"], plot_m["mean_pred_pd_pct"], alpha=0.15, color="#F39C12")
    ax.set_xticks(tick_pos)
    ax.set_xticklabels(tick_lbl, rotation=35, ha="right", fontsize=8.5)
    ax.set_ylabel("Rate (%)")
    ax.set_title("Monthly Calibration Tracking: Predicted PD vs Observed Default Rate", fontweight="bold")
    ax.legend()
    plt.tight_layout()
    plt.savefig(reports_dir / "06_monthly_calibration.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved Stage 06 outputs successfully.")


if __name__ == "__main__":
    main()
