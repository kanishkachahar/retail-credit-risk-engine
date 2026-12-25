"""
Stage 03: Logistic Regression Scorecard + CIBIL 300-900 PDO Scaling + LR Calibration.

Key upgrades over basic scorecards:
  1. Fits unweighted Logistic Regression on WOE features (clean natural log-odds)
     and calibrates probabilities via Isotonic Regression on Validation.
  2. Uses portfolio-anchored PDO scaling (base_score=650 at base_odds=4.0, pdo=75)
     so CIBIL-style 300-900 scores populate across all risk bands monotonically.
  3. Exports a bank-auditable additive Scorecard Points Table (points per bin).
  4. Computes bootstrap 95% confidence intervals for OOT KS and ROC-AUC.

Outputs:
  - models/logistic_scorecard.pkl
  - reports/03_lr_metrics.csv
  - reports/03_lr_coefficients.csv
  - reports/03_scorecard_points_table.csv
  - reports/03_score_band_analysis.csv
  - reports/03_lr_decile_table.csv
  - reports/03_scorecard_diagnostics.png
"""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.binning import WOEBinner
from src.config import load_config, resolve_path
from src.evaluation import (
    bootstrap_metric_ci,
    decile_table,
    evaluate_binary_model,
    ks_statistic,
)
from src.scorecard import CreditScorecard


def main() -> None:
    cfg = load_config()
    proc_dir = resolve_path(cfg["paths"]["processed_dir"])
    models_dir = resolve_path(cfg["paths"]["models_dir"])
    reports_dir = resolve_path(cfg["paths"]["reports_dir"])
    target = cfg["data"]["target_column"]

    print("=" * 72)
    print("STAGE 03: LOGISTIC REGRESSION SCORECARD & CIBIL 300-900 SCALING")
    print("=" * 72)

    tr_woe = pd.read_csv(proc_dir / "train_woe.csv")
    va_woe = pd.read_csv(proc_dir / "val_woe.csv")
    te_woe = pd.read_csv(proc_dir / "test_woe.csv")
    woe_feats = [c for c in tr_woe.columns if c != target]

    binner = WOEBinner.load(models_dir / "woe_binner.pkl")

    # Fit unweighted LR Scorecard + Isotonic calibration on Validation
    sc = CreditScorecard(cfg["scorecard"])
    sc.fit(tr_woe[woe_feats], tr_woe[target], class_weight=None)
    sc.calibrate(va_woe[woe_feats], va_woe[target])
    sc.save(models_dir / "logistic_scorecard.pkl")

    # Predictions across splits
    metric_rows = []
    for split_name, df_s in [("Train", tr_woe), ("Validation", va_woe), ("OOT Test", te_woe)]:
        raw_p = sc.predict_raw_proba(df_s[woe_feats])
        cal_p = sc.predict_proba(df_s[woe_feats], calibrated=True)
        metric_rows.append(evaluate_binary_model(df_s[target].values, raw_p, "LR Scorecard (Raw)", split_name))
        metric_rows.append(evaluate_binary_model(df_s[target].values, cal_p, "LR Scorecard (Calibrated)", split_name))

    metrics_df = pd.DataFrame(metric_rows)
    metrics_df.to_csv(reports_dir / "03_lr_metrics.csv", index=False)
    print("\nLR Scorecard Performance (Raw vs Calibrated):")
    print(metrics_df[["model", "split", "ks", "gini", "roc_auc", "brier", "ece", "mean_pred_pd", "actual_default_rate"]].to_string(index=False))

    # Bootstrap 95% CI on OOT Test
    te_pd_cal = sc.predict_proba(te_woe[woe_feats], calibrated=True)
    y_te = te_woe[target].values
    ks_pt, ks_lo, ks_hi = bootstrap_metric_ci(y_te, te_pd_cal, ks_statistic)
    auc_pt, auc_lo, auc_hi = bootstrap_metric_ci(y_te, te_pd_cal, roc_auc_score)
    print(f"\nOOT Test 95% Bootstrap CI — KS: {ks_pt:.4f} [{ks_lo:.4f}, {ks_hi:.4f}] | AUC: {auc_pt:.4f} [{auc_lo:.4f}, {auc_hi:.4f}]")

    # Coefficients & Auditable Scorecard Points Table
    coef_df = sc.get_coefficients()
    coef_df.to_csv(reports_dir / "03_lr_coefficients.csv", index=False)
    points_df = sc.get_scorecard_points_table(binner)
    points_df.to_csv(reports_dir / "03_scorecard_points_table.csv", index=False)

    # CIBIL-style 300-900 scores & score-band analysis on OOT Test
    scores_tr = sc.predict_score(tr_woe[woe_feats])
    scores_te = sc.predict_score(te_woe[woe_feats])
    band_df = sc.score_band_analysis(scores_te, te_woe[target])
    band_df.to_csv(reports_dir / "03_score_band_analysis.csv", index=False)
    print("\nOOT Test CIBIL-Style Score Band Analysis (300-900):")
    print(band_df.to_string(index=False))

    # Decile table
    dec_df = decile_table(y_te, te_pd_cal)
    dec_df.to_csv(reports_dir / "03_lr_decile_table.csv", index=False)

    # Save summary JSON
    summary = {
        "oot_ks": ks_pt,
        "oot_ks_ci": [ks_lo, ks_hi],
        "oot_auc": auc_pt,
        "oot_auc_ci": [auc_lo, auc_hi],
        "oot_gini": round(2 * auc_pt - 1, 4),
        "score_min_oot": int(scores_te.min()),
        "score_max_oot": int(scores_te.max()),
        "score_mean_oot": round(float(scores_te.mean()), 1),
        "populated_bands": int((band_df["n_customers"] > 0).sum()),
    }
    with open(reports_dir / "03_lr_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Diagnostic 2x2 plot
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    # (a) Score distribution by outcome
    axes[0, 0].hist(scores_te[y_te == 0], bins=35, density=True, alpha=0.6, color="#27AE60", label="Fully Paid (0)")
    axes[0, 0].hist(scores_te[y_te == 1], bins=35, density=True, alpha=0.6, color="#E74C3C", label="Default (1)")
    axes[0, 0].axvline(sc.approve_threshold, color="#2E86AB", linestyle="--", label=f"Approve Cutoff ({sc.approve_threshold})")
    axes[0, 0].axvline(sc.review_threshold, color="#F39C12", linestyle="--", label=f"Review Cutoff ({sc.review_threshold})")
    axes[0, 0].set_xlabel("Credit Score (300-900)")
    axes[0, 0].set_ylabel("Density")
    axes[0, 0].set_title("OOT Credit Score Distribution by Outcome", fontweight="bold")
    axes[0, 0].legend(fontsize=8)

    # (b) Default rate by score band
    axes[0, 1].bar(band_df["score_band"].astype(str), band_df["default_rate_pct"], color="#E74C3C", alpha=0.85)
    axes[0, 1].set_xlabel("CIBIL-Style Score Band")
    axes[0, 1].set_ylabel("Observed Default Rate (%)")
    axes[0, 1].set_title("Monotonic Risk Separation Across Score Bands (OOT)", fontweight="bold")
    axes[0, 1].tick_params(axis="x", rotation=25)
    for idx, r in band_df.iterrows():
        axes[0, 1].text(idx, r["default_rate_pct"] + 0.6, f"{r['default_rate_pct']:.1f}%", ha="center", fontsize=8)

    # (c) KS Curve plotted against TRUE cumulative population share (sorted descending by PD)
    fpr, tpr, _ = roc_curve(y_te, te_pd_cal)
    p_bad = float(y_te.mean())
    pop_share = (tpr * p_bad + fpr * (1.0 - p_bad)) * 100.0
    ks_idx = int(np.argmax(tpr - fpr))
    axes[1, 0].plot(pop_share, tpr * 100, color="#E74C3C", linewidth=2, label="Cumulative Defaults (TPR)")
    axes[1, 0].plot(pop_share, fpr * 100, color="#27AE60", linewidth=2, label="Cumulative Non-Defaults (FPR)")
    axes[1, 0].vlines(
        pop_share[ks_idx],
        fpr[ks_idx] * 100,
        tpr[ks_idx] * 100,
        colors="#2C3E50",
        linestyles="--",
        linewidth=1.5,
        label=f"Max KS = {ks_pt:.4f} at {pop_share[ks_idx]:.1f}% pop",
    )
    axes[1, 0].set_xlabel("Cumulative Population Share (%) — Highest to Lowest Risk")
    axes[1, 0].set_ylabel("Cumulative Share (%)")
    axes[1, 0].set_title(f"LR Scorecard KS Curve (OOT KS = {ks_pt:.4f})", fontweight="bold")
    axes[1, 0].legend(fontsize=8)

    # (d) Feature Coefficients
    c_plot = coef_df.sort_values("coefficient", ascending=True)
    axes[1, 1].barh(c_plot["feature"], c_plot["coefficient"], color="#2E86AB", alpha=0.9)
    axes[1, 1].axvline(0, color="black", linewidth=0.8)
    axes[1, 1].set_xlabel("Logistic Regression Coefficient (on WOE)")
    axes[1, 1].set_title("Scorecard Coefficients (All Positive = Risk-Aligned)", fontweight="bold")

    plt.tight_layout()
    plt.savefig(reports_dir / "03_scorecard_diagnostics.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("\nSaved Stage 03 outputs successfully.")


if __name__ == "__main__":
    main()
