"""
Stage 04: XGBoost Challenger, Probability Calibration (Isotonic vs Sigmoid)
& Corrected Swap-Set Analysis against LR Scorecard.

Outputs:
  - models/xgboost_challenger.pkl
  - models/xgboost_challenger_calibrated.pkl
  - reports/04_lr_vs_xgb_comparison.csv
  - reports/04_calibration_comparison.csv
  - reports/04_swap_set_analysis.csv
  - reports/04_calibration_curve.png
  - reports/04_roc_and_swap_comparison.png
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
import xgboost as xgb
from sklearn.calibration import calibration_curve
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import load_config, resolve_path
from src.data_pipeline import FeaturePreprocessor
from src.evaluation import bootstrap_metric_ci, ece_score, evaluate_binary_model, ks_statistic
from src.scorecard import CreditScorecard


class PlattCalibrator:
    """Sigmoid (Platt) calibrator with .predict(raw_probs) interface."""

    def __init__(self):
        self.lr = LogisticRegression(C=1e5, solver="lbfgs")

    def fit(self, probs: np.ndarray, y: np.ndarray) -> "PlattCalibrator":
        clipped = np.clip(probs, 1e-6, 1 - 1e-6)
        logits = np.log(clipped / (1 - clipped)).reshape(-1, 1)
        self.lr.fit(logits, np.asarray(y, dtype=int))
        return self

    def predict(self, probs: np.ndarray) -> np.ndarray:
        clipped = np.clip(probs, 1e-6, 1 - 1e-6)
        logits = np.log(clipped / (1 - clipped)).reshape(-1, 1)
        return self.lr.predict_proba(logits)[:, 1]


def main() -> None:
    cfg = load_config()
    proc_dir = resolve_path(cfg["paths"]["processed_dir"])
    models_dir = resolve_path(cfg["paths"]["models_dir"])
    reports_dir = resolve_path(cfg["paths"]["reports_dir"])
    target = cfg["data"]["target_column"]
    xgb_cfg = cfg["xgboost"]

    print("=" * 72)
    print("STAGE 04: XGBOOST CHALLENGER, CALIBRATION & SWAP-SET ANALYSIS")
    print("=" * 72)

    df_train = pd.read_csv(proc_dir / "train.csv", low_memory=False)
    df_val = pd.read_csv(proc_dir / "val.csv", low_memory=False)
    df_test = pd.read_csv(proc_dir / "test.csv", low_memory=False)

    prep = FeaturePreprocessor.load(models_dir / "feature_preprocessor.pkl")
    X_tr = prep.transform_for_xgb(df_train)
    X_va = prep.transform_for_xgb(df_val)
    X_te = prep.transform_for_xgb(df_test)

    y_tr = df_train[target].values
    y_va = df_val[target].values
    y_te = df_test[target].values

    scale_pos_weight = float(xgb_cfg.get("scale_pos_weight", 1.0))
    mc_map = xgb_cfg.get("monotone_constraints", {})
    mc_tuple = tuple(int(mc_map.get(c, 0)) for c in X_tr.columns)
    print(f"Training features ({X_tr.shape[1]}): {list(X_tr.columns)}")
    print(f"scale_pos_weight = {scale_pos_weight} | monotone_constraints = {mc_tuple}")

    # 1. Train XGBoost Challenger with monotonic constraints & early stopping on Validation AUC
    xgb_model = xgb.XGBClassifier(
        n_estimators=int(xgb_cfg["n_estimators"]),
        max_depth=int(xgb_cfg["max_depth"]),
        learning_rate=float(xgb_cfg["learning_rate"]),
        subsample=float(xgb_cfg["subsample"]),
        colsample_bytree=float(xgb_cfg["colsample_bytree"]),
        min_child_weight=float(xgb_cfg.get("min_child_weight", 20)),
        reg_lambda=float(xgb_cfg.get("reg_lambda", 2.0)),
        scale_pos_weight=scale_pos_weight,
        monotone_constraints=mc_tuple,
        eval_metric="auc",
        early_stopping_rounds=int(xgb_cfg["early_stopping_rounds"]),
        tree_method="hist",
        n_jobs=-1,
        random_state=int(xgb_cfg["random_state"]),
        verbosity=0,
    )
    xgb_model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=50)
    print(f"Best iteration: {xgb_model.best_iteration}")
    joblib.dump(xgb_model, models_dir / "xgboost_challenger.pkl")

    raw_tr = xgb_model.predict_proba(X_tr)[:, 1]
    raw_va = xgb_model.predict_proba(X_va)[:, 1]
    raw_te = xgb_model.predict_proba(X_te)[:, 1]

    # 2. Calibration Comparison (Raw vs Isotonic vs Platt Sigmoid — fit strictly on Val)
    iso = IsotonicRegression(y_min=1e-4, y_max=1.0 - 1e-4, out_of_bounds="clip").fit(raw_va, y_va)
    platt = PlattCalibrator().fit(raw_va, y_va)

    iso_tr, iso_va, iso_te = iso.predict(raw_tr), iso.predict(raw_va), iso.predict(raw_te)
    plt_va, plt_te = platt.predict(raw_va), platt.predict(raw_te)

    # Select best calibrator on Validation Brier score
    val_brier_iso = brier_score_loss(y_va, iso_va)
    val_brier_plt = brier_score_loss(y_va, plt_va)
    if val_brier_iso <= val_brier_plt:
        best_method, best_cal = "isotonic", iso
        cal_tr, cal_va, cal_te = iso_tr, iso_va, iso_te
    else:
        best_method, best_cal = "sigmoid", platt
        cal_tr, cal_va, cal_te = platt.predict(raw_tr), plt_va, plt_te

    cal_bundle = {
        "xgb_model": xgb_model,
        "calibrator": best_cal,
        "method": best_method,
        "feature_names": list(X_tr.columns),
        "scale_pos_weight": scale_pos_weight,
        "monotone_constraints": dict(mc_map),
    }
    joblib.dump(cal_bundle, models_dir / "xgboost_challenger_calibrated.pkl")
    print(f"\nSelected calibrator (lowest Validation Brier): {best_method}")

    # Calibration comparison table on OOT Test
    cal_rows = [
        evaluate_binary_model(y_te, raw_te, "Raw XGBoost (uncalibrated)", "OOT Test"),
        evaluate_binary_model(y_te, iso_te, "XGBoost + Isotonic", "OOT Test"),
        evaluate_binary_model(y_te, plt_te, "XGBoost + Platt Sigmoid", "OOT Test"),
    ]
    cal_df = pd.DataFrame(cal_rows)
    cal_df.to_csv(reports_dir / "04_calibration_comparison.csv", index=False)
    print("\nCalibration Comparison (OOT Test):")
    print(cal_df[["model", "brier", "naive_brier", "ece", "mean_pred_pd", "actual_default_rate", "roc_auc", "ks"]].to_string(index=False))

    # 3. Full LR Scorecard vs XGBoost Challenger comparison across splits
    sc = CreditScorecard.load(models_dir / "logistic_scorecard.pkl")
    tr_woe = pd.read_csv(proc_dir / "train_woe.csv")
    va_woe = pd.read_csv(proc_dir / "val_woe.csv")
    te_woe = pd.read_csv(proc_dir / "test_woe.csv")
    woe_feats = [c for c in tr_woe.columns if c != target]

    lr_tr = sc.predict_proba(tr_woe[woe_feats], calibrated=True)
    lr_va = sc.predict_proba(va_woe[woe_feats], calibrated=True)
    lr_te = sc.predict_proba(te_woe[woe_feats], calibrated=True)

    comp_rows = [
        evaluate_binary_model(y_tr, lr_tr, "LR Scorecard (Calibrated)", "Train"),
        evaluate_binary_model(y_va, lr_va, "LR Scorecard (Calibrated)", "Validation"),
        evaluate_binary_model(y_te, lr_te, "LR Scorecard (Calibrated)", "OOT Test"),
        evaluate_binary_model(y_tr, cal_tr, f"XGBoost Challenger ({best_method})", "Train"),
        evaluate_binary_model(y_va, cal_va, f"XGBoost Challenger ({best_method})", "Validation"),
        evaluate_binary_model(y_te, cal_te, f"XGBoost Challenger ({best_method})", "OOT Test"),
    ]
    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(reports_dir / "04_lr_vs_xgb_comparison.csv", index=False)
    print("\nChampion (LR) vs Challenger (XGBoost) Comparison:")
    print(comp_df[["model", "split", "ks", "gini", "roc_auc", "pr_auc", "brier", "ece"]].to_string(index=False))

    # Bootstrap 95% CI on XGBoost OOT KS & AUC
    ks_pt, ks_lo, ks_hi = bootstrap_metric_ci(y_te, cal_te, ks_statistic)
    auc_pt, auc_lo, auc_hi = bootstrap_metric_ci(y_te, cal_te, roc_auc_score)
    print(f"\nXGBoost OOT 95% CI — KS: {ks_pt:.4f} [{ks_lo:.4f}, {ks_hi:.4f}] | AUC: {auc_pt:.4f} [{auc_lo:.4f}, {auc_hi:.4f}]")

    # 4. Swap-Set Analysis at 85% Approval Rate (top 15% highest risk rejected)
    lr_cut = np.percentile(lr_te, 85)
    xgb_cut = np.percentile(cal_te, 85)

    lr_rej = lr_te >= lr_cut
    xgb_rej = cal_te >= xgb_cut

    segments = [
        ("Both Reject (High Risk Consensus)", lr_rej & xgb_rej),
        ("XGB Rejects / LR Approves (Swap-Out)", (~lr_rej) & xgb_rej),
        ("LR Rejects / XGB Approves (Swap-In)", lr_rej & (~xgb_rej)),
        ("Both Approve (Low Risk Consensus)", (~lr_rej) & (~xgb_rej)),
    ]
    swap_rows = []
    for label, mask in segments:
        n_seg = int(mask.sum())
        seg = df_test.loc[mask]
        swap_rows.append(
            {
                "segment": label,
                "n": n_seg,
                "share_pct": round(n_seg / len(y_te) * 100, 2),
                "default_rate_pct": round(float(y_te[mask].mean() * 100), 2) if n_seg else 0.0,
                "avg_loan_amnt": round(float(seg["loan_amnt"].mean()), 0) if n_seg else 0.0,
                "avg_fico": round(float(seg["fico_n"].mean()), 1) if n_seg else 0.0,
                "avg_dti": round(float(seg["dti_n"].mean()), 2) if n_seg else 0.0,
                "avg_revenue": round(float(seg["revenue"].mean()), 0) if n_seg else 0.0,
            }
        )
    swap_df = pd.DataFrame(swap_rows)
    swap_df.to_csv(reports_dir / "04_swap_set_analysis.csv", index=False)
    print("\nSwap-Set Analysis (85% Approval Cutoff on OOT Test):")
    print(swap_df.to_string(index=False))

    # 5. Calibration Curve Plot
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    axes[0].plot([0, 1], [0, 1], "k--", linewidth=1.2, label="Perfect Calibration")
    for lbl, probs, col in [
        (f"Raw XGBoost (Brier={brier_score_loss(y_te, raw_te):.4f})", raw_te, "#E74C3C"),
        (f"Isotonic XGB (Brier={brier_score_loss(y_te, iso_te):.4f})", iso_te, "#27AE60"),
        (f"Platt XGB (Brier={brier_score_loss(y_te, plt_te):.4f})", plt_te, "#2E86AB"),
        (f"Calibrated LR (Brier={brier_score_loss(y_te, lr_te):.4f})", lr_te, "#8E44AD"),
    ]:
        frac_pos, mean_pred = calibration_curve(y_te, probs, n_bins=10, strategy="quantile")
        axes[0].plot(mean_pred, frac_pos, marker="o", linewidth=2, color=col, label=lbl)
    axes[0].set_xlabel("Mean Predicted PD")
    axes[0].set_ylabel("Observed Default Rate")
    axes[0].set_title("Reliability Diagram (OOT Test Set)", fontweight="bold")
    axes[0].legend(fontsize=8.5)

    axes[1].hist(raw_te, bins=40, density=True, alpha=0.45, color="#E74C3C", label=f"Raw XGB (mean={raw_te.mean():.3f})")
    axes[1].hist(cal_te, bins=40, density=True, alpha=0.65, color="#27AE60", label=f"Calibrated XGB (mean={cal_te.mean():.3f})")
    axes[1].axvline(y_te.mean(), color="black", linestyle="--", linewidth=1.5, label=f"Actual DR ({y_te.mean():.3f})")
    axes[1].set_xlabel("Predicted Probability of Default")
    axes[1].set_ylabel("Density")
    axes[1].set_title("Effect of Calibration on Predicted PD Distribution", fontweight="bold")
    axes[1].legend(fontsize=8.5)

    plt.tight_layout()
    plt.savefig(reports_dir / "04_calibration_curve.png", dpi=150, bbox_inches="tight")
    plt.close()

    # 6. ROC & Swap-Set Chart
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    fpr_lr, tpr_lr, _ = roc_curve(y_te, lr_te)
    fpr_xg, tpr_xg, _ = roc_curve(y_te, cal_te)
    axes[0].plot(fpr_lr, tpr_lr, color="#2E86AB", linewidth=2, label=f"LR Scorecard (AUC={roc_auc_score(y_te, lr_te):.4f})")
    axes[0].plot(fpr_xg, tpr_xg, color="#E74C3C", linewidth=2, label=f"XGBoost Challenger (AUC={roc_auc_score(y_te, cal_te):.4f})")
    axes[0].plot([0, 1], [0, 1], "k--", linewidth=1)
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].set_title("OOT ROC Curve: Champion vs Challenger", fontweight="bold")
    axes[0].legend()

    bar_colors = ["#C0392B", "#E67E22", "#3498DB", "#27AE60"]
    axes[1].barh(swap_df["segment"][::-1], swap_df["default_rate_pct"][::-1], color=bar_colors[::-1], alpha=0.9)
    axes[1].axvline(y_te.mean() * 100, color="black", linestyle="--", label=f"Portfolio DR ({y_te.mean()*100:.1f}%)")
    axes[1].set_xlabel("Observed Default Rate (%)")
    axes[1].set_title("Swap-Set Default Rates at 85% Approval Cutoff", fontweight="bold")
    axes[1].legend(fontsize=8.5)
    for i, val in enumerate(swap_df["default_rate_pct"][::-1]):
        axes[1].text(val + 0.5, i, f"{val:.1f}%", va="center", fontsize=9)

    plt.tight_layout()
    plt.savefig(reports_dir / "04_roc_and_swap_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("\nSaved Stage 04 outputs successfully.")


if __name__ == "__main__":
    main()
