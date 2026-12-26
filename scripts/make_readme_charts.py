"""
Generate Standalone README Charts & 2017 Mature OOT Margin Sensitivity Table.

Loads saved models and frozen Validation thresholds strictly in read-only mode
(no retraining, no changes to models/ or reports/05_policy_thresholds.json):
  1. Computes 2017 Mature OOT margin sensitivity using ExpectedLossEngine.margin_sensitivity_table
     and saves reports/05_margin_sensitivity_mature.csv (verifying 20% margin matches
     reports/05_policy_mature_vs_full.csv).
  2. Generates standalone single-panel reports/03_score_bands.png from reports/03_score_band_analysis.csv.
  3. Generates standalone single-panel reports/05_savings_by_margin.png from reports/05_margin_sensitivity_mature.csv.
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
from src.expected_loss import ExpectedLossEngine
from src.scorecard import CreditScorecard


def compute_mature_margin_sensitivity(cfg: dict) -> pd.DataFrame:
    """Score 2017 Mature OOT loans with saved models & frozen thresholds and compute margin sensitivity."""
    proc_dir = resolve_path(cfg["paths"]["processed_dir"])
    models_dir = resolve_path(cfg["paths"]["models_dir"])
    reports_dir = resolve_path(cfg["paths"]["reports_dir"])
    target = cfg["data"]["target_column"]
    date_col = cfg["data"]["date_column"]
    el_cfg = cfg["expected_loss"]
    mature_cutoff = pd.Timestamp(cfg["monitoring"]["mature_oot_cutoff"])

    with open(reports_dir / "05_policy_thresholds.json", "r", encoding="utf-8") as f:
        thresholds = json.load(f)

    df_test = pd.read_csv(proc_dir / "test.csv", low_memory=False)
    te_woe = pd.read_csv(proc_dir / "test_woe.csv")
    woe_feats = [c for c in te_woe.columns if c != target]

    prep = FeaturePreprocessor.load(models_dir / "feature_preprocessor.pkl")
    sc = CreditScorecard.load(models_dir / "logistic_scorecard.pkl")
    cal_bundle = joblib.load(models_dir / "xgboost_challenger_calibrated.pkl")

    X_te = prep.transform_for_xgb(df_test)
    pd_te = cal_bundle["calibrator"].predict(cal_bundle["xgb_model"].predict_proba(X_te)[:, 1])
    lr_te = sc.predict_proba(te_woe[woe_feats], calibrated=True)
    y_te = df_test[target].values
    ead_te = df_test["loan_amnt"].fillna(prep.train_numeric_medians_["loan_amnt"]).values

    mat_mask = (pd.to_datetime(df_test[date_col], errors="coerce") <= mature_cutoff).values
    pd_m = pd_te[mat_mask]
    lr_m = lr_te[mat_mask]
    y_m = y_te[mat_mask]
    ead_m = ead_te[mat_mask]

    engine = ExpectedLossEngine(el_cfg)
    ecl_m = engine.compute_ecl(pd_m, ead_m)
    actl_m = engine.compute_actual_loss(y_m, ead_m)

    # Use exact frozen cutoffs (Balanced.pd_review_threshold stores full-precision Val 85th percentile for XGB)
    lr_cut = float(thresholds["lr_top15_pd_cutoff"])
    xgb_cut = float(thresholds["constrained_ecl_thresholds"]["Balanced"]["pd_review_threshold"])

    mature_decisions = {
        ("Approve-All", "Approve All (Baseline)"): np.full(len(y_m), "APPROVE"),
        ("LR-Cutoff", "LR Scorecard Cutoff (Top-15% Decline)"): np.where(lr_m >= lr_cut, "DECLINE", "APPROVE"),
        ("XGB-Cutoff", "XGBoost Cutoff (Top-15% Decline)"): np.where(pd_m >= xgb_cut, "DECLINE", "APPROVE"),
        ("Unconstrained", "Unconstrained Min-Cost EL"): engine.apply_unconstrained_min_cost(pd_m, ead_m),
    }
    for pcode in el_cfg["policies"]:
        tier_th = thresholds["constrained_ecl_thresholds"][pcode]
        mature_decisions[(pcode, pcode)] = engine.apply_tier_policy(pd_m, ecl_m, tier_th)

    margin_grid = [float(m) for m in el_cfg.get("margin_sensitivity_grid", [0.10, 0.15, 0.20, 0.25, 0.30, 0.35])]
    sens_df = engine.margin_sensitivity_table(mature_decisions, y_m, pd_m, ead_m, ecl_m, actl_m, margin_grid)

    # Verify 20% margin values match reports/05_policy_mature_vs_full.csv exactly
    ref_df = pd.read_csv(reports_dir / "05_policy_mature_vs_full.csv").set_index("policy_code")
    mismatches = []
    for _, row in sens_df.iterrows():
        code = row["policy_code"]
        ref_exp = round(float(ref_df.loc[code, "expected_savings_mature"]) / 1e6, 2)
        ref_act = round(float(ref_df.loc[code, "actual_savings_mature"]) / 1e6, 2)
        if abs(float(row["exp_sav_20pct_M"]) - ref_exp) > 0.01 or abs(float(row["act_sav_20pct_M"]) - ref_act) > 0.01:
            mismatches.append((code, row["exp_sav_20pct_M"], ref_exp, row["act_sav_20pct_M"], ref_act))
    if mismatches:
        raise ValueError(f"20% margin mismatch vs 05_policy_mature_vs_full.csv: {mismatches}")

    out_csv = reports_dir / "05_margin_sensitivity_mature.csv"
    sens_df.to_csv(out_csv, index=False)
    print(f"Verified 20% margin match against 05_policy_mature_vs_full.csv and wrote {out_csv}")
    print(sens_df.to_string(index=False))
    return sens_df


def plot_score_bands(reports_dir: Path) -> None:
    """Create crisp standalone single-panel score band chart from 03_score_band_analysis.csv."""
    df = pd.read_csv(reports_dir / "03_score_band_analysis.csv")
    n_total = int(df["n_customers"].sum())
    spread = df["default_rate_pct"].iloc[0] / df["default_rate_pct"].iloc[-1]

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    x_labels = [f"{r['score_band']}\n({r['share_pct']:.1f}%)" for _, r in df.iterrows()]
    bars = ax.bar(x_labels, df["default_rate_pct"], color="#E05A47", width=0.60, edgecolor="white", linewidth=1.0)

    for bar, (_, r) in zip(bars, df.iterrows()):
        h = float(r["default_rate_pct"])
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            h + 1.0,
            f"{h:.1f}%",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
            color="#222222",
        )

    ax.set_ylim(0, df["default_rate_pct"].max() * 1.16)
    ax.set_xlabel("CIBIL-Style Credit Score Band (Portfolio Share %)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Observed Default Rate (%)", fontsize=11, fontweight="bold")
    ax.set_title(
        f"Monotonic Default Rate by Score Band (LR Scorecard)\n"
        f"Full OOT (2017-02 to 2018-12, N = {n_total:,}) | {spread:.1f}x Risk Separation",
        fontsize=12.5,
        fontweight="bold",
        pad=12,
    )
    ax.tick_params(axis="both", labelsize=10.5)
    plt.tight_layout()
    out_png = reports_dir / "03_score_bands.png"
    plt.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {out_png}")


def plot_savings_by_margin(sens_df: pd.DataFrame, reports_dir: Path) -> None:
    """Create crisp 4-line standalone savings sensitivity chart (Balanced vs XGB-Cutoff, Actual vs Expected)."""
    margins_pct = [10, 15, 20, 25, 30, 35]
    sens = sens_df.set_index("policy_code")

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(9.5, 5.0))

    specs = [
        ("Balanced", "#27AE60"),
        ("XGB-Cutoff", "#E67E22"),
    ]
    for code, col in specs:
        act_vals = [float(sens.loc[code, f"act_sav_{m}pct_M"]) for m in margins_pct]
        exp_vals = [float(sens.loc[code, f"exp_sav_{m}pct_M"]) for m in margins_pct]
        be_act = float(sens.loc[code, "act_breakeven_margin_pct"])
        be_exp = float(sens.loc[code, "exp_breakeven_margin_pct"])

        ax.plot(
            margins_pct,
            act_vals,
            color=col,
            linestyle="-",
            marker="o",
            linewidth=2.6,
            markersize=7,
            label=f"{code} — Backtested Savings (BE: {be_act:.1f}%)",
        )
        ax.plot(
            margins_pct,
            exp_vals,
            color=col,
            linestyle="--",
            marker="s",
            linewidth=2.0,
            markersize=5.5,
            alpha=0.85,
            label=f"{code} — Expected Ex-Ante (BE: {be_exp:.1f}%)",
        )

    ax.axhline(0.0, color="#222222", linestyle="--", linewidth=1.2, label="Break-Even ($0)")
    ax.axvline(20.0, color="#7F8C8D", linestyle=":", linewidth=1.4, label="Assumed Baseline Margin (20%)")

    # Annotate 20% backtested savings clearly without overlap
    bal_20_act = float(sens.loc["Balanced", "act_sav_20pct_M"])
    xgb_20_act = float(sens.loc["XGB-Cutoff", "act_sav_20pct_M"])
    ax.annotate(
        f"Balanced Backtested: ${bal_20_act:.0f}M",
        xy=(20, bal_20_act),
        xytext=(21.3, bal_20_act + 10),
        fontsize=9.5,
        fontweight="bold",
        color="#1E8449",
        arrowprops=dict(arrowstyle="->", color="#1E8449", lw=1.0),
    )
    ax.annotate(
        f"XGB-Cutoff Backtested: ${xgb_20_act:.0f}M",
        xy=(20, xgb_20_act),
        xytext=(11.6, xgb_20_act - 18),
        fontsize=9.5,
        fontweight="bold",
        color="#BA6112",
        arrowprops=dict(arrowstyle="->", color="#BA6112", lw=1.0),
    )

    ax.set_xticks(margins_pct)
    ax.set_xticklabels([f"{m}%" for m in margins_pct], fontsize=10.5)
    ax.set_xlabel("Assumed Lifetime Net Margin on Repaid Principal (%)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Portfolio Savings vs. Approve-All ($ Millions)", fontsize=11, fontweight="bold")
    ax.set_title(
        "Policy Savings Sensitivity to Assumed Lifetime Margin (Balanced vs. XGB-Cutoff)\n"
        "2017 Mature OOT | Assumes LGD = 60% (LGD and lifetime margin are assumptions)",
        fontsize=12.0,
        fontweight="bold",
        pad=12,
    )
    ax.tick_params(axis="y", labelsize=10.5)
    ax.legend(fontsize=9.2, loc="upper right", frameon=True, facecolor="white", framealpha=0.95)
    plt.tight_layout()
    out_png = reports_dir / "05_savings_by_margin.png"
    plt.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {out_png}")


def plot_shap_bar(reports_dir: Path) -> None:
    """Redraw standalone global TreeSHAP bar chart from saved 07_shap_global_importance.csv."""
    df = pd.read_csv(reports_dir / "07_shap_global_importance.csv").sort_values("mean_abs_shap", ascending=True)

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    bars = ax.barh(df["feature"], df["mean_abs_shap"], color="#E05A47", height=0.62, edgecolor="white", linewidth=0.8)
    for bar, val in zip(bars, df["mean_abs_shap"]):
        ax.text(
            float(val) + 0.005,
            bar.get_y() + bar.get_height() / 2.0,
            f"{float(val):.3f}",
            va="center",
            fontsize=10.5,
            fontweight="bold",
            color="#222222",
        )
    ax.set_xlim(0, float(df["mean_abs_shap"].max()) * 1.15)
    ax.set_xlabel("Mean |SHAP Value| (Raw XGBoost Log-Odds Impact)", fontsize=11, fontweight="bold")
    ax.set_title(
        "Global Feature Importance via TreeSHAP (Raw XGBoost Log-Odds)\n"
        "Stratified Sample of 5,000 Full OOT Loans (2,500 Defaults, 2,500 Repaid)",
        fontsize=12.0,
        fontweight="bold",
        pad=12,
    )
    ax.tick_params(axis="both", labelsize=10.5)
    plt.tight_layout()
    out_png = reports_dir / "07_shap_bar.png"
    plt.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {out_png}")


def main() -> None:
    cfg = load_config()
    reports_dir = resolve_path(cfg["paths"]["reports_dir"])
    sens_df = compute_mature_margin_sensitivity(cfg)
    plot_score_bands(reports_dir)
    plot_savings_by_margin(sens_df, reports_dir)
    plot_shap_bar(reports_dir)


if __name__ == "__main__":
    main()
