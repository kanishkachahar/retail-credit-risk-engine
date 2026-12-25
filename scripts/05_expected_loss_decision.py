"""
Stage 05: Expected Credit Loss (ECL = PD x EAD x LGD) & Constrained Policy Engine.

Evaluates 7 underwriting policies on the OOT Test split (held out from training and tuning) using
thresholds strictly frozen from the Validation split:
  Approve-All  : Approve All (baseline)
  LR-Cutoff    : LR Scorecard top-15% decline cutoff (benchmark)
  XGB-Cutoff   : XGBoost top-15% decline cutoff (benchmark)
  Unconstrained: Profit-optimal pure PD cutoff = margin / (margin + LGD) (25% at 20% margin)
  Growth       : 2D PD+ECL Tier (Val ECL P85/P90, PD P90/P95)
  Balanced     : 2D PD+ECL Tier (Val ECL P80/P85, PD P85/P90)
  Conservative : 2D PD+ECL Tier (Val ECL P75/P85, PD P78/P86)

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
    actl_va = engine.compute_actual_loss(y_va, ead_va)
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
    min_val_apr = float(el_cfg.get("min_val_approve_pct", 0.70)) * 100.0
    margin_grid = [float(m) for m in el_cfg.get("margin_sensitivity_grid", [0.10, 0.15, 0.20, 0.25, 0.30, 0.35])]

    thresholds = {
        "lgd": engine.lgd,
        "review_cost": engine.review_cost,
        "review_recovery_eff": engine.review_recovery_eff,
        "assumed_lifetime_margin": engine.assumed_lifetime_margin,
        "margin_assumption_note": "Dataset has no interest rate or term; lifetime net margin on repaid principal is an explicit assumption.",
        "min_val_approve_pct": min_val_apr,
        "lr_top15_pd_cutoff": round(lr_val_cut, 6),
        "xgb_top15_pd_cutoff": round(xgb_val_cut, 6),
        "constrained_ecl_thresholds": {},
    }

    val_policy_decisions = {
        ("Approve-All", "Approve All (Baseline)"): np.full(len(y_va), "APPROVE"),
        ("LR-Cutoff", "LR Scorecard Cutoff (Top-15% Decline)"): np.where(lr_va >= lr_val_cut, "DECLINE", "APPROVE"),
        ("XGB-Cutoff", "XGBoost Cutoff (Top-15% Decline)"): np.where(pd_va >= xgb_val_cut, "DECLINE", "APPROVE"),
        ("Unconstrained", "Unconstrained Min-Cost EL"): engine.apply_unconstrained_min_cost(pd_va, ead_va),
    }
    oot_policy_decisions = {
        ("Approve-All", "Approve All (Baseline)"): np.full(len(y_te), "APPROVE"),
        ("LR-Cutoff", "LR Scorecard Cutoff (Top-15% Decline)"): np.where(lr_te >= lr_val_cut, "DECLINE", "APPROVE"),
        ("XGB-Cutoff", "XGBoost Cutoff (Top-15% Decline)"): np.where(pd_te >= xgb_val_cut, "DECLINE", "APPROVE"),
        ("Unconstrained", "Unconstrained Min-Cost EL"): engine.apply_unconstrained_min_cost(pd_te, ead_te),
    }

    tier_labels = {}
    for pcode, pspec in el_cfg["policies"].items():
        tier_th = engine.fit_tier_thresholds(pd_va, ecl_va, pspec)
        val_decs = engine.apply_tier_policy(pd_va, ecl_va, tier_th)
        val_apr = round(float((val_decs == "APPROVE").mean() * 100.0), 1)
        val_rev = round(float((val_decs == "REVIEW").mean() * 100.0), 1)
        val_dec = round(float((val_decs == "DECLINE").mean() * 100.0), 1)
        tier_th["val_approve_pct"] = val_apr
        tier_th["val_review_pct"] = val_rev
        tier_th["val_decline_pct"] = val_dec

        thresholds["constrained_ecl_thresholds"][pcode] = tier_th
        base_lbl = (
            f"2D PD+ECL {pcode} "
            f"(Val {val_apr:.0f}/{val_rev:.0f}/{val_dec:.0f}; PD≤{tier_th['pd_decline_threshold']*100:.1f}%, ECL≤${tier_th['decline_threshold']:,.0f})"
        )
        tier_labels[pcode] = base_lbl
        val_policy_decisions[(pcode, base_lbl)] = val_decs
        oot_policy_decisions[(pcode, base_lbl)] = engine.apply_tier_policy(pd_te, ecl_te, tier_th)

    # 3. Evaluate all 7 policies on VALIDATION FIRST and pick recommended policy strictly on Validation
    val_rows = [
        engine.evaluate_policy(code, name, decs, y_va, pd_va, ead_va, ecl_va, actl_va)
        for (code, name), decs in val_policy_decisions.items()
    ]
    val_policy_df = pd.DataFrame(val_rows)
    val_policy_df.to_csv(reports_dir / "05_val_policy_comparison.csv", index=False)

    # Select recommended operational 3-tier policy maximizing Validation Expected Savings subject to approval floor
    eligible = val_policy_df[
        val_policy_df["policy_code"].isin(list(el_cfg["policies"].keys()))
        & (val_policy_df["approve_pct"] >= min_val_apr)
    ]
    if len(eligible) > 0:
        selected_rec = str(eligible.sort_values("expected_savings", ascending=False).iloc[0]["policy_code"])
    else:
        selected_rec = str(
            val_policy_df[val_policy_df["policy_code"].isin(list(el_cfg["policies"].keys()))]
            .sort_values("expected_savings", ascending=False)
            .iloc[0]["policy_code"]
        )
    thresholds["recommended_policy"] = selected_rec
    print(
        f"\nValidation Policy Selection (assumed lifetime margin={engine.assumed_lifetime_margin:.0%}, "
        f"approval floor>={min_val_apr:.0f}%): RECOMMENDED = {selected_rec}"
    )

    # Tag recommended policy label for OOT display
    tagged_oot_decisions = {}
    for (code, name), decs in oot_policy_decisions.items():
        new_name = f"{name} [RECOMMENDED]" if code == selected_rec else name
        tagged_oot_decisions[(code, new_name)] = decs

    # Save frozen thresholds JSON (consumed by Stage 06, Stage 07, API, and Streamlit App)
    with open(reports_dir / "05_policy_thresholds.json", "w", encoding="utf-8") as f:
        json.dump(thresholds, f, indent=2)

    # Save lightweight OOT sample (25k rows) for Scenario Analysis in Streamlit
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

    # 4. Evaluate all 7 policies on OOT Test held out from training and tuning (Mature <= Dec 2017 main view + Full OOT)
    rows = [
        engine.evaluate_policy(code, name, decs, y_te, pd_te, ead_te, ecl_te, actl_te)
        for (code, name), decs in tagged_oot_decisions.items()
    ]
    policy_df = pd.DataFrame(rows)
    policy_df.to_csv(reports_dir / "05_policy_comparison.csv", index=False)

    # Mature OOT (<= Dec 2017, main view) policy comparison & break-even margins (no threshold or recommendation changes!)
    date_col = cfg["data"]["date_column"]
    mature_cutoff = pd.Timestamp(cfg["monitoring"].get("mature_oot_cutoff", "2017-12-31"))
    te_dates = pd.to_datetime(df_test[date_col], errors="coerce")
    mat_mask = (te_dates <= mature_cutoff).values

    mature_rows = [
        engine.evaluate_policy(
            code,
            name,
            decs[mat_mask],
            y_te[mat_mask],
            pd_te[mat_mask],
            ead_te[mat_mask],
            ecl_te[mat_mask],
            actl_te[mat_mask],
        )
        for (code, name), decs in tagged_oot_decisions.items()
    ]
    mature_policy_df = pd.DataFrame(mature_rows)
    mature_policy_df.to_csv(reports_dir / "05_policy_comparison_mature.csv", index=False)

    # Side-by-side Mature OOT vs Full OOT policy summary
    side_by_side = pd.merge(
        mature_policy_df[
            [
                "policy_code",
                "approve_pct",
                "approved_bad_rate_pct",
                "expected_savings",
                "actual_savings",
                "expected_breakeven_margin_pct",
                "actual_breakeven_margin_pct",
            ]
        ],
        policy_df[
            [
                "policy_code",
                "approve_pct",
                "approved_bad_rate_pct",
                "expected_savings",
                "actual_savings",
                "expected_breakeven_margin_pct",
                "actual_breakeven_margin_pct",
            ]
        ],
        on="policy_code",
        suffixes=("_mature", "_full"),
    )
    side_by_side.to_csv(reports_dir / "05_policy_mature_vs_full.csv", index=False)
    print(f"\nMature OOT (<= {mature_cutoff.strftime('%Y-%m')}, N={int(mat_mask.sum()):,}) Policy Comparison (20% Margin):")
    print(
        mature_policy_df[
            [
                "policy_code",
                "approve_pct",
                "review_pct",
                "decline_pct",
                "approved_bad_rate_pct",
                "expected_savings",
                "actual_savings",
                "expected_breakeven_margin_pct",
                "actual_breakeven_margin_pct",
            ]
        ].to_string(index=False)
    )

    val_sens_df = engine.margin_sensitivity_table(
        val_policy_decisions, y_va, pd_va, ead_va, ecl_va, actl_va, margin_grid
    )
    val_sens_df.to_csv(reports_dir / "05_val_margin_sensitivity.csv", index=False)

    oot_sens_df = engine.margin_sensitivity_table(
        tagged_oot_decisions, y_te, pd_te, ead_te, ecl_te, actl_te, margin_grid
    )
    oot_sens_df.to_csv(reports_dir / "05_margin_sensitivity.csv", index=False)

    lgd_grid = [float(x) for x in el_cfg.get("lgd_sensitivity_grid", [0.45, 0.60, 0.75, 0.90])]
    lgd_sens_df = engine.lgd_sensitivity_table(
        lgd_grid, lifetime_margin=engine.assumed_lifetime_margin, baseline_lgd=engine.lgd
    )
    lgd_sens_df.to_csv(reports_dir / "05_lgd_sensitivity.csv", index=False)
    print("\nLGD Sensitivity — Profit-Optimal Pure PD Cutoff = margin / (margin + LGD):")
    print(lgd_sens_df.to_string(index=False))

    print(f"\n7-Policy Comparison on OOT Test (Assumed Lifetime Margin = {engine.assumed_lifetime_margin:.0%}):")
    cols = [
        "policy_code", "approve_pct", "review_pct", "decline_pct",
        "approved_bad_rate_pct", "expected_savings", "actual_savings",
        "expected_breakeven_margin_pct", "actual_breakeven_margin_pct",
    ]
    print(policy_df[cols].to_string(index=False))

    print("\nOOT Margin Sensitivity ($M Expected Savings) & Break-Even Margin:")
    exp_cols = ["policy_code"] + [f"exp_sav_{int(round(m*100))}pct_M" for m in margin_grid] + [
        "exp_breakeven_margin_pct", "act_breakeven_margin_pct"
    ]
    print(oot_sens_df[exp_cols].to_string(index=False))

    # 5. Visualization (Policy Savings + Approved Bad Rate + Margin Sensitivity Curves)
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))

    x = np.arange(len(policy_df))
    w = 0.36

    # (a) Expected vs Actual Savings ($M) at baseline margin
    axes[0].bar(x - w / 2, policy_df["expected_savings"] / 1e6, width=w, color="#2E86AB", label="Expected Savings ($M)")
    axes[0].bar(x + w / 2, policy_df["actual_savings"] / 1e6, width=w, color="#27AE60", label="Backtested Actual Savings ($M)")
    axes[0].axhline(0, color="black", linewidth=0.8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(policy_df["policy_code"], rotation=25, ha="right", fontweight="bold", fontsize=8.5)
    axes[0].set_ylabel("Savings vs Approve-All ($ Millions)")
    axes[0].set_title(f"OOT Policy Savings (Assumed Margin = {engine.assumed_lifetime_margin:.0%})", fontweight="bold")
    axes[0].legend(fontsize=8.5)

    # (b) Approved Bad Rate
    bar_c = [
        "#95A5A6" if c == "Approve-All" else ("#27AE60" if c == selected_rec else "#3498DB")
        for c in policy_df["policy_code"]
    ]
    axes[1].bar(policy_df["policy_code"], policy_df["approved_bad_rate_pct"], color=bar_c, alpha=0.9)
    axes[1].tick_params(axis="x", rotation=25, labelsize=8.5)
    axes[1].set_ylabel("Approved Portfolio Bad Rate (%)")
    axes[1].set_title("Approved Pool Default Rate by Policy", fontweight="bold")
    for idx, val in enumerate(policy_df["approved_bad_rate_pct"]):
        axes[1].text(idx, val + 0.3, f"{val:.1f}%", ha="center", fontsize=8.5)

    # (c) Margin Sensitivity Curves (OOT Expected Savings across 10%-35% margin)
    m_pcts = [int(round(m * 100)) for m in margin_grid]
    for code, col in [
        ("Growth", "#3498DB"),
        ("Balanced", "#27AE60"),
        ("Conservative", "#8E44AD"),
        ("XGB-Cutoff", "#E67E22"),
    ]:
        row_s = oot_sens_df[oot_sens_df["policy_code"] == code]
        if len(row_s):
            ys = [float(row_s.iloc[0][f"exp_sav_{p}pct_M"]) for p in m_pcts]
            axes[2].plot(m_pcts, ys, marker="o", linewidth=2.0, color=col, label=code)
    axes[2].axhline(0, color="black", linestyle="--", linewidth=1.0, label="Break-Even ($0)")
    axes[2].axvline(int(round(engine.assumed_lifetime_margin * 100)), color="#7F8C8D", linestyle=":", label="Baseline (20%)")
    axes[2].set_xlabel("Assumed Lifetime Net Margin on Repaid Loans (%)")
    axes[2].set_ylabel("OOT Expected Savings ($ Millions)")
    axes[2].set_title("Savings Sensitivity to Assumed Lifetime Margin", fontweight="bold")
    axes[2].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(reports_dir / "05_policy_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("\nSaved Stage 05 outputs successfully.")


if __name__ == "__main__":
    main()
