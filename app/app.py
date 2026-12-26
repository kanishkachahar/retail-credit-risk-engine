"""
Retail Credit Risk & Underwriting Decision Engine — Interactive Dashboard
6-Tab Streamlit Application

Tabs:
  1. Executive Overview         — OOT timeline, headline KPIs, Balanced policy snapshot
  2. Scorecard & Challenger     — LR vs XGBoost table, WOE/IV, CIBIL score bands, calibration, swap-set
  3. Live Applicant Scorer      — Interactive What-If Scorer (CIBIL Score + Calibrated PD + ECL + Reason Codes + Sensitivity)
  4. Underwriting Policies      — 7-policy comparison (Growth / Balanced / Conservative), savings charts, risk bands
  5. Monitoring & Explainability— PSI/CSI traffic lights, monthly AUC/KS/calibration, alert log, SHAP & sample cases
  6. Scenario Analysis          — Deterministic PD multiplier & LGD shock scenario simulator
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
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.binning import WOEBinner
from src.config import load_config, resolve_path
from src.data_pipeline import FeaturePreprocessor
from src.expected_loss import (
    ExpectedLossEngine,
    apply_scope_override,
    validate_application_scope,
)
from src.explainability import AdverseActionExplainer, XGBoostReasonCodeExplainer
from src.scorecard import CreditScorecard

CFG = load_config()
REPORTS = resolve_path(CFG["paths"]["reports_dir"])
MODELS = resolve_path(CFG["paths"]["models_dir"])


def _load_recommended_policy() -> str:
    p = REPORTS / "05_policy_thresholds.json"
    if p.exists():
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
        if "recommended_policy" in data:
            return str(data["recommended_policy"])
    return str(CFG["expected_loss"]["recommended_policy"])


REC_POLICY = _load_recommended_policy()

st.set_page_config(
    page_title="Retail Credit Risk & Underwriting Engine",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
<style>
.badge-approve {
    background:#1e8449; color:white; padding:4px 12px; border-radius:6px; font-weight:700; letter-spacing:0.5px;
}
.badge-review {
    background:#d68910; color:white; padding:4px 12px; border-radius:6px; font-weight:700; letter-spacing:0.5px;
}
.badge-decline {
    background:#c0392b; color:white; padding:4px 12px; border-radius:6px; font-weight:700; letter-spacing:0.5px;
}
</style>
""",
    unsafe_allow_html=True,
)


def load_csv(name: str):
    p = REPORTS / name
    if p.exists():
        return pd.read_csv(p)
    st.warning(f"Report file missing: `reports/{name}`. Run `python run_pipeline.py` first.")
    return None


def load_json(name: str):
    p = REPORTS / name
    if p.exists():
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


def show_img(name: str, caption: str = ""):
    p = REPORTS / name
    if p.exists():
        st.image(str(p), caption=caption, width="stretch")
    else:
        st.info(f"Plot not yet generated: `reports/{name}`")


def decision_badge(dec: str) -> str:
    cls = {"APPROVE": "badge-approve", "REVIEW": "badge-review", "DECLINE": "badge-decline"}.get(dec, "")
    return f'<span class="{cls}">{dec}</span>'


def style_traffic_light(val: str) -> str:
    if val == "GREEN":
        return "background-color:#d5f5e3; color:#145a32; font-weight:600"
    if val == "AMBER":
        return "background-color:#fef3cd; color:#7d6608; font-weight:600"
    if val == "RED":
        return "background-color:#fadbd8; color:#922b21; font-weight:700"
    return ""


@st.cache_resource(show_spinner="Loading trained scoring artifacts...")
def load_artifacts():
    artifacts = {}
    try:
        artifacts["prep"] = FeaturePreprocessor.load(MODELS / "feature_preprocessor.pkl")
        artifacts["binner"] = WOEBinner.load(MODELS / "woe_binner.pkl")
        artifacts["scorecard"] = CreditScorecard.load(MODELS / "logistic_scorecard.pkl")
        artifacts["xgb_bundle"] = joblib.load(MODELS / "xgboost_challenger_calibrated.pkl")
        artifacts["xgb_explainer"] = XGBoostReasonCodeExplainer(
            artifacts["xgb_bundle"]["xgb_model"],
            artifacts["xgb_bundle"]["feature_names"],
            CFG["reason_codes"],
        )
    except Exception as exc:
        artifacts["error"] = str(exc)
    return artifacts


# ── Header ──────────────────────────────────────────────────────────────────
st.title("Retail Credit Risk & Underwriting Decision Engine")
st.caption(
    "WOE/IV Logistic Scorecard + Calibrated XGBoost Challenger | Expected Credit Loss (PD × EAD × LGD) | "
    "PSI/CSI Governance | Adverse-Action Reason Codes & SHAP | Scenario Analysis"
)

tabs = st.tabs(
    [
        "1. Executive Overview",
        "2. Scorecard & Challenger",
        "3. Live Applicant Scorer",
        "4. Underwriting Policies",
        "5. Monitoring & Explainability",
        "6. Scenario Analysis",
    ]
)

# ═══════════════════════════════════════════════════════════════════════════
# TAB 1: EXECUTIVE OVERVIEW
# ═══════════════════════════════════════════════════════════════════════════
with tabs[0]:
    st.header("Executive Summary & Pipeline Architecture")
    meta = load_json("01_dataset_metadata.json")
    mat_comp_df = load_csv("06_oot_maturity_comparison.csv")
    pol_mat_df = load_csv("05_policy_comparison_mature.csv")
    mon_json = load_json("06_monitoring_summary.json")
    split_df = load_csv("01_split_summary.csv")

    if mat_comp_df is not None and pol_mat_df is not None:
        mat_rows = mat_comp_df[mat_comp_df["oot_view"].str.contains("Mature")]
        oot_lr = mat_rows[mat_rows["model"].str.contains("LR")].iloc[0]
        oot_xgb = mat_rows[mat_rows["model"].str.contains("XGBoost")].iloc[0]
        rec_row = pol_mat_df[pol_mat_df["policy_code"] == REC_POLICY].iloc[0]

        st.caption(
            f"Headline KPIs reflect **2017 Mature OOT** (`<= 2017-12`, N = {int(oot_xgb['n_loans']):,}, "
            f"observed DR = {oot_xgb['default_rate_pct']:.2f}%). PSI reflects Train → Full OOT."
        )
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Dataset Size", f"{meta['n_clean_rows']:,}" if meta else "~1.35M")
        k2.metric("LR Scorecard (2017 OOT KS)", f"{oot_lr['ks']:.3f}", f"AUC {oot_lr['roc_auc']:.3f} | ECE {oot_lr['ece']:.4f}")
        k3.metric("XGBoost (2017 OOT KS)", f"{oot_xgb['ks']:.3f}", f"AUC {oot_xgb['roc_auc']:.3f} | ECE {oot_xgb['ece']:.4f}")
        k4.metric(
            f"{REC_POLICY} 2017 Backtested Savings",
            f"${rec_row['actual_savings']/1e6:,.0f}M",
            f"Exp ${rec_row['expected_savings']/1e6:,.0f}M | Apr {rec_row['approve_pct']:.1f}%",
        )
        if mon_json:
            psi_pd = mon_json["psi_train_to_test"].get("XGB Calibrated PD", 0.0)
            k5.metric("OOT PD Stability (PSI)", f"{psi_pd:.4f}", "GREEN (< 0.10)" if psi_pd < 0.10 else "CHECK")

    c1, c2 = st.columns([3, 2])
    with c1:
        st.markdown(
            f"""
            ### End-to-End Retail Underwriting Lifecycle
            1. **Leakage Audit & Out-of-Time Split** — Audits for post-approval/proxy columns (`recoveries`, `total_pymnt`, `grade`, `sub_grade`, `int_rate`, which are absent from this pre-curated extract), drops `id`, `zip_code`, `title`, `desc` plus `addr_state` (fair-lending grounds) and `experience_c` (near-constant) by choice, imputes 38 `dti_n == 999` placeholders with the Train median, and splits chronologically by `issue_d` (70% / 15% / 15%).
            2. **Train-Only WOE / IV Binning** — `WOEBinner` fits quantile and categorical bins strictly on training data with monotonicity governance checks.
            3. **Interpretable LR Scorecard (300–900)** — Calibrated Logistic Regression + portfolio-anchored PDO scaling (`base_score=650`, `base_odds=4:1`, `PDO=75`) populating 7 CIBIL-style bands monotonically.
            4. **Calibrated XGBoost Challenger** — Captures non-linear interactions (`scale_pos_weight = 1.0` after ablation confirmed no ranking gain from reweighting) with Isotonic calibration and Swap-Set Analysis.
            5. **Expected Credit Loss & Max-PD Decisioning** — 2D policy (`ECL = Calibrated PD × EAD × LGD (60%)` + PD cap) across `Growth`, `{REC_POLICY}` *(chosen to limit large single-borrower exposures)*, and `Conservative` tiers with validation-frozen thresholds.
            6. **Governance, Transparency & Scenario Analysis** — Monthly PSI/CSI monitoring, decision-aligned TreeSHAP + exposure-limit reason codes, FastAPI `/score` endpoint with 422 validation, and deterministic PD/LGD scenario analysis.
            """
        )
    with c2:
        st.subheader("Chronological Out-of-Time Splits")
        if split_df is not None:
            st.dataframe(split_df, width="stretch", hide_index=True)

    show_img("01_eda_overview.png", caption="EDA Overview: Origination Trends, FICO, Loan-to-Revenue, and Housing Default Rates")

# ═══════════════════════════════════════════════════════════════════════════
# TAB 2: SCORECARD & CHALLENGER
# ═══════════════════════════════════════════════════════════════════════════
with tabs[1]:
    st.header("Champion (LR Scorecard) vs Challenger (XGBoost)")

    comp_df = load_csv("04_lr_vs_xgb_comparison.csv")
    if comp_df is not None:
        st.subheader("Discrimination & Calibration Across Splits")
        st.dataframe(comp_df, width="stretch", hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("WOE / Information Value Ranking")
        iv_df = load_csv("02_woe_iv_summary.csv")
        if iv_df is not None:
            st.dataframe(iv_df, width="stretch", hide_index=True)
    with c2:
        st.subheader("OOT CIBIL-Style Score Bands (300–900)")
        band_df = load_csv("03_score_band_analysis.csv")
        if band_df is not None:
            st.dataframe(band_df, width="stretch", hide_index=True)

    c3, c4 = st.columns(2)
    with c3:
        show_img("03_scorecard_diagnostics.png", caption="LR Scorecard Score Spread, Band Monotonicity, KS Curve & Coefficients")
    with c4:
        show_img("04_calibration_curve.png", caption="Reliability Diagram & Calibration Impact on Predicted PD")

    st.subheader("Calibration Benchmark & Swap-Set Analysis (85% Approval Cutoff)")
    c5, c6 = st.columns(2)
    with c5:
        cal_df = load_csv("04_calibration_comparison.csv")
        if cal_df is not None:
            st.dataframe(
                cal_df[["model", "brier", "naive_brier", "ece", "mean_pred_pd", "actual_default_rate", "ks"]],
                width="stretch",
                hide_index=True,
            )
    with c6:
        swap_df = load_csv("04_swap_set_analysis.csv")
        if swap_df is not None:
            st.dataframe(swap_df, width="stretch", hide_index=True)

    with st.expander("View Scorecard-Only Points Table (Explains LR Scorecard 300–900 Only — Not the XGBoost + ECL Decision)"):
        st.caption(
            "This bin-level additive points table explains the 300–900 Logistic Regression Scorecard only. "
            "Underwriting decisions (APPROVE / REVIEW / DECLINE) use calibrated XGBoost PD + ECL and are explained via TreeSHAP."
        )
        pts_df = load_csv("03_scorecard_points_table.csv")
        if pts_df is not None:
            st.dataframe(pts_df, width="stretch", hide_index=True)

# ═══════════════════════════════════════════════════════════════════════════
# TAB 3: LIVE APPLICANT SCORER
# ═══════════════════════════════════════════════════════════════════════════
with tabs[2]:
    st.header("Interactive Applicant What-If Scorer")
    st.caption("Simulate real-time LR Credit Score, Calibrated XGBoost PD, ECL, Policy Decision, and Adverse-Action Reason Codes.")

    art = load_artifacts()
    thresh_json = load_json("05_policy_thresholds.json")
    meta = load_json("01_dataset_metadata.json")

    if "error" in art or thresh_json is None:
        st.error(f"Models or policy thresholds missing. Run `python run_pipeline.py` first. ({art.get('error', '')})")
    else:
        prep = art["prep"]
        binner = art["binner"]
        sc = art["scorecard"]
        xgb_model = art["xgb_bundle"]["xgb_model"]
        calibrator = art["xgb_bundle"]["calibrator"]
        lgd = float(thresh_json["lgd"])
        fico_lo, fico_hi = meta["fico_range"] if meta else (662, 848)

        scope_cfg = CFG.get("model_scope", {})
        min_fico = int(scope_cfg.get("min_fico", 660))
        max_fico = int(scope_cfg.get("max_fico", 850))
        min_rev = int(scope_cfg.get("min_revenue", 10_000))
        min_loan = int(scope_cfg.get("min_loan_amnt", 500))
        max_loan = int(scope_cfg.get("max_loan_amnt", 40_000))

        tiers = list(thresh_json["constrained_ecl_thresholds"].keys())
        default_tier_idx = tiers.index(REC_POLICY) if REC_POLICY in tiers else 0

        in1, in2, in3 = st.columns(3)
        with in1:
            fico = st.slider("FICO Score (fico_n)", min_value=min_fico, max_value=max_fico, value=700, step=2)
            dti = st.slider("Debt-to-Income Ratio (dti_n, %)", min_value=0.0, max_value=40.0, value=18.0, step=0.5)
            selected_tier = st.selectbox("Underwriting Policy Tier", options=tiers, index=default_tier_idx)
        with in2:
            loan_amnt = st.slider("Requested Loan Amount ($)", min_value=min_loan, max_value=max_loan, value=15_000, step=500)
            revenue = st.slider("Annual Income / Revenue ($)", min_value=min_rev, max_value=250_000, value=65_000, step=2_500)
        with in3:
            ho_opts = prep.cat_vocab_.get("home_ownership_n", ["MORTGAGE", "RENT", "OWN"])
            home_own = st.selectbox("Home Ownership", options=ho_opts, index=0)
            emp_opts = prep.cat_vocab_.get("emp_length", ["10+ years", "5 years", "2 years", "< 1 year"])
            emp_len = st.selectbox("Employment Length", options=emp_opts, index=0)
            purp_opts = prep.cat_vocab_.get("purpose", ["debt_consolidation", "credit_card", "home_improvement"])
            purpose = st.selectbox("Loan Purpose", options=purp_opts, index=0)

        scope_err = validate_application_scope(float(fico), float(revenue), float(loan_amnt), scope_cfg)
        if scope_err:
            st.error(scope_err)

        tier_cfg = thresh_json["constrained_ecl_thresholds"][selected_tier]
        tier_rev = float(tier_cfg["review_threshold"])
        tier_dec = float(tier_cfg["decline_threshold"])
        tier_pd_rev = float(tier_cfg["pd_review_threshold"])
        tier_pd_dec = float(tier_cfg["pd_decline_threshold"])

        row_dict = {
            "fico_n": float(fico),
            "dti_n": float(dti),
            "loan_amnt": float(loan_amnt),
            "revenue": float(revenue),
            "home_ownership_n": home_own,
            "emp_length": emp_len,
            "purpose": purpose,
        }
        row_df = pd.DataFrame([row_dict])
        eng_df = prep.add_engineered_features(row_df)
        X_xgb = prep.transform_for_xgb(row_df)
        X_woe = binner.transform(eng_df[prep.numeric_cols + prep.categorical_cols])

        raw_xgb_pd = float(xgb_model.predict_proba(X_xgb)[0, 1])
        cal_xgb_pd = float(calibrator.predict([raw_xgb_pd])[0])
        cal_lr_pd = float(sc.predict_proba(X_woe, calibrated=True)[0])
        credit_score = int(sc.predict_score(X_woe)[0])
        ecl_val = round(cal_xgb_pd * loan_amnt * lgd, 2)
        decs, trigs = ExpectedLossEngine.diagnose_policy_trigger([cal_xgb_pd], [ecl_val], tier_cfg)
        decision = str(decs[0])
        trigger = str(trigs[0])
        decision, trigger, scope_reason = apply_scope_override(
            decision, trigger, float(loan_amnt), float(revenue), scope_cfg
        )

        st.markdown("---")
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("CIBIL-Style Score", f"{credit_score} / 900")
        m2.metric("Calibrated XGB PD", f"{cal_xgb_pd*100:.2f}%", f"Cap {tier_pd_dec*100:.1f}%")
        m3.metric("Calibrated LR PD", f"{cal_lr_pd*100:.2f}%")
        m4.metric("Expected Credit Loss", f"${ecl_val:,.2f}", f"LGD {lgd:.0%}")
        with m5:
            st.markdown(f"**{selected_tier} Policy Decision** *(Trigger: `{trigger}`)*")
            st.markdown(decision_badge(decision), unsafe_allow_html=True)
            st.caption(
                f"ECL: Rev ≥ ${tier_rev:,.0f} | Dec ≥ ${tier_dec:,.0f} · "
                f"PD: Rev ≥ {tier_pd_rev*100:.1f}% | Dec ≥ {tier_pd_dec*100:.1f}%"
            )

        r_col, s_col = st.columns(2)
        with r_col:
            st.subheader("Decision-Aligned Adverse-Action Reasons (XGBoost TreeSHAP + ECL + Scope)")
            st.caption(
                "SHAP values explain raw XGBoost log-odds (before Isotonic calibration). "
                "Only risk-increasing factors >= 0.05 log-odds (plus ECL exposure limit or model-scope affordability rule when triggered) are shown; "
                "every feature in the model can appear honestly (`addr_state` was removed from the model)."
            )
            if scope_reason is not None:
                st.dataframe(pd.DataFrame([scope_reason]), width="stretch", hide_index=True)
            else:
                xgb_exp = art["xgb_explainer"].explain_single(X_xgb, decision, trigger)
                if decision == "APPROVE":
                    st.success("Application Approved — no adverse-action reason codes apply.")
                elif len(xgb_exp["reasons"]) > 0:
                    st.dataframe(pd.DataFrame(xgb_exp["reasons"]), width="stretch", hide_index=True)
                else:
                    st.info("No positive customer-facing risk drivers exceeded zero.")

            with st.expander("Scorecard-Only Explanation (LR 300–900 WOE Points — Not Used for Decision)"):
                lr_explainer = AdverseActionExplainer(sc, CFG["reason_codes"])
                lr_exp = lr_explainer.explain_single(X_woe.iloc[0], credit_score, decision)
                st.dataframe(
                    pd.DataFrame(lr_exp["all_contributions"])[["feature", "woe", "score_points_impact", "label"]],
                    width="stretch",
                    hide_index=True,
                )

        with s_col:
            st.subheader("2D Policy + Scope Sensitivity Across Loan Amounts")
            sweep_amnts = np.linspace(min_loan, max_loan, 40)
            sweep_df = pd.DataFrame([dict(row_dict, loan_amnt=float(a)) for a in sweep_amnts])
            sweep_X = prep.transform_for_xgb(sweep_df)
            sweep_pd = calibrator.predict(xgb_model.predict_proba(sweep_X)[:, 1])
            sweep_ecl = sweep_pd * sweep_amnts * lgd
            raw_sweep_decs, raw_sweep_trigs = ExpectedLossEngine.diagnose_policy_trigger(sweep_pd, sweep_ecl, tier_cfg)
            sweep_decs = np.array(
                [
                    apply_scope_override(str(d), str(t), float(a), float(revenue), scope_cfg)[0]
                    for d, t, a in zip(raw_sweep_decs, raw_sweep_trigs, sweep_amnts)
                ]
            )

            dec_colors = {"APPROVE": "#27AE60", "REVIEW": "#F39C12", "DECLINE": "#E74C3C"}
            fig, ax = plt.subplots(figsize=(7, 4))
            ax.plot(sweep_amnts / 1000, sweep_ecl, color="#7F8C8D", linewidth=1.4, alpha=0.7)
            for dec_lbl in ["APPROVE", "REVIEW", "DECLINE"]:
                m = sweep_decs == dec_lbl
                if m.any():
                    ax.scatter(
                        sweep_amnts[m] / 1000,
                        sweep_ecl[m],
                        color=dec_colors[dec_lbl],
                        s=28,
                        label=f"{dec_lbl} (2D PD+ECL)",
                        zorder=4,
                    )
            ax.axhline(tier_rev, color="#F39C12", linestyle="--", linewidth=1.0, label=f"ECL Review (${tier_rev:,.0f})")
            ax.axhline(tier_dec, color="#E74C3C", linestyle="--", linewidth=1.0, label=f"ECL Decline (${tier_dec:,.0f})")
            ax.scatter([loan_amnt / 1000], [ecl_val], color="black", marker="*", s=140, zorder=6, label="Selected Loan")
            ax.set_xlabel("Loan Amount ($ Thousands)")
            ax.set_ylabel("Expected Credit Loss ($)")
            ax.set_title(
                f"Decision Curve ({selected_tier}: PD Cap {tier_pd_dec*100:.1f}%, ECL Cap ${tier_dec:,.0f})",
                fontweight="bold",
            )
            ax.legend(fontsize=7.5, ncol=2)
            ax.grid(True, alpha=0.3)
            st.pyplot(fig)
            plt.close(fig)

# ═══════════════════════════════════════════════════════════════════════════
# TAB 4: UNDERWRITING POLICIES
# ═══════════════════════════════════════════════════════════════════════════
with tabs[3]:
    st.header("Expected Credit Loss Decisioning & Policy Comparison")
    thresh_t4 = load_json("05_policy_thresholds.json")
    pol_mat_df = load_csv("05_policy_mature_vs_full.csv")
    base_m = int(round(thresh_t4["assumed_lifetime_margin"] * 100)) if thresh_t4 and "assumed_lifetime_margin" in thresh_t4 else 20
    base_lgd_pct = int(round(thresh_t4["lgd"] * 100)) if thresh_t4 and "lgd" in thresh_t4 else 60
    opt_pd_pct = base_m / (base_m + base_lgd_pct) * 100.0
    period_note = ""
    if pol_mat_df is not None and REC_POLICY in set(pol_mat_df["policy_code"]) and "XGB-Cutoff" in set(pol_mat_df["policy_code"]):
        pm = pol_mat_df.set_index("policy_code")
        rec_mat = float(pm.loc[REC_POLICY, "actual_savings_mature"]) / 1e6
        xgb_mat = float(pm.loc["XGB-Cutoff", "actual_savings_mature"]) / 1e6
        rec_full = float(pm.loc[REC_POLICY, "actual_savings_full"]) / 1e6
        xgb_full = float(pm.loc["XGB-Cutoff", "actual_savings_full"]) / 1e6
        mat_winner = REC_POLICY if rec_mat >= xgb_mat else "XGB-Cutoff"
        full_winner = REC_POLICY if rec_full >= xgb_full else "XGB-Cutoff"
        period_note = (
            f" On backtested savings at {base_m}% margin, `{REC_POLICY}` (${rec_mat:.1f}M) and `XGB-Cutoff` (${xgb_mat:.1f}M) "
            f"have insufficient evidence of a difference at the 5% level on 2017 Mature OOT, while **`{full_winner}` leads on Full OOT** "
            f"(`{REC_POLICY}` ${rec_full:.1f}M vs `XGB-Cutoff` ${xgb_full:.1f}M)."
        )
    st.info(
        f"**Policy Selection & Economic Assumptions:** `{REC_POLICY}` is chosen strictly on Validation **among the three operational tiers** "
        f"(`Growth`, `Balanced`, `Conservative`) with a `>= 70%` validation approval floor as a **choice to limit large single-borrower exposures**, "
        f"not as the most profitable policy.{period_note}\n\n"
        f"**Why an ECL cap exists:** With lifetime margin proportional to loan size (assumed **{base_m}%** on repaid principal; no interest rate/term in data), "
        f"the profit-optimal rule is a pure PD cutoff `margin / (margin + LGD) = {opt_pd_pct:.1f}%`. The ECL dollar cap acts as a **single-borrower exposure limit**, not a profit optimizer. "
        f"`REVIEW` incurs `${int(round(thresh_t4['review_cost'])) if thresh_t4 else 50}/case` with **no modelled loss-reduction benefit** (`review_recovery_eff = 0`). "
        f"Historical backtests do not include the live API/dashboard model-scope checks."
    )

    if pol_mat_df is not None:
        st.subheader("Policy Comparison & Break-Even Margins: Mature OOT (≤ Dec 2017, Main) vs. Full OOT")
        st.dataframe(pol_mat_df, width="stretch", hide_index=True)

    pol_df = load_csv("05_policy_comparison.csv")
    if pol_df is not None:
        st.subheader("Detailed 7-Policy Breakdown (Full OOT Test)")
        st.dataframe(pol_df, width="stretch", hide_index=True)

    show_img("05_policy_comparison.png", caption="Full OOT Policy Savings, Approved Bad Rate, and Margin Sensitivity Curves")

    sens_mat_df = load_csv("05_margin_sensitivity_mature.csv")
    if sens_mat_df is not None:
        st.subheader("Lifetime Margin Sensitivity (10%–35%) & Break-Even Margin — 2017 Mature OOT (Main View)")
        st.dataframe(sens_mat_df, width="stretch", hide_index=True)

    sens_df = load_csv("05_margin_sensitivity.csv")
    if sens_df is not None:
        st.subheader("Lifetime Margin Sensitivity (10%–35%) & Break-Even Margin — Full OOT (2017–2018)")
        st.dataframe(sens_df, width="stretch", hide_index=True)

    lgd_sens_df = load_csv("05_lgd_sensitivity.csv")
    if lgd_sens_df is not None:
        st.subheader("LGD Sensitivity — Profit-Optimal Pure PD Cutoff: margin / (margin + LGD)")
        st.dataframe(lgd_sens_df, width="stretch", hide_index=True)

    band_df = load_csv("05_risk_band_summary.csv")
    if band_df is not None:
        st.subheader("Portfolio Exposure & ECL by Calibrated PD Risk Band")
        st.dataframe(band_df, width="stretch", hide_index=True)

# ═══════════════════════════════════════════════════════════════════════════
# TAB 5: MONITORING & EXPLAINABILITY
# ═══════════════════════════════════════════════════════════════════════════
with tabs[4]:
    st.header("Production-Style Monitoring (PSI / CSI) & SHAP Explainability")

    mat_df = load_csv("06_oot_maturity_comparison.csv")
    monthly_df = load_csv("06_monthly_monitoring.csv")
    split_t5_df = load_csv("01_split_summary.csv")
    if mat_df is not None:
        st.subheader("Mature OOT (≤ Dec 2017, Main View) vs. Full OOT Period")
        mat_xgb_ece = float(
            mat_df[mat_df["oot_view"].str.contains("Mature") & mat_df["model"].str.contains("XGBoost")]["ece"].iloc[0]
        )
        dec18_txt = "~1.0%"
        if monthly_df is not None and (monthly_df["period"] == "2018-12").any():
            dec18_row = monthly_df[monthly_df["period"] == "2018-12"].iloc[0]
            dec18_txt = f"{dec18_row['actual_dr_pct']:.2f}% (vs {dec18_row['mean_pred_pd_pct']:.1f}% predicted PD)"
        st.caption(
            f"Because the Zenodo extract contains only finished loans, 2018 originations are heavily skewed toward early prepayments "
            f"(right-censoring: observed default drops to {dec18_txt} by Dec 2018). "
            f"Calibration is strong on finished 2017 loans (XGB ECE = {mat_xgb_ece:.4f}), but Validation and 2017 may share the same finished-loans bias, "
            f"so true population calibration cannot be confirmed without active-loan snapshots."
        )
        st.dataframe(mat_df, width="stretch", hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Population Stability Index (PSI)")
        psi_df = load_csv("06_psi_summary.csv")
        if psi_df is not None:
            st.dataframe(
                psi_df.style.map(style_traffic_light, subset=["status_val", "status_test"]),
                width="stretch",
                hide_index=True,
            )
    with c2:
        st.subheader("Characteristic Stability Index (CSI)")
        csi_df = load_csv("06_csi_summary.csv")
        if csi_df is not None:
            st.dataframe(
                csi_df.style.map(style_traffic_light, subset=["status_val", "status_test"]),
                width="stretch",
                hide_index=True,
            )

    st.subheader("Monthly Cohort Stability & Calibration Tracking")
    m1, m2 = st.columns(2)
    with m1:
        show_img("06_monthly_auc_ks.png", caption="Monthly ROC-AUC & KS vs Validation Baseline")
    with m2:
        show_img("06_policy_decision_mix.png", caption=f"Monthly {REC_POLICY} Policy Decision Mix (Frozen Thresholds)")
    show_img("06_monthly_calibration.png", caption="Monthly Calibration Tracking (Mean Calibrated PD vs Observed Default Rate)")

    alert_split_df = load_csv("06_alert_by_split.csv")
    if alert_split_df is not None:
        st.subheader("Monitoring Alerts by Period & Severity (Train 2007–2011 vs 2012+ and OOT)")
        as_map = alert_split_df.set_index("period_group")
        tr_tot = as_map.loc["Train (Total)"]
        tr_early = as_map.loc["Train (2007-2011)"]
        tr_late = as_map.loc["Train (2012-2016)"]
        oot_17 = as_map.loc["OOT Test (2017 Mature)"]
        oot_18 = as_map.loc["OOT Test (2018 Immature)"]
        gap_txt = "4–10 pp"
        if monthly_df is not None:
            sub_m = monthly_df[(monthly_df["period"] >= "2012-01") & (monthly_df["period"] <= "2016-03")]
            if len(sub_m) > 0:
                gap_txt = f"{sub_m['calib_gap_pp'].min():.1f}–{sub_m['calib_gap_pp'].max():.1f} pp across all {len(sub_m)} months"
        tr_dr_txt, val_dr_txt = "18.69%", "24.85%"
        if split_t5_df is not None:
            tr_dr_txt = f"{split_t5_df[split_t5_df['split'].str.startswith('Train')]['default_rate_pct'].iloc[0]:.2f}%"
            val_dr_txt = f"{split_t5_df[split_t5_df['split'].str.startswith('Validation')]['default_rate_pct'].iloc[0]:.2f}%"
        st.caption(
            f"Train alerts ({int(tr_tot['total_alerts'])} total): "
            f"{int(tr_early['total_alerts'])} ({int(tr_early['red_alerts'])} RED, {int(tr_early['amber_alerts'])} AMBER) come from 2007–2011, "
            f"and {int(tr_late['total_alerts'])} ({int(tr_late['red_alerts'])} RED, {int(tr_late['amber_alerts'])} AMBER) from 2012–2016 "
            f"(calibration gap {gap_txt} from 2012-01 to 2016-03 because calibration used Validation at {val_dr_txt} DR vs Train at {tr_dr_txt}). "
            f"OOT alerts ({int(oot_18['total_alerts'])} total: {int(oot_18['red_alerts'])} RED, {int(oot_18['amber_alerts'])} AMBER) "
            f"occur in immature 2018 cohorts ({int(oot_17['total_alerts'])} alerts in 2017)."
        )
        st.dataframe(alert_split_df, width="stretch", hide_index=True)

    alerts_df = load_csv("06_alert_summary.csv")
    if alerts_df is not None and len(alerts_df) > 0:
        st.subheader("Monitoring Alert Log")
        sev_filter = st.multiselect("Filter Alert Severity", options=["RED", "AMBER"], default=["RED", "AMBER"])
        filtered = alerts_df[alerts_df["severity"].isin(sev_filter)]
        st.dataframe(
            filtered.style.map(style_traffic_light, subset=["severity"]),
            width="stretch",
            hide_index=True,
        )

    st.markdown("---")
    st.subheader("Decision-Aligned Explainability: XGBoost TreeSHAP & Adverse-Action Reason Codes")
    state_audit_df = load_csv("07_pre_removal_addr_state_audit.csv")
    state_pct_txt = (
        f"{float(state_audit_df['addr_state_in_raw_top3_pct'].iloc[0]):.1f}%"
        if state_audit_df is not None and len(state_audit_df) > 0
        else "13.8%"
    )
    min_shap_cfg = float(CFG["reason_codes"].get("min_shap_log_odds", 0.05))
    st.caption(
        f"TreeSHAP explains raw XGBoost log-odds (before Isotonic calibration). Reason codes include only risk-increasing factors "
        f"(SHAP >= {min_shap_cfg:.2f} log-odds, falling back to the top positive factor if needed) plus the exposure-limit reason when ECL triggers, "
        f"and return no reasons for APPROVE. `addr_state` was removed from the model on fair-lending grounds after an earlier audit found it ranked top-3 in {state_pct_txt} of adverse cases."
    )
    e1, e2 = st.columns(2)
    with e1:
        show_img("07_shap_summary.png", caption="TreeSHAP Beeswarm Summary (Raw Log-Odds, OOT Stratified Sample)")
    with e2:
        show_img("07_shap_bar.png", caption="Global Mean |SHAP| Feature Importance (Raw Log-Odds)")

    d1, d2 = st.columns(2)
    with d1:
        show_img("07_shap_dependence_fico.png", caption="SHAP Dependence: FICO Score")
        show_img("07_shap_dependence_dti.png", caption="SHAP Dependence: DTI")
    with d2:
        show_img("07_shap_dependence_loan_to_revenue.png", caption="SHAP Dependence: Loan-to-Revenue Ratio")
        show_img("07_shap_dependence_loan_amnt.png", caption="SHAP Dependence: Loan Amount")

    sample_df = load_csv("07_sample_explanations.csv")
    if sample_df is not None:
        st.subheader("Sample Applicant Decision & Reason-Code Walkthrough (PD-Only, ECL-Only, Both, Review, Approve)")
        st.dataframe(sample_df, width="stretch", hide_index=True)

# ═══════════════════════════════════════════════════════════════════════════
# TAB 6: SCENARIO ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════
with tabs[5]:
    st.header("Scenario Analysis: PD & LGD Sensitivity Simulator")
    st.caption(
        "Deterministic scenario analysis multiplying calibrated PD (`1.0×–2.0×`) and varying LGD (`50%–85%`) "
        "on the OOT Test sample under validation-frozen underwriting thresholds."
    )

    stress_df = load_csv("05_oot_stress_sample.csv")
    thresh_json = load_json("05_policy_thresholds.json")

    if stress_df is not None and thresh_json is not None:
        tiers = list(thresh_json["constrained_ecl_thresholds"].keys())
        default_idx = tiers.index(REC_POLICY) if REC_POLICY in tiers else 0

        sc1, sc2, sc3 = st.columns(3)
        with sc1:
            stress_tier = st.selectbox("Active Policy Tier", options=tiers, index=default_idx, key="stress_tier")
        with sc2:
            pd_mult = st.slider("Recession PD Multiplier", min_value=1.00, max_value=2.00, value=1.35, step=0.05)
        with sc3:
            stressed_lgd = st.slider("Stressed LGD (%)", min_value=50, max_value=85, value=70, step=5) / 100.0

        tier_cfg = thresh_json["constrained_ecl_thresholds"][stress_tier]
        rev_t = float(tier_cfg["review_threshold"])
        dec_t = float(tier_cfg["decline_threshold"])
        pd_rev_t = float(tier_cfg["pd_review_threshold"])
        pd_dec_t = float(tier_cfg["pd_decline_threshold"])
        base_lgd = float(thresh_json["lgd"])

        base_pd = stress_df["calibrated_pd"].values
        ead = stress_df["loan_amnt"].values
        stressed_pd = np.clip(base_pd * pd_mult, 0.0, 0.99)

        base_ecl = base_pd * ead * base_lgd
        stress_ecl = stressed_pd * ead * stressed_lgd

        base_dec = ExpectedLossEngine.apply_tier_policy(base_pd, base_ecl, tier_cfg)
        stress_dec = ExpectedLossEngine.apply_tier_policy(stressed_pd, stress_ecl, tier_cfg)

        base_apr_pct = float((base_dec == "APPROVE").mean() * 100)
        stress_apr_pct = float((stress_dec == "APPROVE").mean() * 100)
        base_dec_pct = float((base_dec == "DECLINE").mean() * 100)
        stress_dec_pct = float((stress_dec == "DECLINE").mean() * 100)
        base_mean_ecl = float(base_ecl[base_dec == "APPROVE"].mean()) if (base_dec == "APPROVE").any() else 0.0
        stress_mean_ecl = float(stress_ecl[stress_dec == "APPROVE"].mean()) if (stress_dec == "APPROVE").any() else 0.0
        base_port_ecl = float(base_ecl[base_dec == "APPROVE"].sum())
        stress_port_ecl = float(stress_ecl[stress_dec == "APPROVE"].sum())

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Stressed Approval Rate", f"{stress_apr_pct:.1f}%", f"{stress_apr_pct - base_apr_pct:+.1f} pp vs Base")
        k2.metric("Stressed Decline Rate", f"{stress_dec_pct:.1f}%", f"{stress_dec_pct - base_dec_pct:+.1f} pp vs Base")
        k3.metric("Mean Approved ECL / Loan", f"${stress_mean_ecl:,.0f}", f"${stress_mean_ecl - base_mean_ecl:+,.0f} vs Base")
        k4.metric(
            "Sample Approved ECL Pool",
            f"${stress_port_ecl/1e6:,.2f}M",
            f"{(stress_port_ecl / max(base_port_ecl, 1) - 1) * 100:+.1f}% vs Base",
        )

        # Scenario Ladder Table & Charts
        scenarios = [
            ("Baseline (1.00× PD, 60% LGD)", 1.00, base_lgd),
            ("Mild Downturn (1.25× PD, 65% LGD)", 1.25, 0.65),
            ("Adverse Recession (1.50× PD, 70% LGD)", 1.50, 0.70),
            ("Severe Stress (1.75× PD, 75% LGD)", 1.75, 0.75),
            (f"Custom ({pd_mult:.2f}× PD, {int(stressed_lgd*100)}% LGD)", pd_mult, stressed_lgd),
        ]
        sc_rows = []
        for s_name, mult, lgd_s in scenarios:
            p_s = np.clip(base_pd * mult, 0.0, 0.99)
            e_s = p_s * ead * lgd_s
            d_s = ExpectedLossEngine.apply_tier_policy(p_s, e_s, tier_cfg)
            apr_m = d_s == "APPROVE"
            sc_rows.append(
                {
                    "Scenario": s_name,
                    "Approve %": round(float(apr_m.mean() * 100), 1),
                    "Review %": round(float((d_s == "REVIEW").mean() * 100), 1),
                    "Decline %": round(float((d_s == "DECLINE").mean() * 100), 1),
                    "Mean Portfolio PD %": round(float(p_s.mean() * 100), 2),
                    "Approved ECL / Loan ($)": round(float(e_s[apr_m].mean()), 0) if apr_m.any() else 0.0,
                    "Total Unfiltered ECL ($M)": round(float(e_s.sum() / 1e6), 2),
                }
            )
        sc_table = pd.DataFrame(sc_rows)
        st.subheader(
            f"Scenario Analysis Ladder — {stress_tier} Tier "
            f"(ECL: ≥${rev_t:,.0f}/${dec_t:,.0f} | PD: ≥{pd_rev_t*100:.1f}%/{pd_dec_t*100:.1f}%)"
        )
        st.dataframe(sc_table, width="stretch", hide_index=True)

        p1, p2 = st.columns(2)
        with p1:
            fig, ax = plt.subplots(figsize=(7, 4.2))
            mults = np.linspace(1.0, 2.0, 21)
            apr_curve, dec_curve = [], []
            for m in mults:
                p_m = np.clip(base_pd * m, 0.0, 0.99)
                e_m = p_m * ead * stressed_lgd
                d_m = ExpectedLossEngine.apply_tier_policy(p_m, e_m, tier_cfg)
                apr_curve.append((d_m == "APPROVE").mean() * 100)
                dec_curve.append((d_m == "DECLINE").mean() * 100)
            ax.plot(mults, apr_curve, color="#27AE60", linewidth=2.2, label="Approve %")
            ax.plot(mults, dec_curve, color="#E74C3C", linewidth=2.2, label="Decline %")
            ax.axvline(pd_mult, color="#2C3E50", linestyle="--", label=f"Selected ({pd_mult:.2f}×)")
            ax.set_xlabel("PD Multiplier")
            ax.set_ylabel("Share of Applications (%)")
            ax.set_title(f"Decision Mix Sensitivity Under PD Shock (LGD={int(stressed_lgd*100)}%)", fontweight="bold")
            ax.legend(fontsize=8.5)
            ax.grid(True, alpha=0.3)
            st.pyplot(fig)
            plt.close(fig)

        with p2:
            fig, ax = plt.subplots(figsize=(7, 4.2))
            x_pos = np.arange(len(sc_table))
            ax.barh(sc_table["Scenario"][::-1], sc_table["Total Unfiltered ECL ($M)"][::-1], color="#8E44AD", alpha=0.88)
            ax.set_xlabel("Total Unfiltered Sample ECL ($ Millions)")
            ax.set_title("Portfolio Loss Exposure Across PD / LGD Scenarios", fontweight="bold")
            ax.grid(True, axis="x", alpha=0.3)
            st.pyplot(fig)
            plt.close(fig)
