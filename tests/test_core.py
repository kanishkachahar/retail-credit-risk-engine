"""Unit tests for core Credit Risk Scorecard modules."""

import numpy as np
import pandas as pd
import pytest

from src.binning import WOEBinner
from src.config import load_config
from src.data_pipeline import FeaturePreprocessor, chronological_oot_split, clean_raw_dataset
from src.evaluation import ece_score, gini_coefficient, ks_statistic
from src.expected_loss import ExpectedLossEngine
from src.explainability import AdverseActionExplainer, build_decision_reasons
from src.monitoring import calculate_psi, compute_csi, psi_status
from src.scorecard import CreditScorecard


def _make_synthetic_credit_df(n: int = 2000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2012-01-01", periods=n, freq="D")
    fico = rng.normal(710, 40, size=n).clip(660, 850)
    revenue = rng.lognormal(11.0, 0.5, size=n).clip(15000, 250000)
    loan_amnt = rng.uniform(2000, 35000, size=n)
    dti = rng.uniform(2, 35, size=n)
    ho = rng.choice(["MORTGAGE", "RENT", "OWN"], size=n, p=[0.5, 0.4, 0.1])
    emp = rng.choice(["< 1 year", "2 years", "5 years", "10+ years"], size=n)
    purpose = rng.choice(["debt_consolidation", "credit_card", "home_improvement"], size=n)
    state = rng.choice(["CA", "TX", "NY", "FL"], size=n)

    logit = -1.5 - 0.025 * (fico - 700) + 0.04 * (dti - 18) + 1.8 * (loan_amnt / revenue)
    probs = 1 / (1 + np.exp(-logit))
    default = rng.binomial(1, probs)

    return pd.DataFrame(
        {
            "issue_d": dates,
            "fico_n": fico,
            "revenue": revenue,
            "loan_amnt": loan_amnt,
            "dti_n": dti,
            "experience_c": rng.integers(0, 2, size=n),
            "home_ownership_n": pd.Series(ho, dtype="string"),  # Tests Arrow/StringDtype!
            "emp_length": emp,
            "purpose": purpose,
            "addr_state": state,
            "recoveries": default * 500.0,  # Leakage column to verify removal
            "grade": rng.choice(["A", "B", "C"], size=n),  # Proxy column
            "Default": default,
        }
    )


def test_leakage_removal_and_chronological_oot_split():
    cfg = load_config()
    df = _make_synthetic_credit_df(500)
    clean = clean_raw_dataset(df, cfg, keep_proxies=False)
    assert "recoveries" not in clean.columns
    assert "grade" not in clean.columns

    tr, va, te = chronological_oot_split(clean, cfg)
    assert len(tr) + len(va) + len(te) == len(clean)
    assert tr["issue_d"].max() <= va["issue_d"].min()
    assert va["issue_d"].max() <= te["issue_d"].min()


def test_woe_binner_train_only_and_string_dtype_handling():
    cfg = load_config()
    df = _make_synthetic_credit_df(1200)
    clean = clean_raw_dataset(df, cfg)
    tr, va, _ = chronological_oot_split(clean, cfg)

    prep = FeaturePreprocessor().fit(tr, cfg)
    tr_eng = prep.add_engineered_features(tr)
    va_eng = prep.add_engineered_features(va)
    feats = prep.numeric_cols + prep.categorical_cols

    binner = WOEBinner(cfg["woe"]).fit(tr_eng[feats], tr_eng["Default"], verbose=False)
    assert len(binner.selected_feats_) > 0
    assert "fico_n" in binner.selected_feats_

    # Inject unseen category and NaN in validation to ensure graceful handling
    va_eng.loc[0, "home_ownership_n"] = "UNSEEN_CATEGORY"
    va_eng.loc[1, "fico_n"] = np.nan
    X_va_woe = binner.transform(va_eng[feats])
    assert not X_va_woe.isna().any().any()


def test_scorecard_pdo_bounds_calibration_and_reason_codes():
    cfg = load_config()
    df = _make_synthetic_credit_df(2000)
    clean = clean_raw_dataset(df, cfg)
    tr, va, te = chronological_oot_split(clean, cfg)

    prep = FeaturePreprocessor().fit(tr, cfg)
    tr_eng, va_eng, te_eng = (
        prep.add_engineered_features(tr),
        prep.add_engineered_features(va),
        prep.add_engineered_features(te),
    )
    feats = prep.numeric_cols + prep.categorical_cols
    binner = WOEBinner(cfg["woe"]).fit(tr_eng[feats], tr_eng["Default"], verbose=False)

    X_tr_w = binner.transform(tr_eng[feats])
    X_va_w = binner.transform(va_eng[feats])
    X_te_w = binner.transform(te_eng[feats])

    sc = CreditScorecard(cfg["scorecard"]).fit(X_tr_w, tr_eng["Default"]).calibrate(X_va_w, va_eng["Default"])
    scores = sc.predict_score(X_te_w)
    assert scores.min() >= 300 and scores.max() <= 900
    assert scores.std() > 20  # Verify healthy score spread across bands

    probs = sc.predict_proba(X_te_w, calibrated=True)
    assert ks_statistic(te_eng["Default"].values, probs) > 0.15
    assert gini_coefficient(te_eng["Default"].values, probs) > 0.20
    assert ece_score(te_eng["Default"].values, probs) < 0.10

    pts = sc.get_scorecard_points_table(binner)
    assert "BASE_POINTS" in pts["feature"].values

    explainer = AdverseActionExplainer(sc, cfg["reason_codes"])
    decs = sc.predict_decision(scores)
    reasons = explainer.explain_batch(X_te_w, decs, only_adverse=False)
    assert len(reasons) == len(X_te_w)
    assert "reason_1" in reasons.columns


def test_expected_loss_and_psi_csi():
    cfg = load_config()
    engine = ExpectedLossEngine(cfg["expected_loss"])
    pds = np.array([0.05, 0.20, 0.45, 0.10, 0.30])
    eads = np.array([5000, 15000, 25000, 10000, 20000])
    y = np.array([0, 0, 1, 0, 1])

    ecls = engine.compute_ecl(pds, eads)
    assert np.isclose(ecls[0], 0.05 * 5000 * 0.60)

    rev_t, dec_t = engine.fit_constrained_thresholds(ecls, 0.60, 0.20)
    decs = engine.apply_ecl_policy(ecls, rev_t, dec_t)
    stats = engine.evaluate_policy(
        "Balanced", "Test Balanced", decs, y, pds, eads, ecls, engine.compute_actual_loss(y, eads)
    )
    assert stats["approve_pct"] + stats["review_pct"] + stats["decline_pct"] == pytest.approx(100.0, abs=0.1)

    # FIX 2 check 1: Expected cost & expected savings must NOT depend on actual outcomes y_true!
    y_flipped = 1 - y
    stats_flipped = engine.evaluate_policy(
        "Balanced", "Test Balanced", decs, y_flipped, pds, eads, ecls, engine.compute_actual_loss(y_flipped, eads)
    )
    assert stats["expected_total_cost"] == stats_flipped["expected_total_cost"]
    assert stats["expected_savings"] == stats_flipped["expected_savings"]
    assert stats["actual_total_cost"] != stats_flipped["actual_total_cost"]

    # FIX 2 check 2: Break-even margin produces ~0 expected savings
    be_exp_pct = stats["expected_breakeven_margin_pct"]
    stats_at_be = engine.evaluate_policy(
        "Balanced",
        "Test Balanced",
        decs,
        y,
        pds,
        eads,
        ecls,
        engine.compute_actual_loss(y, eads),
        lifetime_margin=be_exp_pct / 100.0,
    )
    assert abs(stats_at_be["expected_savings"]) < 5.0

    # FIX 2 check 3: Higher assumed lifetime margin strictly reduces savings when loans are declined
    stats_low_m = engine.evaluate_policy(
        "Balanced", "Test", decs, y, pds, eads, ecls, engine.compute_actual_loss(y, eads), lifetime_margin=0.10
    )
    stats_high_m = engine.evaluate_policy(
        "Balanced", "Test", decs, y, pds, eads, ecls, engine.compute_actual_loss(y, eads), lifetime_margin=0.35
    )
    assert stats_low_m["expected_savings"] > stats_high_m["expected_savings"]

    # Identical distributions should produce PSI ~ 0 (GREEN)
    rng = np.random.default_rng(0)
    base = rng.normal(0.2, 0.05, 5000)
    psi_same = calculate_psi(base, base)
    assert psi_same < 0.01
    assert psi_status(psi_same) == "GREEN"

    # Heavily shifted distribution should trigger RED
    shifted = rng.normal(0.4, 0.05, 5000)
    psi_diff = calculate_psi(base, shifted)
    assert psi_diff >= 0.25
    assert psi_status(psi_diff) == "RED"


def test_2d_pd_and_ecl_policy_blocks_small_high_pd_loans():
    """A small loan with very high PD must NEVER be approved even when ECL is tiny."""
    tier_cfg = {
        "review_threshold": 3764.14,
        "decline_threshold": 4456.69,
        "pd_review_threshold": 0.3720,
        "pd_decline_threshold": 0.4073,
    }
    # Case 1: $1,000 loan at 85% PD -> ECL=$510 (well below $3,764), must DECLINE via PD rule
    # Case 2: $3,000 loan at 39% PD -> ECL=$702, must REVIEW via PD rule
    # Case 3: $35,000 loan at 25% PD -> ECL=$5,250, must DECLINE via ECL rule
    # Case 4: $10,000 loan at 12% PD -> ECL=$720, must APPROVE
    pds = np.array([0.85, 0.39, 0.25, 0.12])
    eads = np.array([1000.0, 3000.0, 35000.0, 10000.0])
    ecls = pds * eads * 0.60

    decs = ExpectedLossEngine.apply_tier_policy(pds, ecls, tier_cfg)
    assert decs[0] == "DECLINE"
    assert decs[1] == "REVIEW"
    assert decs[2] == "DECLINE"
    assert decs[3] == "APPROVE"


def test_lgd_sensitivity_profit_optimal_pd_cutoff():
    tbl = ExpectedLossEngine.lgd_sensitivity_table([0.45, 0.60, 0.75, 0.90], lifetime_margin=0.20, baseline_lgd=0.60)
    assert len(tbl) == 4
    cutoffs = dict(zip(tbl["assumed_lgd_pct"], tbl["profit_optimal_pd_cutoff_pct"]))
    assert cutoffs[45.0] == pytest.approx(30.77, abs=0.02)
    assert cutoffs[60.0] == pytest.approx(25.00, abs=0.02)
    assert cutoffs[75.0] == pytest.approx(21.05, abs=0.02)
    assert cutoffs[90.0] == pytest.approx(18.18, abs=0.02)


def test_decision_reason_codes_rules_and_fair_lending_guardrail():
    """
    FIX 4 unit tests:
      1. APPROVE returns zero adverse reasons.
      2. No risk-reducing factor (SHAP <= 0) is ever returned, even if fewer than 3 reasons qualify.
      3. ECL-only trigger includes the loan size / exposure limit reason.
      4. addr_state is NEVER returned to customers, even when it has the highest positive SHAP,
         while internal audit records that it ranked in top-3.
    """
    cfg = load_config()["reason_codes"]
    feats = ["fico_n", "dti_n", "loan_to_revenue", "loan_amnt", "addr_state_enc"]

    # Case 1: APPROVE -> empty reasons
    res_apr = build_decision_reasons(np.array([0.4, 0.2, 0.1, 0.1, 0.3]), feats, "APPROVE", "NONE", cfg)
    assert res_apr["reasons"] == []

    # Case 2: PD decline where only 1 customer-safe feature has SHAP > 0, and addr_state has highest SHAP
    res_pd = build_decision_reasons(np.array([0.35, -0.20, -0.10, -0.05, 0.60]), feats, "DECLINE", "PD", cfg)
    assert len(res_pd["reasons"]) == 1  # Fewer than 3 allowed; never pad with negative SHAP!
    assert res_pd["reasons"][0]["feature"] == "fico_n"
    assert res_pd["reasons"][0]["shap_log_odds"] > 0
    assert all(r["feature"] != "addr_state" for r in res_pd["reasons"])
    assert res_pd["addr_state_in_raw_top_n"] is True
    assert res_pd["addr_state_raw_rank"] == 1

    # Case 3: ECL-only decline -> must include ecl_exposure_limit and skip raw loan_amnt duplicate
    res_ecl = build_decision_reasons(np.array([-0.30, 0.15, 0.12, 0.40, 0.05]), feats, "DECLINE", "ECL", cfg)
    reason_feats = [r["feature"] for r in res_ecl["reasons"]]
    assert reason_feats[0] == "ecl_exposure_limit"
    assert "loan_amnt" not in reason_feats
    assert "addr_state" not in reason_feats
    assert all((r["shap_log_odds"] is None or r["shap_log_odds"] > 0) for r in res_ecl["reasons"])
