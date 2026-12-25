"""Unit tests for core Credit Risk Scorecard modules."""

import numpy as np
import pandas as pd
import pytest

from src.binning import WOEBinner
from src.config import load_config
from src.data_pipeline import FeaturePreprocessor, chronological_oot_split, clean_raw_dataset
from src.evaluation import ece_score, gini_coefficient, ks_statistic
from src.expected_loss import (
    ExpectedLossEngine,
    apply_scope_override,
    validate_application_scope,
)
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

    # Ex-ante expected cost & expected savings must NOT depend on actual outcomes y_true!
    y_flipped = 1 - y
    stats_flipped = engine.evaluate_policy(
        "Balanced", "Test Balanced", decs, y_flipped, pds, eads, ecls, engine.compute_actual_loss(y_flipped, eads)
    )
    assert stats["expected_total_cost"] == stats_flipped["expected_total_cost"]
    assert stats["expected_savings"] == stats_flipped["expected_savings"]
    assert stats["actual_total_cost"] != stats_flipped["actual_total_cost"]

    # Break-even margin produces ~0 expected savings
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

    # Higher assumed lifetime margin strictly reduces savings when loans are declined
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


def test_2d_pd_and_ecl_policy_blocks_high_pd_across_all_tiers_and_loan_sizes():
    """
    Policy-rule invariant across all three tiers (Growth, Balanced, Conservative) using
    the production cutoffs from reports/05_policy_thresholds.json:
      - Any PD >= pd_review_threshold must NEVER return APPROVE for any loan size $500–$40,000.
      - Any PD >= pd_decline_threshold must ALWAYS return DECLINE for any loan size $500–$40,000.
      - Low PD + large loan exceeding ECL decline cutoff must DECLINE via the ECL rule.
    """
    import json
    from pathlib import Path

    thresholds_path = Path(__file__).resolve().parent.parent / "reports" / "05_policy_thresholds.json"
    with open(thresholds_path, encoding="utf-8") as f:
        policy_json = json.load(f)

    lgd = float(policy_json["lgd"])
    tiers = policy_json["constrained_ecl_thresholds"]
    loan_sizes = [500.0, 1000.0, 2500.0, 5000.0, 10000.0, 20000.0, 30000.0, 40000.0]

    for tier_name in ("Growth", "Balanced", "Conservative"):
        tier_cfg = tiers[tier_name]
        pd_rev = float(tier_cfg["pd_review_threshold"])
        pd_dec = float(tier_cfg["pd_decline_threshold"])
        test_pds = [
            pd_rev,
            (pd_rev + pd_dec) / 2.0,
            pd_dec,
            0.55,
            0.85,
            1.00,
        ]
        for loan in loan_sizes:
            for pd_val in test_pds:
                ecl_val = pd_val * loan * lgd
                ecl_dec = float(tier_cfg["decline_threshold"])
                dec, trig = ExpectedLossEngine.diagnose_policy_trigger(pd_val, ecl_val, tier_cfg)
                assert dec != "APPROVE", (
                    f"{tier_name}: loan=${loan:.0f}, PD={pd_val:.4f} (>= {pd_rev:.4f}) returned APPROVE!"
                )
                if pd_val >= pd_dec:
                    assert dec == "DECLINE", (
                        f"{tier_name}: loan=${loan:.0f}, PD={pd_val:.4f} (>= {pd_dec:.4f}) expected DECLINE, got {dec}"
                    )
                    assert trig in ("PD", "BOTH"), (
                        f"{tier_name}: loan=${loan:.0f}, PD={pd_val:.4f} expected trigger PD/BOTH, got {trig}"
                    )
                elif ecl_val >= ecl_dec:
                    assert dec == "DECLINE", (
                        f"{tier_name}: loan=${loan:.0f}, PD={pd_val:.4f}, ECL=${ecl_val:.0f} expected DECLINE, got {dec}"
                    )
                    assert trig == "ECL", (
                        f"{tier_name}: PD in review band + ECL >= decline cutoff expected trigger ECL, got {trig}"
                    )
                else:
                    assert dec == "REVIEW"
                    assert trig in ("PD", "BOTH"), (
                        f"{tier_name}: loan=${loan:.0f}, PD={pd_val:.4f} expected trigger PD/BOTH, got {trig}"
                    )

        # Also verify an ECL-only decline (PD below PD review cutoff, large loan triggers ECL decline)
        safe_pd = max(0.05, pd_rev - 0.10)
        large_loan = (float(tier_cfg["decline_threshold"]) / (safe_pd * lgd)) + 1000.0
        dec_ecl, trig_ecl = ExpectedLossEngine.diagnose_policy_trigger(
            safe_pd, safe_pd * large_loan * lgd, tier_cfg
        )
        assert dec_ecl == "DECLINE"
        assert trig_ecl == "ECL"


def test_lgd_sensitivity_profit_optimal_pd_cutoff():
    tbl = ExpectedLossEngine.lgd_sensitivity_table([0.45, 0.60, 0.75, 0.90], lifetime_margin=0.20, baseline_lgd=0.60)
    assert len(tbl) == 4
    cutoffs = dict(zip(tbl["assumed_lgd_pct"], tbl["profit_optimal_pd_cutoff_pct"]))
    assert cutoffs[45.0] == pytest.approx(30.77, abs=0.02)
    assert cutoffs[60.0] == pytest.approx(25.00, abs=0.02)
    assert cutoffs[75.0] == pytest.approx(21.05, abs=0.02)
    assert cutoffs[90.0] == pytest.approx(18.18, abs=0.02)


def test_dti_999_sentinel_imputed_with_train_median():
    """Sentinel dti_n == 999 values must be treated as missing and imputed with the Train median (excluding 999)."""
    cfg = load_config()
    df = _make_synthetic_credit_df(300)
    df.loc[0, "dti_n"] = 999.0
    df.loc[250, "dti_n"] = 999.0
    clean = clean_raw_dataset(df, cfg)
    assert "addr_state" not in clean.columns
    assert "experience_c" not in clean.columns
    tr, _, te = chronological_oot_split(clean, cfg)
    prep = FeaturePreprocessor().fit(tr, cfg)
    tr_eng = prep.add_engineered_features(tr)
    te_eng = prep.add_engineered_features(te)
    assert (tr_eng["dti_n"] == 999.0).sum() == 0
    assert (te_eng["dti_n"] == 999.0).sum() == 0
    assert te_eng.loc[te_eng.index[-1], "dti_n"] < 100.0


def test_decision_reason_codes_min_shap_and_all_model_features_allowed():
    """
    Decision-aligned reason code unit tests:
      1. APPROVE returns zero adverse reasons.
      2. Weak noise reasons (< min_shap_log_odds=0.05) are NOT padded, while DECLINE/REVIEW
         always gets >= 1 reason (fallback to top positive SHAP if all PD drivers are < 0.05).
      3. ECL-only trigger includes ecl_exposure_limit and avoids duplicating raw loan_amnt.
      4. Every single remaining model feature can appear honestly as a reason (no hidden features).
    """
    cfg = load_config()
    rc_cfg = cfg["reason_codes"]
    model_feats = cfg["features"]["numeric"] + [f"{c}_enc" for c in cfg["features"]["categorical"]]
    clean_model_feats = [f.replace("_enc", "") for f in model_feats]

    # Case 1: APPROVE -> empty reasons
    res_apr = build_decision_reasons(np.full(len(model_feats), 0.30), model_feats, "APPROVE", "NONE", rc_cfg)
    assert res_apr["reasons"] == []

    # Case 2: Weak noise filtering (< 0.05 dropped when stronger factor exists)
    vals = np.array([-0.20, 0.35, 0.004, -0.10, 0.02, -0.05, 0.01, -0.03])
    res_pd = build_decision_reasons(vals, model_feats, "DECLINE", "PD", rc_cfg)
    assert len(res_pd["reasons"]) == 1
    assert res_pd["reasons"][0]["feature"] == "dti_n"
    assert res_pd["reasons"][0]["shap_log_odds"] >= 0.05

    # Case 3: PD-only decline where ALL positive SHAPs are < 0.05 -> fallback guarantees >= 1 reason
    weak_vals = np.array([0.03, 0.01, -0.05, 0.02, -0.01, 0.005, -0.02, 0.004])
    res_fb = build_decision_reasons(weak_vals, model_feats, "DECLINE", "PD", rc_cfg)
    assert len(res_fb["reasons"]) == 1
    assert res_fb["reasons"][0]["feature"] == "revenue"
    assert res_fb["reasons"][0]["shap_log_odds"] > 0

    # Case 4: ECL-only decline -> includes ecl_exposure_limit and drops weak purpose (+0.004)
    ecl_vals = np.array([-0.10, -0.05, 0.40, -0.20, 0.092, -0.02, -0.01, 0.004])
    res_ecl = build_decision_reasons(ecl_vals, model_feats, "DECLINE", "ECL", rc_cfg)
    r_feats = [r["feature"] for r in res_ecl["reasons"]]
    assert r_feats == ["ecl_exposure_limit", "loan_to_revenue"]

    # Case 5: Every single model feature can appear as a top reason (no hidden feature rule)
    for idx, expected_feat in enumerate(clean_model_feats):
        vec = np.full(len(model_feats), -0.10)
        vec[idx] = 0.50
        res_f = build_decision_reasons(vec, model_feats, "DECLINE", "PD", rc_cfg)
        assert len(res_f["reasons"]) == 1
        assert res_f["reasons"][0]["feature"] == expected_feat


def test_shared_model_scope_validation_and_override():
    """Shared scope checks reject out-of-scope inputs and escalate APPROVE -> REVIEW/SCOPE above 0.6x income."""
    cfg = load_config()
    scope_cfg = cfg["model_scope"]

    assert validate_application_scope(720, 60000, 10000, scope_cfg) is None
    assert "outside model scope" in validate_application_scope(300, 60000, 3000, scope_cfg).lower()
    assert "outside model scope" in validate_application_scope(720, 1, 10000, scope_cfg).lower()
    assert "outside model scope" in validate_application_scope(720, 60000, 499, scope_cfg).lower()
    assert "outside model scope" in validate_application_scope(720, 60000, 40001, scope_cfg).lower()
    assert "outside model scope" in validate_application_scope(float("nan"), 60000, 10000, scope_cfg).lower()
    assert "outside model scope" in validate_application_scope(720, float("inf"), 10000, scope_cfg).lower()
    assert "outside model scope" in validate_application_scope(720, 60000, float("nan"), scope_cfg).lower()

    # Loan > 0.6 * income converts APPROVE -> REVIEW with trigger SCOPE and reason
    d1, t1, r1 = apply_scope_override("APPROVE", "NONE", 18000, 10000, scope_cfg)
    assert (d1, t1) == ("REVIEW", "SCOPE")
    assert r1 is not None and r1["feature"] == "model_scope_loan_to_income"

    # REVIEW and DECLINE remain unchanged even when loan > 0.6 * income
    d2, t2, r2 = apply_scope_override("REVIEW", "PD", 18000, 10000, scope_cfg)
    assert (d2, t2, r2) == ("REVIEW", "PD", None)
    d3, t3, r3 = apply_scope_override("DECLINE", "ECL", 18000, 10000, scope_cfg)
    assert (d3, t3, r3) == ("DECLINE", "ECL", None)


def _assert_xgb_monotonicity_on_df(df: pd.DataFrame, tol: float = 1e-6) -> None:
    """
    Verify on the saved calibrated XGBoost model that improving any constrained numeric
    feature individually (income +10%, FICO +10, DTI -10%, loan -10%) NEVER increases
    predicted PD beyond floating-point tolerance.
    """
    import joblib
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    prep = FeaturePreprocessor.load(root / "models" / "feature_preprocessor.pkl")
    bundle = joblib.load(root / "models" / "xgboost_challenger_calibrated.pkl")
    model, calibrator = bundle["xgb_model"], bundle["calibrator"]

    def predict_cal(frame: pd.DataFrame) -> np.ndarray:
        raw = model.predict_proba(prep.transform_for_xgb(frame))[:, 1]
        return np.asarray(calibrator.predict(raw), dtype=float)

    base_pd = predict_cal(df)

    # 1. Income +10%
    df_inc = df.copy()
    df_inc["revenue"] = df_inc["revenue"] * 1.10
    assert (predict_cal(df_inc) <= base_pd + tol).all(), "Increasing income by 10% increased calibrated PD!"

    # 2. FICO +10
    df_fico = df.copy()
    df_fico["fico_n"] = (df_fico["fico_n"] + 10.0).clip(upper=850.0)
    assert (predict_cal(df_fico) <= base_pd + tol).all(), "Increasing FICO by 10 increased calibrated PD!"

    # 3. DTI -10%
    df_dti = df.copy()
    df_dti["dti_n"] = df_dti["dti_n"] * 0.90
    assert (predict_cal(df_dti) <= base_pd + tol).all(), "Reducing DTI by 10% increased calibrated PD!"

    # 4. Loan amount -10%
    df_loan = df.copy()
    df_loan["loan_amnt"] = df_loan["loan_amnt"] * 0.90
    assert (predict_cal(df_loan) <= base_pd + tol).all(), "Reducing loan amount by 10% increased calibrated PD!"


def test_saved_xgb_monotonicity_10k_synthetic():
    """Always-run monotonicity test on 10,000 synthetic in-scope loans against saved XGBoost model."""
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    prep = FeaturePreprocessor.load(root / "models" / "feature_preprocessor.pkl")
    rng = np.random.default_rng(123)
    n = 10_000
    df = pd.DataFrame(
        {
            "fico_n": rng.uniform(660.0, 840.0, size=n),
            "dti_n": rng.uniform(1.0, 45.0, size=n),
            "loan_amnt": rng.uniform(500.0, 40_000.0, size=n),
            "revenue": rng.uniform(10_000.0, 250_000.0, size=n),
            "home_ownership_n": rng.choice(prep.cat_vocab_["home_ownership_n"], size=n),
            "emp_length": rng.choice(prep.cat_vocab_["emp_length"], size=n),
            "purpose": rng.choice(prep.cat_vocab_["purpose"], size=n),
        }
    )
    _assert_xgb_monotonicity_on_df(df)


def test_saved_xgb_monotonicity_10k_real_oot_loans():
    """Monotonicity test on 10,000 real OOT loans (skipped cleanly when data/processed/test.csv is absent)."""
    from pathlib import Path

    test_csv = Path(__file__).resolve().parent.parent / "data" / "processed" / "test.csv"
    if not test_csv.exists():
        pytest.skip("data/processed/test.csv not found; run `python run_pipeline.py` to test on 10,000 real OOT loans.")
    df_real = pd.read_csv(test_csv, low_memory=False).sample(n=10_000, random_state=42).reset_index(drop=True)
    _assert_xgb_monotonicity_on_df(df_real)
