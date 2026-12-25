"""Unit tests for core Credit Risk Scorecard modules."""

import numpy as np
import pandas as pd
import pytest

from src.binning import WOEBinner
from src.config import load_config
from src.data_pipeline import FeaturePreprocessor, chronological_oot_split, clean_raw_dataset
from src.evaluation import ece_score, gini_coefficient, ks_statistic
from src.expected_loss import ExpectedLossEngine
from src.explainability import AdverseActionExplainer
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
    stats = engine.evaluate_policy("Balanced", "Test Balanced", decs, y, ecls, engine.compute_actual_loss(y, eads))
    assert stats["approve_pct"] + stats["review_pct"] + stats["decline_pct"] == pytest.approx(100.0, abs=0.1)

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
