"""Integration tests for the FastAPI real-time credit scoring microservice."""

from fastapi.testclient import TestClient

from api.main import app


client = TestClient(app)


def test_health_endpoint():
    import json
    from pathlib import Path

    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert "Balanced" in body["available_policies"]
    with open(Path(__file__).resolve().parent.parent / "reports/05_policy_thresholds.json") as f:
        expected_rec = json.load(f)["recommended_policy"]
    assert body["recommended_policy"] == expected_rec


def test_score_low_risk_and_high_risk_applicants():
    low_risk_payload = {
        "fico_n": 790,
        "dti_n": 8.5,
        "loan_amnt": 8000,
        "revenue": 140000,
        "home_ownership_n": "MORTGAGE",
        "emp_length": "10+ years",
        "purpose": "credit_card",
        "policy_tier": "Balanced",
    }
    high_risk_payload = {
        "fico_n": 665,
        "dti_n": 35.0,
        "loan_amnt": 35000,
        "revenue": 32000,
        "home_ownership_n": "RENT",
        "emp_length": "< 1 year",
        "purpose": "debt_consolidation",
        "policy_tier": "Balanced",
    }

    r_low = client.post("/score", json=low_risk_payload)
    r_high = client.post("/score", json=high_risk_payload)
    assert r_low.status_code == 200
    assert r_high.status_code == 200

    d_low = r_low.json()
    d_high = r_high.json()

    # Low-risk applicant must score higher, have lower PD & ECL, be approved, and have NO adverse reasons
    assert 300 <= d_low["credit_score"] <= 900
    assert 300 <= d_high["credit_score"] <= 900
    assert d_low["credit_score"] > d_high["credit_score"]
    assert d_low["calibrated_xgb_pd"] < d_high["calibrated_xgb_pd"]
    assert d_low["expected_credit_loss_usd"] < d_high["expected_credit_loss_usd"]
    assert d_low["decision"] == "APPROVE"
    assert d_low["decision_trigger"] == "NONE"
    assert d_low["top_reason_codes"] == []
    assert d_high["decision"] == "DECLINE"
    assert len(d_high["top_reason_codes"]) >= 1
    assert all(r["feature"] != "addr_state" for r in d_high["top_reason_codes"])
    assert all((r["shap_log_odds"] is None or r["shap_log_odds"] > 0) for r in d_high["top_reason_codes"])


def test_high_risk_small_business_declined_and_borderline_case_matches_cutoffs():
    """
    1. Clear-cut high-risk $10k/$15k small_business example (PD ~51%, well above decline cutoff)
       must DECLINE via the PD rule.
    2. Original $5k/$10k applicant is kept as a documented borderline champion-challenger case:
       after removing addr_state and scale_pos_weight, calibrated XGBoost PD sits around ~34.6%
       (just under Balanced's ~35.9% review cutoff, while the LR scorecard PD is ~53%, Score ~541).
       Because minor cross-machine retraining differences can nudge this borderline case across
       the review cutoff, we do NOT hard-code APPROVE or an exact PD; instead we verify across
       all three tiers that the API decision & trigger exactly match the cutoffs returned in the
       response.
    """
    from src.expected_loss import ExpectedLossEngine

    risky_example = {
        "fico_n": 662,
        "dti_n": 39.0,
        "loan_amnt": 10000,
        "revenue": 15000,
        "home_ownership_n": "RENT",
        "emp_length": "< 1 year",
        "purpose": "small_business",
        "policy_tier": "Balanced",
    }
    resp_ex = client.post("/score", json=risky_example)
    assert resp_ex.status_code == 200
    body_ex = resp_ex.json()
    assert body_ex["calibrated_xgb_pd"] >= 0.40
    assert body_ex["decision"] == "DECLINE"
    assert body_ex["decision_trigger"] == "PD"
    assert all((r["shap_log_odds"] is None or r["shap_log_odds"] > 0) for r in body_ex["top_reason_codes"])

    # Documented borderline case ($5,000 loan / $10,000 income): verify consistency across all 3 tiers
    for tier in ("Growth", "Balanced", "Conservative"):
        borderline = dict(risky_example, loan_amnt=5000, revenue=10000, policy_tier=tier)
        resp_bl = client.post("/score", json=borderline)
        assert resp_bl.status_code == 200
        body_bl = resp_bl.json()

        tier_cfg = {
            "review_threshold": body_bl["review_threshold_usd"],
            "decline_threshold": body_bl["decline_threshold_usd"],
            "pd_review_threshold": body_bl["pd_review_threshold"],
            "pd_decline_threshold": body_bl["pd_decline_threshold"],
        }
        expected_dec, expected_trig = ExpectedLossEngine.diagnose_policy_trigger(
            body_bl["calibrated_xgb_pd"],
            body_bl["expected_credit_loss_usd"],
            tier_cfg,
        )
        assert body_bl["decision"] == str(expected_dec)
        assert body_bl["decision_trigger"] == str(expected_trig)
        if body_bl["decision"] == "APPROVE":
            assert body_bl["top_reason_codes"] == []
        else:
            assert len(body_bl["top_reason_codes"]) >= 1
            assert all(
                (r["shap_log_odds"] is None or r["shap_log_odds"] > 0)
                for r in body_bl["top_reason_codes"]
            )


def test_ecl_only_decline_and_api_matches_script_07_exactly():
    """
    Decision-aligned explainability integration tests:
      1. An ECL-only decline (PD below PD review cutoff, ECL >= ECL decline cutoff) must include
         the loan size / exposure limit reason.
      2. The API and script 07's shared XGBoostReasonCodeExplainer must return identical reasons
         for the exact same applicant.
    """
    import pandas as pd
    from api.main import load_scoring_bundle

    # In-domain max loan ($40,000) with moderate-prime profile -> PD (~29%) safely below PD review cutoff,
    # ECL (~$6,969) well above ECL decline cutoff -> robust ECL-only DECLINE
    ecl_only_payload = {
        "fico_n": 700,
        "dti_n": 20.0,
        "loan_amnt": 40000,
        "revenue": 120000,
        "home_ownership_n": "MORTGAGE",
        "emp_length": "10+ years",
        "purpose": "debt_consolidation",
        "policy_tier": "Balanced",
    }
    resp = client.post("/score", json=ecl_only_payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body["decision"] == "DECLINE"
    assert body["decision_trigger"] == "ECL"
    assert body["top_reason_codes"][0]["feature"] == "ecl_exposure_limit"
    assert all((r["shap_log_odds"] is None or r["shap_log_odds"] > 0) for r in body["top_reason_codes"])

    # Verify API output matches calling the shared explainer directly (as script 07 does)
    bundle = load_scoring_bundle()
    prep = bundle["prep"]
    row = dict(ecl_only_payload)
    row.pop("policy_tier")
    X_xgb = prep.transform_for_xgb(pd.DataFrame([row]))
    direct = bundle["xgb_explainer"].explain_single(X_xgb, body["decision"], body["decision_trigger"])

    api_pairs = [(r["feature"], r["shap_log_odds"], r["label"]) for r in body["top_reason_codes"]]
    direct_pairs = [(r["feature"], r["shap_log_odds"], r["label"]) for r in direct["reasons"]]
    assert api_pairs == direct_pairs


def test_api_returns_422_for_unknown_categories_removed_fields_and_scope_limits():
    """Unknown categories, removed fields, and out-of-scope FICO/income/loan values must return HTTP 422."""
    valid_base = {
        "fico_n": 710,
        "dti_n": 18.0,
        "loan_amnt": 12000,
        "revenue": 75000,
        "home_ownership_n": "MORTGAGE",
        "emp_length": "10+ years",
        "purpose": "debt_consolidation",
        "policy_tier": "Balanced",
    }
    for bad_field, bad_val in [
        ("purpose", "banana"),
        ("home_ownership_n", "CASTLE"),
        ("emp_length", "99 years"),
        ("addr_state", "CA"),
        ("experience_c", 1.0),
        ("loan_amnt", 40001),
    ]:
        bad_payload = dict(valid_base)
        bad_payload[bad_field] = bad_val
        resp = client.post("/score", json=bad_payload)
        assert resp.status_code == 422, f"Expected 422 for {bad_field}={bad_val}, got {resp.status_code}"

    # Explicit model-scope checks: income=1, FICO=300, loan=499 must return 422 "outside model scope"
    for scope_payload in [
        dict(valid_base, revenue=1, loan_amnt=10000),
        dict(valid_base, fico_n=300, loan_amnt=3000),
        dict(valid_base, loan_amnt=499),
    ]:
        resp = client.post("/score", json=scope_payload)
        assert resp.status_code == 422, f"Expected 422 for {scope_payload}, got {resp.status_code}"
        assert "outside model scope" in resp.text.lower()


def test_api_scope_override_blocks_auto_approve_above_60pct_loan_to_income():
    """FICO 720 with loan $18,000 and income $10,000 (180% LTI > 60%) must NOT return APPROVE."""
    payload = {
        "fico_n": 720,
        "dti_n": 15.0,
        "loan_amnt": 18000,
        "revenue": 10000,
        "home_ownership_n": "MORTGAGE",
        "emp_length": "10+ years",
        "purpose": "debt_consolidation",
        "policy_tier": "Balanced",
    }
    resp = client.post("/score", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body["decision"] != "APPROVE"
    if body["decision_trigger"] == "SCOPE":
        assert body["decision"] == "REVIEW"
        assert len(body["top_reason_codes"]) == 1
        assert body["top_reason_codes"][0]["feature"] == "model_scope_loan_to_income"


def test_api_returns_422_for_nan_and_infinite_inputs():
    """NaN (FICO, income, DTI, loan) and Infinity (income) must return clean 422 without echoing NaN."""
    base = (
        '{"fico_n": 710, "dti_n": 18.0, "loan_amnt": 12000, "revenue": 75000, '
        '"home_ownership_n": "MORTGAGE", "emp_length": "10+ years", '
        '"purpose": "debt_consolidation", "policy_tier": "Balanced"}'
    )
    bad_payloads = [
        base.replace('"fico_n": 710', '"fico_n": NaN'),
        base.replace('"revenue": 75000', '"revenue": NaN'),
        base.replace('"dti_n": 18.0', '"dti_n": NaN'),
        base.replace('"loan_amnt": 12000', '"loan_amnt": NaN'),
        base.replace('"revenue": 75000', '"revenue": Infinity'),
    ]
    for raw_body in bad_payloads:
        resp = client.post("/score", content=raw_body, headers={"Content-Type": "application/json"})
        assert resp.status_code == 422, f"Expected 422 for {raw_body}, got {resp.status_code}"
        detail = resp.json()["detail"]
        assert len(detail) >= 1
        for item in detail:
            assert set(item.keys()) == {"type", "loc", "msg"}
