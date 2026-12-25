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


def test_small_high_pd_loan_and_reviewer_example_not_approved():
    """FIX 1 regression tests: small high-PD loans and the high-risk small_business example must not be approved."""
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

    small_risky = dict(risky_example, loan_amnt=5000, revenue=10000)
    resp_sm = client.post("/score", json=small_risky)
    assert resp_sm.status_code == 200
    body_sm = resp_sm.json()
    assert body_sm["calibrated_xgb_pd"] >= body_sm["pd_review_threshold"]
    assert body_sm["expected_credit_loss_usd"] < body_sm["review_threshold_usd"]
    assert body_sm["decision"] != "APPROVE"


def test_ecl_only_decline_and_api_matches_script_07_exactly():
    """
    FIX 4 integration tests:
      1. An ECL-only decline (PD below PD review cutoff, ECL >= ECL decline cutoff) must include
         the loan size / exposure limit reason.
      2. The API and script 07's shared XGBoostReasonCodeExplainer must return identical reasons
         for the exact same applicant.
    """
    import pandas as pd
    from api.main import load_scoring_bundle

    # Large loan ($38,000) with moderate-risk profile -> PD ~24-30% (< 37.2% PD review), ECL > $4,457 -> ECL-only DECLINE
    ecl_only_payload = {
        "fico_n": 690,
        "dti_n": 22.0,
        "loan_amnt": 38000,
        "revenue": 120000,
        "home_ownership_n": "MORTGAGE",
        "emp_length": "10+ years",
        "purpose": "debt_consolidation",
        "addr_state": "CA",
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
    row["experience_c"] = prep.train_numeric_medians_.get("experience_c", 1.0)
    X_xgb = prep.transform_for_xgb(pd.DataFrame([row]))
    direct = bundle["xgb_explainer"].explain_single(X_xgb, body["decision"], body["decision_trigger"])

    api_pairs = [(r["feature"], r["shap_log_odds"], r["label"]) for r in body["top_reason_codes"]]
    direct_pairs = [(r["feature"], r["shap_log_odds"], r["label"]) for r in direct["reasons"]]
    assert api_pairs == direct_pairs
