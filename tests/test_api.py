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

    # Low-risk applicant must score higher, have lower PD & ECL, and be approved
    assert 300 <= d_low["credit_score"] <= 900
    assert 300 <= d_high["credit_score"] <= 900
    assert d_low["credit_score"] > d_high["credit_score"]
    assert d_low["calibrated_xgb_pd"] < d_high["calibrated_xgb_pd"]
    assert d_low["expected_credit_loss_usd"] < d_high["expected_credit_loss_usd"]
    assert d_low["decision"] == "APPROVE"
    assert d_high["decision"] == "DECLINE"
    assert len(d_high["top_reason_codes"]) == 3


def test_small_high_pd_loan_and_reviewer_example_not_approved():
    """FIX 1 regression tests: small high-PD loans and the high-risk small_business example must not be approved."""
    # Exact high-risk example: FICO 662, DTI 39, income 15k, loan 10k, RENT, <1yr, small_business (~50% PD)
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
    assert body_ex["decision"] != "APPROVE"
    assert body_ex["decision"] == "DECLINE"

    # Small loan ($5,000, below the old $6,274 ECL-only loophole) with very high PD (~48%+):
    # ECL is well below the dollar review cutoff, yet the PD cap must prevent APPROVE.
    small_risky = dict(risky_example, loan_amnt=5000, revenue=10000)
    resp_sm = client.post("/score", json=small_risky)
    assert resp_sm.status_code == 200
    body_sm = resp_sm.json()
    assert body_sm["calibrated_xgb_pd"] >= body_sm["pd_review_threshold"]
    assert body_sm["expected_credit_loss_usd"] < body_sm["review_threshold_usd"]
    assert body_sm["decision"] != "APPROVE"
