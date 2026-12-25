"""Integration tests for the FastAPI real-time credit scoring microservice."""

from fastapi.testclient import TestClient

from api.main import app


client = TestClient(app)


def test_health_endpoint():
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert "Balanced" in body["available_policies"]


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
