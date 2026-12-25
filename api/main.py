"""
Real-Time Credit Underwriting REST API (FastAPI).

Endpoints:
  GET  /health  — Liveness check & loaded policy tier metadata
  POST /score   — Instant applicant scoring returning:
                    * CIBIL-style credit score (300-900)
                    * Calibrated LR & XGBoost Probability of Default (PD)
                    * Expected Credit Loss (ECL = PD x EAD x LGD)
                    * Policy Decision (APPROVE / REVIEW / DECLINE) under selected tier
                    * Top-3 Linear WOE Adverse-Action Reason Codes

Run locally:
  .venv/bin/uvicorn api.main:app --reload --port 8000
"""

from functools import lru_cache
import json
import sys
from pathlib import Path
from typing import Dict, List, Literal, Optional

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.binning import WOEBinner
from src.config import load_config, resolve_path
from src.data_pipeline import FeaturePreprocessor
from src.expected_loss import ExpectedLossEngine
from src.explainability import AdverseActionExplainer
from src.scorecard import CreditScorecard

CFG = load_config()
MODELS_DIR = resolve_path(CFG["paths"]["models_dir"])
REPORTS_DIR = resolve_path(CFG["paths"]["reports_dir"])

app = FastAPI(
    title="Retail Credit Risk & Underwriting Decision API",
    description="Real-time credit scoring microservice powered by WOE/IV Logistic Scorecard + Calibrated XGBoost ECL Engine.",
    version=str(CFG["project"]["version"]),
)


class LoanApplication(BaseModel):
    fico_n: float = Field(..., ge=300, le=850, description="Applicant FICO bureau score")
    dti_n: float = Field(..., ge=0.0, le=100.0, description="Debt-to-income ratio (%)")
    loan_amnt: float = Field(..., gt=0.0, le=100_000.0, description="Requested loan amount ($)")
    revenue: float = Field(..., gt=0.0, description="Stated annual income / revenue ($)")
    home_ownership_n: str = Field(default="MORTGAGE", description="Housing status (MORTGAGE, RENT, OWN)")
    emp_length: str = Field(default="10+ years", description="Employment length")
    purpose: str = Field(default="debt_consolidation", description="Loan purpose")
    addr_state: Optional[str] = Field(default=None, description="Two-letter US state code")
    experience_c: Optional[float] = Field(default=None, description="Credit/employment experience indicator")
    policy_tier: Literal["Growth", "Balanced", "Conservative"] = Field(
        default="Balanced", description="Underwriting ECL policy tier"
    )


class ReasonCodeItem(BaseModel):
    feature: str
    score_points_impact: float
    label: str


class ScoreResponse(BaseModel):
    credit_score: int
    calibrated_xgb_pd: float
    calibrated_lr_pd: float
    expected_credit_loss_usd: float
    lgd: float
    policy_tier: str
    review_threshold_usd: float
    decline_threshold_usd: float
    pd_review_threshold: float
    pd_decline_threshold: float
    decision: Literal["APPROVE", "REVIEW", "DECLINE"]
    top_reason_codes: List[ReasonCodeItem]


@lru_cache(maxsize=1)
def load_scoring_bundle() -> Dict[str, object]:
    """Lazy-load trained models, preprocessor, and validation-frozen policy thresholds."""
    with open(REPORTS_DIR / "05_policy_thresholds.json", "r", encoding="utf-8") as f:
        thresholds = json.load(f)

    prep = FeaturePreprocessor.load(MODELS_DIR / "feature_preprocessor.pkl")
    binner = WOEBinner.load(MODELS_DIR / "woe_binner.pkl")
    scorecard = CreditScorecard.load(MODELS_DIR / "logistic_scorecard.pkl")
    xgb_bundle = joblib.load(MODELS_DIR / "xgboost_challenger_calibrated.pkl")
    explainer = AdverseActionExplainer(scorecard, CFG["reason_codes"])

    return {
        "prep": prep,
        "binner": binner,
        "scorecard": scorecard,
        "xgb_model": xgb_bundle["xgb_model"],
        "calibrator": xgb_bundle["calibrator"],
        "explainer": explainer,
        "thresholds": thresholds,
    }


@app.get("/health")
def health_check() -> Dict[str, object]:
    bundle = load_scoring_bundle()
    thresholds = bundle["thresholds"]
    tiers = list(thresholds["constrained_ecl_thresholds"].keys())
    rec_policy = thresholds.get("recommended_policy", CFG["expected_loss"]["recommended_policy"])
    return {
        "status": "ok",
        "service": CFG["project"]["repo_name"],
        "recommended_policy": rec_policy,
        "available_policies": tiers,
    }


@app.post("/score", response_model=ScoreResponse)
def score_application(payload: LoanApplication) -> ScoreResponse:
    try:
        bundle = load_scoring_bundle()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Scoring artifacts unavailable: {exc}") from exc

    prep: FeaturePreprocessor = bundle["prep"]
    binner: WOEBinner = bundle["binner"]
    scorecard: CreditScorecard = bundle["scorecard"]
    xgb_model = bundle["xgb_model"]
    calibrator = bundle["calibrator"]
    explainer: AdverseActionExplainer = bundle["explainer"]
    thresholds = bundle["thresholds"]

    row = {
        "fico_n": float(payload.fico_n),
        "dti_n": float(payload.dti_n),
        "loan_amnt": float(payload.loan_amnt),
        "revenue": float(payload.revenue),
        "experience_c": (
            float(payload.experience_c)
            if payload.experience_c is not None
            else prep.train_numeric_medians_.get("experience_c", 1.0)
        ),
        "home_ownership_n": payload.home_ownership_n,
        "emp_length": payload.emp_length,
        "purpose": payload.purpose,
        "addr_state": payload.addr_state or prep.cat_modes_.get("addr_state", "CA"),
    }
    raw_df = pd.DataFrame([row])
    eng_df = prep.add_engineered_features(raw_df)
    X_xgb = prep.transform_for_xgb(raw_df)
    X_woe = binner.transform(eng_df[prep.numeric_cols + prep.categorical_cols])

    raw_xgb_pd = float(xgb_model.predict_proba(X_xgb)[0, 1])
    cal_xgb_pd = float(calibrator.predict([raw_xgb_pd])[0])
    cal_lr_pd = float(scorecard.predict_proba(X_woe, calibrated=True)[0])
    credit_score = int(scorecard.predict_score(X_woe)[0])

    lgd = float(thresholds["lgd"])
    ecl_usd = round(cal_xgb_pd * float(payload.loan_amnt) * lgd, 2)
    tier_cfg = thresholds["constrained_ecl_thresholds"][payload.policy_tier]
    rev_t = float(tier_cfg["review_threshold"])
    dec_t = float(tier_cfg["decline_threshold"])
    pd_rev_t = float(tier_cfg["pd_review_threshold"])
    pd_dec_t = float(tier_cfg["pd_decline_threshold"])
    decision = str(ExpectedLossEngine.apply_tier_policy([cal_xgb_pd], [ecl_usd], tier_cfg)[0])

    exp = explainer.explain_single(X_woe.iloc[0], credit_score, decision)
    reasons = [
        ReasonCodeItem(
            feature=r["feature"],
            score_points_impact=float(r["score_points_impact"]),
            label=r["label"],
        )
        for r in exp["top_reasons"]
    ]

    return ScoreResponse(
        credit_score=credit_score,
        calibrated_xgb_pd=round(cal_xgb_pd, 4),
        calibrated_lr_pd=round(cal_lr_pd, 4),
        expected_credit_loss_usd=ecl_usd,
        lgd=lgd,
        policy_tier=payload.policy_tier,
        review_threshold_usd=rev_t,
        decline_threshold_usd=dec_t,
        pd_review_threshold=pd_rev_t,
        pd_decline_threshold=pd_dec_t,
        decision=decision,
        top_reason_codes=reasons,
    )
