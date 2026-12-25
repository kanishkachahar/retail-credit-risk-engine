"""
Real-Time Credit Underwriting REST API (FastAPI).

Endpoints:
  GET  /health  — Liveness check & Validation-selected policy tier metadata
  POST /score   — Instant applicant scoring returning:
                    * CIBIL-style credit score (300-900)
                    * Calibrated LR & XGBoost Probability of Default (PD)
                    * Expected Credit Loss (ECL = PD x EAD x LGD)
                    * Policy Decision (APPROVE / REVIEW / DECLINE) & Trigger (NONE / PD / ECL / BOTH)
                    * Decision-aligned TreeSHAP + Exposure-Limit Reason Codes

Input validation rejects unknown categorical values (home_ownership_n, emp_length, purpose)
with HTTP 422 Unprocessable Entity. `addr_state` and `experience_c` are excluded from the model.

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
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.binning import WOEBinner
from src.config import load_config, resolve_path
from src.data_pipeline import FeaturePreprocessor
from src.expected_loss import (
    ExpectedLossEngine,
    apply_scope_override,
    validate_application_scope,
)
from src.explainability import XGBoostReasonCodeExplainer
from src.scorecard import CreditScorecard

CFG = load_config()
MODELS_DIR = resolve_path(CFG["paths"]["models_dir"])
REPORTS_DIR = resolve_path(CFG["paths"]["reports_dir"])

app = FastAPI(
    title="Retail Credit Risk & Underwriting Decision API",
    description="Real-time credit scoring microservice powered by WOE/IV Logistic Scorecard + Calibrated XGBoost ECL Engine.",
    version=str(CFG["project"]["version"]),
)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    """Return sanitized 422 errors (type, loc, msg only) so NaN/Inf inputs are never echoed into JSON."""
    sanitized = [
        {
            "type": err.get("type"),
            "loc": list(err.get("loc", [])),
            "msg": err.get("msg"),
        }
        for err in exc.errors()
    ]
    return JSONResponse(status_code=422, content={"detail": sanitized})


@lru_cache(maxsize=1)
def load_scoring_bundle() -> Dict[str, object]:
    """Lazy-load trained models, preprocessor, and validation-frozen policy thresholds."""
    with open(REPORTS_DIR / "05_policy_thresholds.json", "r", encoding="utf-8") as f:
        thresholds = json.load(f)

    prep = FeaturePreprocessor.load(MODELS_DIR / "feature_preprocessor.pkl")
    binner = WOEBinner.load(MODELS_DIR / "woe_binner.pkl")
    scorecard = CreditScorecard.load(MODELS_DIR / "logistic_scorecard.pkl")
    xgb_bundle = joblib.load(MODELS_DIR / "xgboost_challenger_calibrated.pkl")
    xgb_explainer = XGBoostReasonCodeExplainer(
        xgb_bundle["xgb_model"],
        xgb_bundle["feature_names"],
        CFG["reason_codes"],
    )

    return {
        "prep": prep,
        "binner": binner,
        "scorecard": scorecard,
        "xgb_model": xgb_bundle["xgb_model"],
        "calibrator": xgb_bundle["calibrator"],
        "xgb_explainer": xgb_explainer,
        "thresholds": thresholds,
    }


def _validate_category(field_name: str, value: str) -> str:
    prep: FeaturePreprocessor = load_scoring_bundle()["prep"]
    allowed = prep.cat_vocab_.get(field_name, [])
    if allowed and value not in allowed:
        raise ValueError(f"Unknown {field_name}='{value}'. Allowed values: {allowed}")
    return value


class LoanApplication(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    fico_n: float = Field(..., description="Applicant FICO bureau score (model scope: 660–850)")
    dti_n: float = Field(..., ge=0.0, le=100.0, description="Debt-to-income ratio (%)")
    loan_amnt: float = Field(..., description="Requested loan amount ($; model scope: $500–$40,000)")
    revenue: float = Field(..., description="Stated annual income / revenue ($; model scope: >= $10,000)")
    home_ownership_n: str = Field(default="MORTGAGE", description="Housing status")
    emp_length: str = Field(default="10+ years", description="Employment length")
    purpose: str = Field(default="debt_consolidation", description="Loan purpose")
    policy_tier: Literal["Growth", "Balanced", "Conservative"] = Field(
        default="Balanced", description="Underwriting ECL + PD policy tier"
    )

    @model_validator(mode="after")
    def check_model_scope(self) -> "LoanApplication":
        scope_err = validate_application_scope(
            self.fico_n, self.revenue, self.loan_amnt, CFG.get("model_scope", {})
        )
        if scope_err:
            raise ValueError(scope_err)
        return self

    @field_validator("home_ownership_n")
    @classmethod
    def check_home_ownership(cls, v: str) -> str:
        return _validate_category("home_ownership_n", v)

    @field_validator("emp_length")
    @classmethod
    def check_emp_length(cls, v: str) -> str:
        return _validate_category("emp_length", v)

    @field_validator("purpose")
    @classmethod
    def check_purpose(cls, v: str) -> str:
        return _validate_category("purpose", v)


class ReasonCodeItem(BaseModel):
    feature: str
    shap_log_odds: Optional[float] = Field(
        default=None,
        description="Raw XGBoost log-odds TreeSHAP contribution (before Isotonic calibration); null for ECL exposure rule",
    )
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
    decision_trigger: Literal["NONE", "PD", "ECL", "BOTH", "SCOPE"]
    top_reason_codes: List[ReasonCodeItem]
    explanation_note: str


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
    xgb_explainer: XGBoostReasonCodeExplainer = bundle["xgb_explainer"]
    thresholds = bundle["thresholds"]

    row = {
        "fico_n": float(payload.fico_n),
        "dti_n": float(payload.dti_n),
        "loan_amnt": float(payload.loan_amnt),
        "revenue": float(payload.revenue),
        "home_ownership_n": payload.home_ownership_n,
        "emp_length": payload.emp_length,
        "purpose": payload.purpose,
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

    decs, trigs = ExpectedLossEngine.diagnose_policy_trigger([cal_xgb_pd], [ecl_usd], tier_cfg)
    decision = str(decs[0])
    trigger = str(trigs[0])

    decision, trigger, scope_reason = apply_scope_override(
        decision, trigger, float(payload.loan_amnt), float(payload.revenue), CFG.get("model_scope", {})
    )

    if scope_reason is not None:
        reasons = [ReasonCodeItem(**scope_reason)]
    else:
        exp = xgb_explainer.explain_single(X_xgb, decision, trigger)
        reasons = [
            ReasonCodeItem(
                feature=r["feature"],
                shap_log_odds=r["shap_log_odds"],
                label=r["label"],
            )
            for r in exp["reasons"]
        ]

    min_shap = float(CFG["reason_codes"].get("min_shap_log_odds", 0.05))
    return ScoreResponse(
        credit_score=credit_score,
        calibrated_xgb_pd=cal_xgb_pd,
        calibrated_lr_pd=round(cal_lr_pd, 4),
        expected_credit_loss_usd=ecl_usd,
        lgd=lgd,
        policy_tier=payload.policy_tier,
        review_threshold_usd=rev_t,
        decline_threshold_usd=dec_t,
        pd_review_threshold=pd_rev_t,
        pd_decline_threshold=pd_dec_t,
        decision=decision,
        decision_trigger=trigger,
        top_reason_codes=reasons,
        explanation_note=(
            f"PD-related reason codes use XGBoost TreeSHAP in raw log-odds space (before Isotonic calibration) "
            f"with minimum effect >= {min_shap:.2f} log-odds; ECL triggers append the exposure-limit reason. "
            f"APPROVE returns no adverse reasons."
        ),
    )
