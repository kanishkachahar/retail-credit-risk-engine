"""
Decision-Aligned Explainability & Adverse-Action Reason Codes.

1. Decision Reason Codes (`XGBoostReasonCodeExplainer` / `build_decision_reasons`):
   - Single shared function used by scripts/07, api/main.py, and app/app.py.
   - Uses XGBoost TreeSHAP values (raw XGBoost log-odds space, BEFORE Isotonic
     calibration) for PD-related factors so adverse reasons faithfully explain
     every feature in the model that made the decision (no hidden model features).
   - Records whether the PD cap, ECL cap, or BOTH triggered the decision:
       * If ECL (or BOTH) triggered -> includes the loan size / expected-loss
         exposure limit reason.
       * Shows ONLY factors that increased risk by at least `min_shap_log_odds`
         (default 0.05 log-odds), avoiding weak noise reasons.
       * Guarantees at least 1 reason for every DECLINE or REVIEW (if PD-only
         triggered and no single feature reaches min_shap_log_odds, falls back
         to the single largest positive-SHAP risk-increasing factor).
       * APPROVE returns NO adverse reasons ([]).

2. Scorecard-Only Explanation (`AdverseActionExplainer`):
   - Kept strictly for explaining the separate 300-900 LR Scorecard points table,
     NOT the XGBoost + ECL underwriting decision.
"""

from typing import Dict, List, Optional, Sequence
import numpy as np
import pandas as pd
import shap


def build_decision_reasons(
    shap_values_row: np.ndarray,
    feature_names: Sequence[str],
    decision: str,
    trigger: str,
    config: Optional[dict] = None,
) -> Dict[str, object]:
    """
    Single shared function converting one applicant's XGBoost TreeSHAP row + policy
    trigger into adverse-action reason codes.

    Every feature used by the XGBoost model can appear honestly as a reason (no
    feature suppression). `shap_values_row` is in raw XGBoost log-odds space
    (before Isotonic calibration).
    """
    cfg = config or {}
    top_n = int(cfg.get("top_n", 3))
    min_shap = float(cfg.get("min_shap_log_odds", 0.05))
    feature_labels: Dict[str, str] = cfg.get("feature_labels", {})
    exposure_code = str(cfg.get("exposure_reason_code", "ecl_exposure_limit"))
    exposure_label = str(
        cfg.get("exposure_reason_label", "Loan size / expected credit loss exceeds exposure limit")
    )

    clean_names = [f.replace("_enc", "") for f in feature_names]
    all_shap = [
        {
            "feature": name,
            "shap_log_odds": round(float(val), 4),
            "label": feature_labels.get(name, name),
        }
        for name, val in zip(clean_names, shap_values_row)
    ]

    # APPROVE returns no adverse reasons
    if decision == "APPROVE" or trigger == "NONE":
        return {
            "decision": str(decision),
            "trigger": str(trigger),
            "reasons": [],
            "all_shap_contributions": sorted(all_shap, key=lambda d: d["shap_log_odds"], reverse=True),
        }

    # Risk-increasing PD factors (SHAP > 0), sorted descending
    pos_drivers = [d for d in all_shap if d["shap_log_odds"] > 0.0]
    pos_drivers.sort(key=lambda d: d["shap_log_odds"], reverse=True)

    # Material PD drivers meeting minimum log-odds threshold (do not pad with weak noise)
    strong_drivers = [d for d in pos_drivers if d["shap_log_odds"] >= min_shap]

    reasons: List[Dict[str, object]] = []
    if trigger in ("ECL", "BOTH"):
        reasons.append(
            {
                "feature": exposure_code,
                "shap_log_odds": None,
                "label": exposure_label,
            }
        )
        # Avoid duplicating raw loan_amnt when exposure limit reason is already included
        pd_candidates = [d for d in strong_drivers if d["feature"] != "loan_amnt"]
        reasons.extend(pd_candidates[: max(0, top_n - 1)])
    else:
        # PD-only trigger: use material drivers (>= min_shap), but guarantee >= 1 reason
        if strong_drivers:
            reasons.extend(strong_drivers[:top_n])
        elif pos_drivers:
            reasons.append(pos_drivers[0])

    return {
        "decision": str(decision),
        "trigger": str(trigger),
        "reasons": reasons,
        "all_shap_contributions": sorted(all_shap, key=lambda d: d["shap_log_odds"], reverse=True),
    }


class XGBoostReasonCodeExplainer:
    """
    Shared TreeSHAP + Policy-Trigger Reason Code Engine for XGBoost + ECL decisions.
    Used identically across script 07, FastAPI /score, and Streamlit dashboard.
    """

    def __init__(self, xgb_model, feature_names: Sequence[str], config: Optional[dict] = None):
        self.xgb_model = xgb_model
        self.feature_names = list(feature_names)
        self.config = config or {}
        self.explainer = shap.TreeExplainer(xgb_model)

    def _compute_shap_matrix(self, X_xgb: pd.DataFrame) -> np.ndarray:
        vals = self.explainer.shap_values(X_xgb[self.feature_names])
        if isinstance(vals, list):
            vals = vals[1]
        arr = np.asarray(vals, dtype=float)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        return arr

    def explain_single(
        self,
        X_xgb_row: pd.DataFrame,
        decision: str,
        trigger: str,
    ) -> Dict[str, object]:
        """Explain one applicant using the shared build_decision_reasons function."""
        shap_mat = self._compute_shap_matrix(X_xgb_row.iloc[:1])
        return build_decision_reasons(
            shap_values_row=shap_mat[0],
            feature_names=self.feature_names,
            decision=decision,
            trigger=trigger,
            config=self.config,
        )

    def explain_batch(
        self,
        X_xgb: pd.DataFrame,
        decisions: np.ndarray,
        triggers: np.ndarray,
        only_adverse: bool = True,
    ) -> pd.DataFrame:
        """Batch decision reason-code extraction using the exact same shared logic."""
        dec_arr = np.asarray(decisions)
        trig_arr = np.asarray(triggers)
        top_n = int(self.config.get("top_n", 3))

        if only_adverse:
            mask = np.isin(dec_arr, ["DECLINE", "REVIEW"])
        else:
            mask = np.ones(len(dec_arr), dtype=bool)

        sub_pos = np.where(mask)[0]
        if len(sub_pos) == 0:
            return pd.DataFrame()

        shap_mat = self._compute_shap_matrix(X_xgb.iloc[sub_pos])
        rows = []
        for local_i, orig_i in enumerate(sub_pos):
            res = build_decision_reasons(
                shap_values_row=shap_mat[local_i],
                feature_names=self.feature_names,
                decision=str(dec_arr[orig_i]),
                trigger=str(trig_arr[orig_i]),
                config=self.config,
            )
            rec = {
                "row_index": int(X_xgb.index[orig_i]),
                "decision": res["decision"],
                "trigger": res["trigger"],
                "n_reasons": len(res["reasons"]),
            }
            for k in range(top_n):
                if k < len(res["reasons"]):
                    item = res["reasons"][k]
                    rec[f"reason_{k + 1}"] = item["feature"]
                    rec[f"reason_{k + 1}_shap"] = item["shap_log_odds"]
                    rec[f"reason_{k + 1}_text"] = item["label"]
                else:
                    rec[f"reason_{k + 1}"] = ""
                    rec[f"reason_{k + 1}_shap"] = np.nan
                    rec[f"reason_{k + 1}_text"] = ""
            rows.append(rec)

        return pd.DataFrame(rows)


class AdverseActionExplainer:
    """
    Scorecard-only linear WOE explainer for the 300-900 Logistic Regression Scorecard.
    Explains scorecard points ONLY — NOT the XGBoost + ECL underwriting decision.
    """

    def __init__(self, scorecard, config: Optional[dict] = None):
        self.scorecard = scorecard
        cfg = config or {}
        self.top_n = int(cfg.get("top_n", 3))
        self.feature_labels: Dict[str, str] = cfg.get("feature_labels", {})

    def compute_contributions(self, X_woe: pd.DataFrame) -> pd.DataFrame:
        """Vectorized per-feature risk contribution (beta_i * WOE_i) matrix."""
        coefs = self.scorecard.model_.coef_[0]
        feats = self.scorecard.feature_names_
        contrib_data = {}
        for woe_feat, coef in zip(feats, coefs):
            base = woe_feat.replace("_WOE", "")
            contrib_data[base] = X_woe[woe_feat].to_numpy(dtype=float) * float(coef)
        return pd.DataFrame(contrib_data, index=X_woe.index)

    def explain_batch(
        self,
        X_woe: pd.DataFrame,
        decisions: np.ndarray,
        only_adverse: bool = True,
    ) -> pd.DataFrame:
        """Scorecard-only batch WOE contribution summary."""
        contrib_df = self.compute_contributions(X_woe)
        base_feats = list(contrib_df.columns)
        dec_arr = np.asarray(decisions)

        if only_adverse:
            mask = np.isin(dec_arr, ["DECLINE", "REVIEW"])
        else:
            mask = np.ones(len(dec_arr), dtype=bool)

        sub_idx = np.where(mask)[0]
        mat = contrib_df.iloc[sub_idx].to_numpy(dtype=float)
        order = np.argsort(-mat, axis=1)[:, : self.top_n]

        rows = []
        for pos, orig_idx in enumerate(sub_idx):
            top_cols = [base_feats[j] for j in order[pos]]
            top_vals = [round(float(mat[pos, j]), 4) for j in order[pos]]
            rec = {
                "row_index": int(X_woe.index[orig_idx]),
                "decision": str(dec_arr[orig_idx]),
            }
            for k in range(self.top_n):
                feat_k = top_cols[k] if k < len(top_cols) else ""
                val_k = top_vals[k] if k < len(top_vals) else 0.0
                rec[f"reason_{k + 1}"] = feat_k
                rec[f"reason_{k + 1}_contrib"] = val_k
                rec[f"reason_{k + 1}_text"] = self.feature_labels.get(feat_k, feat_k)
            rows.append(rec)

        return pd.DataFrame(rows)

    def explain_single(self, x_woe_row: pd.Series, score: int, decision: str) -> Dict[str, object]:
        """Explain one applicant's LR Scorecard point contributions (scorecard-only)."""
        coefs = self.scorecard.model_.coef_[0]
        feats = self.scorecard.feature_names_
        items = []
        for woe_feat, coef in zip(feats, coefs):
            base = woe_feat.replace("_WOE", "")
            woe_val = float(x_woe_row[woe_feat])
            contrib = float(coef) * woe_val
            pts_delta = -self.scorecard.factor * contrib
            items.append(
                {
                    "feature": base,
                    "woe": round(woe_val, 4),
                    "risk_contribution": round(contrib, 4),
                    "score_points_impact": round(pts_delta, 1),
                    "label": self.feature_labels.get(base, base),
                }
            )
        items.sort(key=lambda d: d["risk_contribution"], reverse=True)
        return {
            "score": int(score),
            "decision": decision,
            "top_reasons": items[: self.top_n],
            "all_contributions": items,
        }
