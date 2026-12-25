"""
Intrinsic Scorecard Explainability & Adverse-Action-Style Reason Codes.

For every DECLINE or REVIEW applicant, computes exact linear WOE contributions:
    risk_contribution(i) = beta_i * WOE_i(x_i)
    point_impact(i)      = -Factor * beta_i * WOE_i(x_i)

Features with the largest positive contribution to default log-odds (equivalently
the largest negative scorecard point impact) are surfaced as the top-N adverse
reason codes with plain-English risk explanations.
"""

from typing import Dict, List, Optional
import numpy as np
import pandas as pd


class AdverseActionExplainer:
    """Generates auditable reason codes from a fitted CreditScorecard."""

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
        """
        Vectorized batch reason-code extraction.
        Returns top-N adverse features and plain-English labels per application.
        """
        contrib_df = self.compute_contributions(X_woe)
        base_feats = list(contrib_df.columns)
        dec_arr = np.asarray(decisions)

        if only_adverse:
            mask = np.isin(dec_arr, ["DECLINE", "REVIEW"])
        else:
            mask = np.ones(len(dec_arr), dtype=bool)

        sub_idx = np.where(mask)[0]
        mat = contrib_df.iloc[sub_idx].to_numpy(dtype=float)
        # Sort columns descending by risk contribution (highest positive risk first)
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
        """Explain one individual applicant (used in interactive Streamlit What-If Scorer)."""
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
