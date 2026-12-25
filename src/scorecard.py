"""
Logistic Regression Credit Risk Scorecard with CIBIL-style 300-900 PDO Scaling
and Independent Probability Calibration.

Upgrades over standard naive scorecards:
1. Fits unweighted Logistic Regression on WOE features so predicted probabilities
   reflect true portfolio default odds (instead of inflated 0.44+ balanced probs),
   AND optionally fits an Isotonic calibrator on the validation set to minimize
   Brier score and ECE.
2. Calibrates Points-to-Double-Odds (PDO) around the actual portfolio Good:Bad
   odds (~4:1) so CIBIL-style scores (300-900) populate all risk tiers cleanly
   with strictly monotonic default rates.
3. Exports a human-auditable Scorecard Points Table (exact integer points per
   feature bin + base points).
"""

from pathlib import Path
from typing import Dict, List, Optional, Union
import joblib
import numpy as np
import pandas as pd
from scipy.special import expit as sigmoid
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression


class CreditScorecard:
    """Interpretable WOE + Logistic Regression Credit Risk Scorecard."""

    def __init__(self, config: Optional[dict] = None):
        cfg = config or {}
        self.config = cfg
        self.min_score = int(cfg.get("min_score", 300))
        self.max_score = int(cfg.get("max_score", 900))
        self.pdo = float(cfg.get("pdo", 75.0))
        self.base_odds = float(cfg.get("base_odds", 4.0))
        self.base_score = float(cfg.get("base_score", 650.0))
        self.approve_threshold = int(cfg.get("approve_threshold", 675))
        self.review_threshold = int(cfg.get("review_threshold", 600))

        # Factor & Offset: Score = Offset + Factor * ln(Good / Bad)
        # Note: LR models log(Bad / Good) = log_odds_bad, so ln(Good / Bad) = -log_odds_bad
        self.factor = self.pdo / np.log(2.0)
        self.offset = self.base_score - self.factor * np.log(self.base_odds)

        self.model_: Optional[LogisticRegression] = None
        self.calibrator_: Optional[IsotonicRegression] = None
        self.feature_names_: List[str] = []
        self.is_fitted_: bool = False
        self.is_calibrated_: bool = False

    def fit(
        self,
        X_woe: pd.DataFrame,
        y: pd.Series,
        class_weight: Optional[str] = None,
        C: float = 1.0,
    ) -> "CreditScorecard":
        """Fit Logistic Regression on WOE-transformed training features."""
        self.feature_names_ = list(X_woe.columns)
        self.model_ = LogisticRegression(
            C=C,
            solver="lbfgs",
            max_iter=1000,
            class_weight=class_weight,
            random_state=42,
        )
        self.model_.fit(X_woe[self.feature_names_].values, np.asarray(y, dtype=int))
        self.is_fitted_ = True
        self.is_calibrated_ = False
        self.calibrator_ = None
        return self

    def calibrate(self, X_val_woe: pd.DataFrame, y_val: pd.Series) -> "CreditScorecard":
        """Fit Isotonic probability calibrator on validation split."""
        self._check_fitted()
        raw_val_pd = self.predict_raw_proba(X_val_woe)
        iso = IsotonicRegression(y_min=1e-4, y_max=1.0 - 1e-4, out_of_bounds="clip")
        iso.fit(raw_val_pd, np.asarray(y_val, dtype=int))
        self.calibrator_ = iso
        self.is_calibrated_ = True
        return self

    def predict_log_odds(self, X_woe: pd.DataFrame) -> np.ndarray:
        """Compute raw log-odds of default: intercept + X_woe @ beta."""
        self._check_fitted()
        X_arr = X_woe[self.feature_names_].values
        return (X_arr @ self.model_.coef_[0]) + float(self.model_.intercept_[0])

    def predict_raw_proba(self, X_woe: pd.DataFrame) -> np.ndarray:
        """Compute uncalibrated LR probability of default via stable sigmoid."""
        return sigmoid(self.predict_log_odds(X_woe))

    def predict_proba(self, X_woe: pd.DataFrame, calibrated: bool = True) -> np.ndarray:
        """Return calibrated PD if calibrator is fitted, else raw LR PD."""
        raw = self.predict_raw_proba(X_woe)
        if calibrated and self.is_calibrated_ and self.calibrator_ is not None:
            return self.calibrator_.predict(raw)
        return raw

    def predict_score(self, X_woe: pd.DataFrame) -> np.ndarray:
        """Map applicant WOE vector to CIBIL-style 300-900 credit score."""
        log_odds_bad = self.predict_log_odds(X_woe)
        raw_scores = self.offset + self.factor * (-log_odds_bad)
        return np.clip(np.rint(raw_scores), self.min_score, self.max_score).astype(int)

    def predict_decision(self, scores: np.ndarray) -> np.ndarray:
        """Assign APPROVE / REVIEW / DECLINE tiers based on scorecard cutoffs."""
        scores_arr = np.asarray(scores)
        return np.where(
            scores_arr >= self.approve_threshold,
            "APPROVE",
            np.where(scores_arr >= self.review_threshold, "REVIEW", "DECLINE"),
        )

    def get_coefficients(self) -> pd.DataFrame:
        """Return model coefficients and odds-ratio impact per feature."""
        self._check_fitted()
        coefs = self.model_.coef_[0]
        return (
            pd.DataFrame(
                {
                    "woe_feature": self.feature_names_,
                    "feature": [f.replace("_WOE", "") for f in self.feature_names_],
                    "coefficient": np.round(coefs, 4),
                    "abs_coef": np.round(np.abs(coefs), 4),
                }
            )
            .sort_values("coefficient", ascending=False)
            .reset_index(drop=True)
        )

    def get_scorecard_points_table(self, binner) -> pd.DataFrame:
        """
        Build the classic bank-auditable additive points table:
            Base Points = Offset - Factor * intercept
            Bin Points(i, b) = -Factor * beta_i * WOE(i, b)
        Summing Base Points + one bin point per feature reproduces predict_score().
        """
        self._check_fitted()
        intercept = float(self.model_.intercept_[0])
        base_points = self.offset - self.factor * intercept
        rows = [
            {
                "feature": "BASE_POINTS",
                "bin": "Intercept",
                "woe": 0.0,
                "coefficient": round(intercept, 4),
                "points": round(base_points, 2),
                "event_rate": np.nan,
                "n": np.nan,
            }
        ]
        for woe_feat, coef in zip(self.feature_names_, self.model_.coef_[0]):
            base_feat = woe_feat.replace("_WOE", "")
            stats = binner.get_bin_stats(base_feat)
            for _, r in stats.iterrows():
                pts = -self.factor * float(coef) * float(r["woe"])
                rows.append(
                    {
                        "feature": base_feat,
                        "bin": r["bin"],
                        "woe": round(float(r["woe"]), 4),
                        "coefficient": round(float(coef), 4),
                        "points": round(pts, 2),
                        "event_rate": round(float(r["event_rate"]) * 100, 2),
                        "n": int(r["n"]),
                    }
                )
        return pd.DataFrame(rows)

    @staticmethod
    def score_band_analysis(scores: np.ndarray, y: pd.Series) -> pd.DataFrame:
        """Compute borrower count, share, and default rate across standard CIBIL bands."""
        bins = [299, 500, 550, 600, 650, 700, 750, 800, 900]
        labels = [
            "300-500",
            "500-550",
            "550-600",
            "600-650",
            "650-700",
            "700-750",
            "750-800",
            "800-900",
        ]
        df = pd.DataFrame({"score": np.asarray(scores), "default": np.asarray(y, dtype=int)})
        df["score_band"] = pd.cut(df["score"], bins=bins, labels=labels, include_lowest=True)
        out = (
            df.groupby("score_band", observed=True)
            .agg(n_customers=("default", "count"), n_defaults=("default", "sum"))
            .reset_index()
        )
        out["share_pct"] = (out["n_customers"] / len(df) * 100).round(2)
        out["default_rate_pct"] = (out["n_defaults"] / out["n_customers"] * 100).round(2)
        return out

    def _check_fitted(self) -> None:
        if not self.is_fitted_ or self.model_ is None:
            raise RuntimeError("CreditScorecard must be fitted before inference.")

    def save(self, path: Union[str, Path]) -> None:
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: Union[str, Path]) -> "CreditScorecard":
        return joblib.load(path)
