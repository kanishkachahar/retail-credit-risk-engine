"""
Expected Credit Loss (ECL) & Constrained Decision Policy Engine.

Core formula:
    ECL = Calibrated PD * EAD (loan_amnt) * LGD (60%)

Supports:
- Validation-frozen thresholds for operational policies (Growth, Balanced, Conservative)
- 7-policy comparison (Approve-All, LR-Cutoff, XGB-Cutoff, Unconstrained Min-Cost EL,
  Growth 85/5/10, Balanced 80/5/15 Recommended, Conservative 75/10/15)
- Consistent expected & backtested actual cost/savings accounting
"""

from typing import Dict, Tuple
import numpy as np
import pandas as pd


RISK_BAND_BINS = [0.0, 0.10, 0.15, 0.25, 0.35, 1.01]
RISK_BAND_LABELS = [
    "Very Low (<10%)",
    "Low (10-15%)",
    "Medium (15-25%)",
    "High (25-35%)",
    "Very High (>35%)",
]


class ExpectedLossEngine:
    """Computes Expected Credit Loss and evaluates underwriting decision policies."""

    def __init__(self, config: dict):
        self.lgd = float(config.get("lgd", 0.60))
        self.review_cost = float(config.get("review_cost", 50.0))
        self.review_recovery_eff = float(config.get("review_recovery_eff", 0.70))
        self.decline_opp_cost = float(config.get("decline_opp_cost", 100.0))

    def compute_ecl(self, pd_vals: np.ndarray, ead_vals: np.ndarray) -> np.ndarray:
        """ECL = PD * EAD * LGD."""
        return np.asarray(pd_vals, dtype=float) * np.asarray(ead_vals, dtype=float) * self.lgd

    def compute_actual_loss(self, y_true: np.ndarray, ead_vals: np.ndarray) -> np.ndarray:
        """Observed historical credit loss = Default * EAD * LGD."""
        return np.asarray(y_true, dtype=float) * np.asarray(ead_vals, dtype=float) * self.lgd

    @staticmethod
    def fit_constrained_thresholds(
        ecl_val: np.ndarray,
        approve_pct: float = 0.80,
        review_pct: float = 0.05,
    ) -> Tuple[float, float]:
        """
        Derive frozen (review_threshold, decline_threshold) from Validation ECL distribution.
        Applications with ECL < review_threshold -> APPROVE
        Applications with review_threshold <= ECL < decline_threshold -> REVIEW
        Applications with ECL >= decline_threshold -> DECLINE
        """
        review_thresh = float(np.percentile(ecl_val, approve_pct * 100.0))
        decline_thresh = float(np.percentile(ecl_val, (approve_pct + review_pct) * 100.0))
        return round(review_thresh, 2), round(decline_thresh, 2)

    @staticmethod
    def apply_ecl_policy(
        ecl_arr: np.ndarray,
        review_thresh: float,
        decline_thresh: float,
    ) -> np.ndarray:
        """Apply frozen ECL thresholds to produce APPROVE / REVIEW / DECLINE decisions."""
        arr = np.asarray(ecl_arr, dtype=float)
        return np.where(
            arr >= decline_thresh,
            "DECLINE",
            np.where(arr >= review_thresh, "REVIEW", "APPROVE"),
        )

    def apply_unconstrained_min_cost(self, pd_arr: np.ndarray, ead_arr: np.ndarray) -> np.ndarray:
        """
        Unconstrained analytical minimum expected cost per applicant:
          cost(APPROVE) = ECL
          cost(REVIEW)  = (1 - review_recovery_eff) * ECL + review_cost
          cost(DECLINE) = (1 - PD) * decline_opp_cost
        Demonstrates why pure unconstrained optimization is operationally unviable
        (declines >90% of applicants when loan principal >> decline_opp_cost).
        """
        pd_v = np.asarray(pd_arr, dtype=float)
        ecl = self.compute_ecl(pd_v, ead_arr)
        c_apr = ecl
        c_rev = (1.0 - self.review_recovery_eff) * ecl + self.review_cost
        c_dec = (1.0 - pd_v) * self.decline_opp_cost
        costs = np.vstack([c_apr, c_rev, c_dec])
        choice = np.argmin(costs, axis=0)
        labels = np.array(["APPROVE", "REVIEW", "DECLINE"])
        return labels[choice]

    def risk_band_summary(
        self,
        pd_arr: np.ndarray,
        ead_arr: np.ndarray,
        y_true: np.ndarray,
    ) -> pd.DataFrame:
        """Aggregate volume, PD, actual default rate, and ECL across 5 PD risk bands."""
        ecl = self.compute_ecl(pd_arr, ead_arr)
        actl = self.compute_actual_loss(y_true, ead_arr)
        df = pd.DataFrame(
            {
                "pd": np.asarray(pd_arr, dtype=float),
                "ead": np.asarray(ead_arr, dtype=float),
                "ecl": ecl,
                "actual_loss": actl,
                "default": np.asarray(y_true, dtype=int),
            }
        )
        df["risk_band"] = pd.cut(df["pd"], bins=RISK_BAND_BINS, labels=RISK_BAND_LABELS, include_lowest=True)
        out = (
            df.groupby("risk_band", observed=True)
            .agg(
                n_loans=("pd", "count"),
                avg_pd=("pd", "mean"),
                actual_dr=("default", "mean"),
                avg_loan=("ead", "mean"),
                total_ecl=("ecl", "sum"),
                total_act_loss=("actual_loss", "sum"),
            )
            .reset_index()
        )
        out["share_pct"] = (out["n_loans"] / len(df) * 100.0).round(2)
        out["ecl_per_loan"] = (out["total_ecl"] / out["n_loans"]).round(2)
        out["avg_pd"] = (out["avg_pd"] * 100.0).round(2)
        out["actual_dr"] = (out["actual_dr"] * 100.0).round(2)
        out["avg_loan"] = out["avg_loan"].round(0)
        out["total_ecl"] = out["total_ecl"].round(0)
        out["total_act_loss"] = out["total_act_loss"].round(0)
        return out

    def evaluate_policy(
        self,
        policy_code: str,
        policy_name: str,
        decisions: np.ndarray,
        y_true: np.ndarray,
        ecl_arr: np.ndarray,
        actl_arr: np.ndarray,
    ) -> Dict[str, object]:
        """Compute complete operational and financial metrics for a single policy."""
        dec = np.asarray(decisions)
        y = np.asarray(y_true, dtype=int)
        ecl = np.asarray(ecl_arr, dtype=float)
        actl = np.asarray(actl_arr, dtype=float)
        n = len(dec)

        apr_m = dec == "APPROVE"
        rev_m = dec == "REVIEW"
        dec_m = dec == "DECLINE"

        n_apr, n_rev, n_dec = int(apr_m.sum()), int(rev_m.sum()), int(dec_m.sum())
        dr_apr = float(y[apr_m].mean() * 100.0) if n_apr > 0 else 0.0
        dr_rev = float(y[rev_m].mean() * 100.0) if n_rev > 0 else 0.0
        dr_dec = float(y[dec_m].mean() * 100.0) if n_dec > 0 else 0.0

        ecl_apr = float(ecl[apr_m].sum())
        ecl_rev = float(ecl[rev_m].sum())
        actl_apr = float(actl[apr_m].sum())
        actl_rev_net = float(actl[rev_m].sum()) * (1.0 - self.review_recovery_eff)

        good_declined = int((dec_m & (y == 0)).sum())
        rev_cost = n_rev * self.review_cost
        opp_cost = good_declined * self.decline_opp_cost

        # Expected cost includes full ECL on approved + unmitigated ECL on reviewed + admin/opp costs
        expected_cost = ecl_apr + ecl_rev * (1.0 - self.review_recovery_eff) + rev_cost + opp_cost
        actual_cost = actl_apr + actl_rev_net + rev_cost + opp_cost

        approve_all_ecl = float(ecl.sum())
        approve_all_actl = float(actl.sum())

        return {
            "policy_code": policy_code,
            "policy_name": policy_name,
            "n_total": n,
            "approve_pct": round(n_apr / n * 100.0, 2),
            "review_pct": round(n_rev / n * 100.0, 2),
            "decline_pct": round(n_dec / n * 100.0, 2),
            "approved_bad_rate_pct": round(dr_apr, 2),
            "review_bad_rate_pct": round(dr_rev, 2),
            "decline_bad_rate_pct": round(dr_dec, 2),
            "ecl_approved": round(ecl_apr, 0),
            "actual_loss_approved": round(actl_apr, 0),
            "review_admin_cost": round(rev_cost, 0),
            "decline_opp_cost": round(opp_cost, 0),
            "expected_total_cost": round(expected_cost, 0),
            "actual_total_cost": round(actual_cost, 0),
            "expected_savings": round(approve_all_ecl - expected_cost, 0),
            "actual_savings": round(approve_all_actl - actual_cost, 0),
            "exp_cost_per_loan": round(expected_cost / n, 2),
        }
