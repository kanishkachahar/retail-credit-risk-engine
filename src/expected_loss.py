"""
Expected Credit Loss (ECL) & Constrained Decision Policy Engine.

Core formula:
    ECL = Calibrated PD * EAD (loan_amnt) * LGD (60%)

Supports:
- Validation-frozen 2D (PD + ECL) thresholds for operational tiers (Growth, Balanced, Conservative)
- 7-policy comparison (Approve-All, LR-Cutoff, XGB-Cutoff, Unconstrained Min-Cost EL,
  Growth, Balanced, Conservative)
- Ex-ante expected vs. ex-post backtested cost/savings accounting with margin sensitivity & break-even analysis
"""

import math
from typing import Dict, Optional, Tuple
import numpy as np
import pandas as pd


def validate_application_scope(
    fico_n: float,
    revenue: float,
    loan_amnt: float,
    scope_cfg: dict,
) -> Optional[str]:
    """
    Shared model-scope check used by both the FastAPI microservice and Streamlit dashboard.
    Rejects non-finite values (NaN / Inf) and values outside supported training bounds,
    returning an error string containing 'outside model scope', or None if valid.
    """
    min_fico = float(scope_cfg.get("min_fico", 660.0))
    max_fico = float(scope_cfg.get("max_fico", 850.0))
    min_rev = float(scope_cfg.get("min_revenue", 10_000.0))
    min_loan = float(scope_cfg.get("min_loan_amnt", 500.0))
    max_loan = float(scope_cfg.get("max_loan_amnt", 40_000.0))

    issues = []
    if not math.isfinite(fico_n):
        issues.append("fico_n must be a finite number")
    elif fico_n < min_fico or fico_n > max_fico:
        issues.append(f"fico_n={fico_n:g} (supported {min_fico:g}–{max_fico:g})")

    if not math.isfinite(revenue):
        issues.append("revenue must be a finite number")
    elif revenue < min_rev:
        issues.append(f"revenue=${revenue:,.0f} (minimum ${min_rev:,.0f})")

    if not math.isfinite(loan_amnt):
        issues.append("loan_amnt must be a finite number")
    elif loan_amnt < min_loan or loan_amnt > max_loan:
        issues.append(f"loan_amnt=${loan_amnt:,.0f} (supported ${min_loan:,.0f}–${max_loan:,.0f})")

    if issues:
        return "Application is outside model scope: " + "; ".join(issues)
    return None


def apply_scope_override(
    decision: str,
    trigger: str,
    loan_amnt: float,
    revenue: float,
    scope_cfg: dict,
) -> Tuple[str, str, Optional[Dict[str, object]]]:
    """
    Shared affordability scope guardrail used by both the FastAPI microservice and dashboard.
    When loan_amnt > max_auto_approve_loan_to_income * revenue (default 0.60):
      - Converts APPROVE -> REVIEW with trigger='SCOPE' and a clear reason dict.
      - Leaves REVIEW and DECLINE unchanged.
    """
    max_lti = float(scope_cfg.get("max_auto_approve_loan_to_income", 0.60))
    if decision == "APPROVE" and revenue > 0 and (float(loan_amnt) / float(revenue)) > max_lti:
        reason = {
            "feature": str(scope_cfg.get("scope_reason_code", "model_scope_loan_to_income")),
            "shap_log_odds": None,
            "label": str(
                scope_cfg.get(
                    "scope_reason_label",
                    f"Requested loan exceeds {int(round(max_lti * 100))}% of stated annual income (manual review required)",
                )
            ),
        }
        return "REVIEW", "SCOPE", reason
    return decision, trigger, None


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
        self.review_recovery_eff = float(config.get("review_recovery_eff", 0.0))
        # Assumed lifetime net margin as a fraction of loan principal on repaid loans
        # (dataset has no int_rate or term, so this is explicitly parameterized in config.yaml)
        self.assumed_lifetime_margin = float(config.get("assumed_lifetime_margin", 0.20))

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
        """
        review_thresh = float(np.percentile(ecl_val, approve_pct * 100.0))
        decline_thresh = float(np.percentile(ecl_val, (approve_pct + review_pct) * 100.0))
        return round(review_thresh, 2), round(decline_thresh, 2)

    @staticmethod
    def fit_tier_thresholds(
        pd_val: np.ndarray,
        ecl_val: np.ndarray,
        tier_spec: dict,
    ) -> Dict[str, float]:
        """
        Fit frozen 2D (ECL + PD) thresholds strictly on Validation split.
        """
        ecl_a = float(tier_spec["ecl_approve_pct"])
        ecl_r = float(tier_spec["ecl_review_pct"])
        pd_a = float(tier_spec["pd_approve_pct"])
        pd_r = float(tier_spec["pd_review_pct"])

        ecl_rev = round(float(np.percentile(ecl_val, ecl_a * 100.0)), 2)
        ecl_dec = round(float(np.percentile(ecl_val, (ecl_a + ecl_r) * 100.0)), 2)
        # Preserve exact float precision so Isotonic plateau values match >= comparisons cleanly
        pd_rev = float(np.percentile(pd_val, pd_a * 100.0))
        pd_dec = float(np.percentile(pd_val, (pd_a + pd_r) * 100.0))

        return {
            "review_threshold": ecl_rev,
            "decline_threshold": ecl_dec,
            "pd_review_threshold": pd_rev,
            "pd_decline_threshold": pd_dec,
            "ecl_approve_quantile": ecl_a,
            "ecl_decline_quantile": round(ecl_a + ecl_r, 4),
            "pd_approve_quantile": pd_a,
            "pd_decline_quantile": round(pd_a + pd_r, 4),
        }

    @staticmethod
    def apply_underwriting_policy(
        pd_arr: np.ndarray,
        ecl_arr: np.ndarray,
        ecl_review_thresh: float,
        ecl_decline_thresh: float,
        pd_review_thresh: float,
        pd_decline_thresh: float,
    ) -> np.ndarray:
        """
        Single shared underwriting decision function (stricter of PD rule and ECL rule):
          - DECLINE if (PD >= pd_decline_thresh) or (ECL >= ecl_decline_thresh)
          - REVIEW  else if (PD >= pd_review_thresh) or (ECL >= ecl_review_thresh)
          - APPROVE otherwise
        """
        pd_v = np.asarray(pd_arr, dtype=float)
        ecl_v = np.asarray(ecl_arr, dtype=float)
        is_decline = (pd_v >= pd_decline_thresh) | (ecl_v >= ecl_decline_thresh)
        is_review = (~is_decline) & ((pd_v >= pd_review_thresh) | (ecl_v >= ecl_review_thresh))
        return np.where(is_decline, "DECLINE", np.where(is_review, "REVIEW", "APPROVE"))

    @staticmethod
    def diagnose_policy_trigger(
        pd_arr: np.ndarray,
        ecl_arr: np.ndarray,
        tier_thresholds: dict,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Single shared underwriting decision + trigger rule (stricter of PD rule and ECL rule).
        Returns (decisions, triggers):
          - decision in {"APPROVE", "REVIEW", "DECLINE"}
          - trigger  in {"NONE", "PD", "ECL", "BOTH"} indicating which rule(s) triggered
            the final decision tier.
        """
        pd_v = np.asarray(pd_arr, dtype=float)
        ecl_v = np.asarray(ecl_arr, dtype=float)
        ecl_rev = float(tier_thresholds["review_threshold"])
        ecl_dec = float(tier_thresholds["decline_threshold"])
        pd_rev = float(tier_thresholds["pd_review_threshold"])
        pd_dec = float(tier_thresholds["pd_decline_threshold"])

        pd_is_dec = pd_v >= pd_dec
        ecl_is_dec = ecl_v >= ecl_dec
        is_dec = pd_is_dec | ecl_is_dec

        pd_is_rev = (~is_dec) & (pd_v >= pd_rev)
        ecl_is_rev = (~is_dec) & (ecl_v >= ecl_rev)
        is_rev = pd_is_rev | ecl_is_rev

        decisions = np.where(is_dec, "DECLINE", np.where(is_rev, "REVIEW", "APPROVE"))
        triggers = np.where(
            is_dec,
            np.where(pd_is_dec & ecl_is_dec, "BOTH", np.where(pd_is_dec, "PD", "ECL")),
            np.where(
                is_rev,
                np.where(pd_is_rev & ecl_is_rev, "BOTH", np.where(pd_is_rev, "PD", "ECL")),
                "NONE",
            ),
        )
        return decisions, triggers

    @classmethod
    def apply_tier_policy(
        cls,
        pd_arr: np.ndarray,
        ecl_arr: np.ndarray,
        tier_thresholds: dict,
    ) -> np.ndarray:
        """Apply a tier threshold dict using the single shared 2D PD+ECL policy function."""
        decisions, _ = cls.diagnose_policy_trigger(pd_arr, ecl_arr, tier_thresholds)
        return decisions

    @staticmethod
    def apply_ecl_policy(
        ecl_arr: np.ndarray,
        review_thresh: float,
        decline_thresh: float,
    ) -> np.ndarray:
        """Legacy ECL-only helper kept only for unit comparisons; production uses apply_underwriting_policy."""
        arr = np.asarray(ecl_arr, dtype=float)
        return np.where(
            arr >= decline_thresh,
            "DECLINE",
            np.where(arr >= review_thresh, "REVIEW", "APPROVE"),
        )

    def apply_unconstrained_min_cost(
        self,
        pd_arr: np.ndarray,
        ead_arr: np.ndarray,
        lifetime_margin: float = None,
    ) -> np.ndarray:
        """
        Unconstrained analytical minimum expected cost per applicant:
          cost(APPROVE) = PD * EAD * LGD
          cost(DECLINE) = (1 - PD) * EAD * lifetime_margin
        If review_recovery_eff > 0, also evaluates REVIEW = (1 - eff) * ECL + review_cost.
        With review_recovery_eff = 0, declines iff PD >= margin / (margin + LGD).
        """
        margin = self.assumed_lifetime_margin if lifetime_margin is None else float(lifetime_margin)
        pd_v = np.asarray(pd_arr, dtype=float)
        ead_v = np.asarray(ead_arr, dtype=float)
        ecl = self.compute_ecl(pd_v, ead_v)
        c_apr = ecl
        c_dec = (1.0 - pd_v) * ead_v * margin
        if self.review_recovery_eff > 0.0:
            c_rev = (1.0 - self.review_recovery_eff) * ecl + self.review_cost
            costs = np.vstack([c_apr, c_rev, c_dec])
            labels = np.array(["APPROVE", "REVIEW", "DECLINE"])
            return labels[np.argmin(costs, axis=0)]
        return np.where(c_dec < c_apr, "DECLINE", "APPROVE")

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

    def compute_break_even_margins(
        self,
        decisions: np.ndarray,
        pd_arr: np.ndarray,
        ead_arr: np.ndarray,
        y_true: np.ndarray,
        ecl_arr: np.ndarray,
        actl_arr: np.ndarray,
    ) -> Tuple[float, float]:
        """
        Compute exact lifetime margin (%) at which policy savings vs Approve-All equal $0:
          - expected_breakeven_pct: purely ex-ante (using calibrated PD)
          - actual_breakeven_pct:   ex-post backtest (using realized Default outcomes)
        Returns (nan, nan) if the policy declines zero loans (e.g. Approve-All).
        """
        dec = np.asarray(decisions)
        pd_v = np.asarray(pd_arr, dtype=float)
        ead_v = np.asarray(ead_arr, dtype=float)
        y = np.asarray(y_true, dtype=int)
        ecl = np.asarray(ecl_arr, dtype=float)
        actl = np.asarray(actl_arr, dtype=float)

        rev_m = dec == "REVIEW"
        dec_m = dec == "DECLINE"
        rev_cost = int(rev_m.sum()) * self.review_cost

        denom_exp = float(((1.0 - pd_v[dec_m]) * ead_v[dec_m]).sum())
        denom_act = float(((1.0 - y[dec_m]) * ead_v[dec_m]).sum())

        num_exp = float(ecl[dec_m].sum() + self.review_recovery_eff * ecl[rev_m].sum() - rev_cost)
        num_act = float(actl[dec_m].sum() + self.review_recovery_eff * actl[rev_m].sum() - rev_cost)

        be_exp = round(num_exp / denom_exp * 100.0, 2) if denom_exp > 0 else float("nan")
        be_act = round(num_act / denom_act * 100.0, 2) if denom_act > 0 else float("nan")
        return be_exp, be_act

    def evaluate_policy(
        self,
        policy_code: str,
        policy_name: str,
        decisions: np.ndarray,
        y_true: np.ndarray,
        pd_arr: np.ndarray,
        ead_arr: np.ndarray,
        ecl_arr: np.ndarray,
        actl_arr: np.ndarray,
        lifetime_margin: float = None,
    ) -> Dict[str, object]:
        """
        Compute operational and financial metrics for a single policy.

        Expected cost is strictly ex-ante (uses calibrated PD only, never y_true):
          expected_opp_cost = sum_{DECLINE} (1 - PD) * loan_amnt * lifetime_margin
        Backtested actual cost is strictly ex-post (uses realized y_true outcomes):
          actual_opp_cost   = sum_{DECLINE} (1 - y_true) * loan_amnt * lifetime_margin
        """
        margin = self.assumed_lifetime_margin if lifetime_margin is None else float(lifetime_margin)
        dec = np.asarray(decisions)
        y = np.asarray(y_true, dtype=int)
        pd_v = np.asarray(pd_arr, dtype=float)
        ead_v = np.asarray(ead_arr, dtype=float)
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
        ecl_rev_net = float(ecl[rev_m].sum()) * (1.0 - self.review_recovery_eff)
        actl_apr = float(actl[apr_m].sum())
        actl_rev_net = float(actl[rev_m].sum()) * (1.0 - self.review_recovery_eff)

        rev_cost = n_rev * self.review_cost
        expected_opp_cost = float(((1.0 - pd_v[dec_m]) * ead_v[dec_m] * margin).sum())
        actual_opp_cost = float(((1.0 - y[dec_m]) * ead_v[dec_m] * margin).sum())

        expected_cost = ecl_apr + ecl_rev_net + rev_cost + expected_opp_cost
        actual_cost = actl_apr + actl_rev_net + rev_cost + actual_opp_cost

        approve_all_ecl = float(ecl.sum())
        approve_all_actl = float(actl.sum())
        be_exp, be_act = self.compute_break_even_margins(dec, pd_v, ead_v, y, ecl, actl)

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
            "expected_opp_cost": round(expected_opp_cost, 0),
            "actual_opp_cost": round(actual_opp_cost, 0),
            "expected_total_cost": round(expected_cost, 0),
            "actual_total_cost": round(actual_cost, 0),
            "expected_savings": round(approve_all_ecl - expected_cost, 0),
            "actual_savings": round(approve_all_actl - actual_cost, 0),
            "exp_cost_per_loan": round(expected_cost / n, 2),
            "expected_breakeven_margin_pct": be_exp,
            "actual_breakeven_margin_pct": be_act,
        }

    def margin_sensitivity_table(
        self,
        policy_decisions: Dict[Tuple[str, str], np.ndarray],
        y_true: np.ndarray,
        pd_arr: np.ndarray,
        ead_arr: np.ndarray,
        ecl_arr: np.ndarray,
        actl_arr: np.ndarray,
        margins: list,
    ) -> pd.DataFrame:
        """
        Evaluate expected & backtested actual savings ($M) across a grid of assumed
        lifetime margins, plus the exact break-even margin (%) for every policy.
        """
        rows = []
        for (code, _name), decs in policy_decisions.items():
            be_exp, be_act = self.compute_break_even_margins(decs, pd_arr, ead_arr, y_true, ecl_arr, actl_arr)
            rec: Dict[str, object] = {"policy_code": code}
            for m in margins:
                st = self.evaluate_policy(code, _name, decs, y_true, pd_arr, ead_arr, ecl_arr, actl_arr, lifetime_margin=m)
                pct_lbl = int(round(m * 100))
                rec[f"exp_sav_{pct_lbl}pct_M"] = round(float(st["expected_savings"]) / 1e6, 2)
                rec[f"act_sav_{pct_lbl}pct_M"] = round(float(st["actual_savings"]) / 1e6, 2)
            rec["exp_breakeven_margin_pct"] = be_exp
            rec["act_breakeven_margin_pct"] = be_act
            rows.append(rec)
        return pd.DataFrame(rows)

    @staticmethod
    def lgd_sensitivity_table(
        lgd_grid: list,
        lifetime_margin: float = 0.20,
        baseline_lgd: float = 0.60,
    ) -> pd.DataFrame:
        """
        Compute the profit-optimal pure PD cutoff = margin / (margin + LGD) across
        candidate LGD assumptions at a fixed assumed lifetime margin.
        """
        rows = []
        for lgd_val in lgd_grid:
            lgd_f = float(lgd_val)
            pd_cut = lifetime_margin / (lifetime_margin + lgd_f)
            rows.append(
                {
                    "assumed_lgd_pct": round(lgd_f * 100.0, 1),
                    "assumed_margin_pct": round(lifetime_margin * 100.0, 1),
                    "profit_optimal_pd_cutoff_pct": round(pd_cut * 100.0, 2),
                    "is_baseline": bool(abs(lgd_f - baseline_lgd) < 1e-9),
                }
            )
        return pd.DataFrame(rows)
