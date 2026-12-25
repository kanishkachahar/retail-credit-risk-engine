"""
Data ingestion, leakage audit, chronological Out-of-Time (OOT) splitting,
and leak-free feature engineering / encoding.

Every stateful transformer (median imputation, categorical encoding) is fit
STRICTLY on the training split and applied unchanged to validation and OOT test.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import joblib
import numpy as np
import pandas as pd


# Comprehensive domain catalog for Lending Club loan granting dataset
COLUMN_CATALOG: Dict[str, Tuple[str, str]] = {
    # Target
    "Default": ("TARGET", "Binary loan outcome: 0 = Fully Paid, 1 = Defaulted / Charged Off"),
    # Origination timestamp
    "issue_d": ("TIME", "Loan origination date used strictly for chronological OOT split"),
    # Application-time numeric & categorical features (KEEP)
    "revenue": ("KEEP", "Annual income stated at application"),
    "dti_n": ("KEEP", "Normalized debt-to-income ratio at application"),
    "fico_n": ("KEEP", "Normalized FICO credit bureau score at application"),
    "loan_amnt": ("KEEP", "Requested loan principal at application (also EAD)"),
    "experience_c": ("EXCLUDED_BY_CHOICE", "Near-constant (1 for 1,347,656 rows vs 0 for 25 rows); dropped by choice"),
    "home_ownership_n": ("KEEP", "Normalized housing tenure at application"),
    "emp_length": ("KEEP", "Self-reported employment tenure at application"),
    "purpose": ("KEEP", "Applicant-stated loan purpose"),
    "addr_state": ("EXCLUDED_BY_CHOICE", "Geographic proxy removed on fair-lending grounds (top-3 SHAP in 13.8% of adverse cases)"),
    "term": ("KEEP", "Loan term agreed at application"),
    "annual_inc": ("KEEP", "Annual income stated at application"),
    "verification_status": ("KEEP", "Income verification status at origination"),
    "home_ownership": ("KEEP", "Raw home ownership status at application"),
    "dti": ("KEEP", "Debt-to-income ratio at application"),
    "delinq_2yrs": ("KEEP", "Bureau delinquencies in past 24 months"),
    "earliest_cr_line": ("KEEP", "Earliest credit line opened date"),
    "inq_last_6mths": ("KEEP", "Credit bureau inquiries in past 6 months"),
    "open_acc": ("KEEP", "Number of open credit lines"),
    "pub_rec": ("KEEP", "Derogatory public records"),
    "revol_bal": ("KEEP", "Total revolving balance"),
    "revol_util": ("KEEP", "Revolving credit utilization"),
    "total_acc": ("KEEP", "Total credit lines ever opened"),
    # Unstructured text / IDs (DROP)
    "id": ("ID_OR_TEXT", "Loan identifier - non-predictive"),
    "member_id": ("ID_OR_TEXT", "Borrower identifier - non-predictive"),
    "url": ("ID_OR_TEXT", "Listing URL - non-predictive"),
    "desc": ("ID_OR_TEXT", "Free-text loan description (high missingness; excluded from tabular scorecard)"),
    "title": ("ID_OR_TEXT", "Free-text loan title (high cardinality)"),
    "zip_code": ("ID_OR_TEXT", "Masked 3-digit zip code (high cardinality)"),
    "emp_title": ("ID_OR_TEXT", "Free-text job title (extreme cardinality)"),
    # Post-approval / post-performance leakage (DROP)
    "funded_amnt": ("LEAKAGE", "Amount funded post-approval"),
    "funded_amnt_inv": ("LEAKAGE", "Investor funded amount post-approval"),
    "installment": ("LEAKAGE", "Monthly installment determined after pricing/int_rate"),
    "total_pymnt": ("LEAKAGE", "Cumulative payments received post-origination"),
    "total_pymnt_inv": ("LEAKAGE", "Cumulative investor payments received"),
    "total_rec_prncp": ("LEAKAGE", "Principal repaid post-origination"),
    "total_rec_int": ("LEAKAGE", "Interest repaid post-origination"),
    "total_rec_late_fee": ("LEAKAGE", "Late fees collected post-origination"),
    "recoveries": ("LEAKAGE", "Post-charge-off recovery (direct target leakage)"),
    "collection_recovery_fee": ("LEAKAGE", "Post-charge-off collection fee (direct target leakage)"),
    "last_pymnt_d": ("LEAKAGE", "Last payment date (post-performance)"),
    "last_pymnt_amnt": ("LEAKAGE", "Last payment amount (post-performance)"),
    "next_pymnt_d": ("LEAKAGE", "Next scheduled payment date (post-approval)"),
    "last_credit_pull_d": ("LEAKAGE", "Most recent credit pull during servicing"),
    "out_prncp": ("LEAKAGE", "Remaining outstanding principal"),
    "out_prncp_inv": ("LEAKAGE", "Remaining investor principal"),
    "total_rev_hi_lim": ("LEAKAGE", "Updated revolving limit during servicing"),
    "loan_status": ("LEAKAGE", "Raw status from which Default target is derived"),
    # Bank-assigned risk proxies (FLAG)
    "grade": ("PROXY", "Lender-assigned risk grade (direct proxy for lender's internal PD)"),
    "sub_grade": ("PROXY", "Lender-assigned sub-grade (finer proxy for lender's internal PD)"),
    "int_rate": ("PROXY", "Interest rate priced from lender's internal risk grade"),
}


def audit_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Return a structured audit table classifying every column in the dataset."""
    rows = []
    for col in df.columns:
        cat, reason = COLUMN_CATALOG.get(col, ("REVIEW", "Not in predefined catalog - inspect manually"))
        rows.append(
            {
                "column": col,
                "dtype": str(df[col].dtype),
                "null_count": int(df[col].isna().sum()),
                "null_pct": round(float(df[col].isna().mean() * 100), 2),
                "n_unique": int(df[col].nunique(dropna=True)),
                "category": cat,
                "reason": reason,
            }
        )
    return pd.DataFrame(rows)


def _parse_issue_dates(series: pd.Series) -> pd.Series:
    """Parse Lending Club issue_d strings (e.g. 'Dec-2015') without dateutil fallback warnings."""
    if pd.api.types.is_datetime64_any_dtype(series):
        return series
    parsed = pd.to_datetime(series, format="%b-%Y", errors="coerce")
    if parsed.isna().all() and series.notna().any():
        parsed = pd.to_datetime(series, format="ISO8601", errors="coerce")
    return parsed


def clean_raw_dataset(df: pd.DataFrame, config: dict, keep_proxies: bool = False) -> pd.DataFrame:
    """
    Remove post-approval leakage, ID/text columns, and (by default) lender proxies.
    Parses origination date and drops rows missing the target variable.
    """
    target_col = config["data"]["target_column"]
    date_col = config["data"]["date_column"]
    leakage_cfg = config.get("leakage", {})

    drop_cols = set(leakage_cfg.get("post_approval_columns", []))
    drop_cols.update(leakage_cfg.get("id_and_text_columns", []))
    drop_cols.update(leakage_cfg.get("excluded_columns", []))
    if not keep_proxies:
        drop_cols.update(leakage_cfg.get("proxy_columns", []))

    existing_drop = [c for c in df.columns if c in drop_cols and c != target_col]
    cleaned = df.drop(columns=existing_drop).copy()

    # Drop rows without valid target
    cleaned = cleaned[cleaned[target_col].notna()].copy()
    cleaned[target_col] = cleaned[target_col].astype(int)

    # Standardize origination date
    if date_col in cleaned.columns:
        cleaned[date_col] = _parse_issue_dates(cleaned[date_col])

    return cleaned


def chronological_oot_split(
    df: pd.DataFrame,
    config: dict,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Perform a chronological Out-of-Time (OOT) 70/15/15 split sorted by month (issue_d).
    Because Lending Club origination dates have monthly granularity, boundary months
    (2016-04 and 2017-02) appear in two adjacent splits.
    """
    date_col = config["data"]["date_column"]
    split_cfg = config["split"]
    train_ratio = float(split_cfg["train_ratio"])
    val_ratio = float(split_cfg["val_ratio"])

    work = df.copy()
    work[date_col] = _parse_issue_dates(work[date_col])
    work = work.sort_values(date_col, kind="mergesort").reset_index(drop=True)

    n = len(work)
    n_train = int(n * train_ratio)
    n_val = int(n * (train_ratio + val_ratio))

    df_train = work.iloc[:n_train].copy().reset_index(drop=True)
    df_val = work.iloc[n_train:n_val].copy().reset_index(drop=True)
    df_test = work.iloc[n_val:].copy().reset_index(drop=True)

    return df_train, df_val, df_test


def split_summary_table(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    df_test: pd.DataFrame,
    config: dict,
) -> pd.DataFrame:
    """Summarize row counts, date ranges, and default rates across OOT splits."""
    date_col = config["data"]["date_column"]
    target_col = config["data"]["target_column"]
    rows = []
    for name, part, purpose in [
        ("Train (70%)", df_train, "WOE binning, model training, feature statistics"),
        ("Validation (15%)", df_val, "Early stopping, probability calibration, policy thresholds"),
        ("OOT Test (15%)", df_test, "Final out-of-time evaluation held out from training and tuning"),
    ]:
        dates = pd.to_datetime(part[date_col], errors="coerce").dropna()
        d_range = (
            f"{dates.min().strftime('%Y-%m')} to {dates.max().strftime('%Y-%m')}"
            if len(dates)
            else "N/A"
        )
        rows.append(
            {
                "split": name,
                "date_range": d_range,
                "rows": int(len(part)),
                "defaults": int(part[target_col].sum()),
                "default_rate_pct": round(float(part[target_col].mean() * 100), 2),
                "purpose": purpose,
            }
        )
    return pd.DataFrame(rows)


@dataclass
class FeaturePreprocessor:
    """
    Leak-free feature engineering and categorical encoder.
    Fits medians and category vocabularies on training data ONLY.
    """

    numeric_cols: List[str] = field(default_factory=list)
    categorical_cols: List[str] = field(default_factory=list)
    loan_to_revenue_clip: float = 10.0
    dti_sentinel_value: float = 999.0
    train_revenue_median_: float = 65_000.0
    train_dti_median_: float = 17.6
    train_numeric_medians_: Dict[str, float] = field(default_factory=dict)
    cat_vocab_: Dict[str, List[str]] = field(default_factory=dict)
    cat_modes_: Dict[str, str] = field(default_factory=dict)
    encoded_feature_names_: List[str] = field(default_factory=list)
    is_fitted_: bool = False

    def fit(self, df_train: pd.DataFrame, config: dict) -> "FeaturePreprocessor":
        feat_cfg = config["features"]
        self.loan_to_revenue_clip = float(feat_cfg.get("loan_to_revenue_clip", 10.0))
        self.dti_sentinel_value = float(feat_cfg.get("dti_sentinel_value", 999.0))

        self.train_revenue_median_ = float(df_train["revenue"].median())
        if "dti_n" in df_train.columns:
            dti_clean = pd.to_numeric(df_train["dti_n"], errors="coerce").replace(self.dti_sentinel_value, np.nan)
            self.train_dti_median_ = float(dti_clean.median())
        df_eng = self._engineer(df_train)

        self.numeric_cols = [c for c in feat_cfg["numeric"] if c in df_eng.columns]
        self.categorical_cols = [c for c in feat_cfg["categorical"] if c in df_eng.columns]

        self.train_numeric_medians_ = {
            c: float(df_eng[c].median()) for c in self.numeric_cols
        }

        self.cat_vocab_ = {}
        self.cat_modes_ = {}
        for col in self.categorical_cols:
            clean_s = self._clean_cat_series(df_eng[col])
            vocab = sorted(clean_s.unique().tolist())
            self.cat_vocab_[col] = vocab
            self.cat_modes_[col] = str(clean_s.mode().iloc[0]) if len(clean_s) else "MISSING"

        self.encoded_feature_names_ = self.numeric_cols + [
            f"{c}_enc" for c in self.categorical_cols
        ]
        self.is_fitted_ = True
        return self

    def _engineer(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        if "dti_n" in out.columns:
            dti_num = pd.to_numeric(out["dti_n"], errors="coerce")
            out["dti_n"] = dti_num.mask(dti_num == self.dti_sentinel_value, np.nan).fillna(self.train_dti_median_)
        rev_med = self.train_revenue_median_
        rev_filled = out["revenue"].fillna(rev_med).replace(0, rev_med)
        out["loan_to_revenue"] = (out["loan_amnt"] / rev_filled).clip(
            0.0, self.loan_to_revenue_clip
        )
        return out

    @staticmethod
    def _clean_cat_series(s: pd.Series) -> pd.Series:
        na_tokens = {"nan", "None", "NaN", "<NA>", "none", "null", "NULL", ""}
        arr = s.to_numpy(dtype=object, na_value="MISSING")
        return pd.Series(
            ["MISSING" if (v == "MISSING" or str(v) in na_tokens) else str(v) for v in arr],
            index=s.index,
            dtype=object,
        )

    def add_engineered_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return dataframe with engineered raw features (for WOE binning & EDA)."""
        if not self.is_fitted_:
            raise RuntimeError("FeaturePreprocessor must be fitted on training data first.")
        out = self._engineer(df)
        for col in self.categorical_cols:
            out[col] = self._clean_cat_series(out[col])
        return out

    def transform_for_xgb(self, df: pd.DataFrame) -> pd.DataFrame:
        """Produce numeric + integer-encoded matrix ready for XGBoost inference/training."""
        if not self.is_fitted_:
            raise RuntimeError("FeaturePreprocessor must be fitted on training data first.")
        eng = self.add_engineered_features(df)
        mat = pd.DataFrame(index=eng.index)
        for col in self.numeric_cols:
            mat[col] = pd.to_numeric(eng[col], errors="coerce")
        for col in self.categorical_cols:
            vocab = self.cat_vocab_[col]
            mat[f"{col}_enc"] = pd.Categorical(eng[col], categories=vocab).codes
        return mat[self.encoded_feature_names_]

    def save(self, path: Union[str, Path]) -> None:
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: Union[str, Path]) -> "FeaturePreprocessor":
        return joblib.load(path)
