"""
Stage 01: Exploratory Data Analysis, Leakage Audit & Chronological OOT Split.

Outputs:
  - data/processed/clean_data.csv
  - data/processed/train.csv, val.csv, test.csv
  - models/feature_preprocessor.pkl
  - reports/01_column_audit.csv
  - reports/01_split_summary.csv
  - reports/01_eda_overview.png
"""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import load_config, resolve_path
from src.data_pipeline import (
    FeaturePreprocessor,
    audit_columns,
    chronological_oot_split,
    clean_raw_dataset,
    split_summary_table,
)


def main() -> None:
    cfg = load_config()
    raw_path = resolve_path(cfg["paths"]["raw_data"])
    proc_dir = resolve_path(cfg["paths"]["processed_dir"])
    models_dir = resolve_path(cfg["paths"]["models_dir"])
    reports_dir = resolve_path(cfg["paths"]["reports_dir"])
    proc_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    target = cfg["data"]["target_column"]
    date_col = cfg["data"]["date_column"]

    print("=" * 72)
    print("STAGE 01: EDA, LEAKAGE AUDIT & OUT-OF-TIME SPLIT")
    print("=" * 72)

    df_raw = pd.read_csv(raw_path, low_memory=False)
    print(f"Raw dataset loaded: {df_raw.shape[0]:,} rows x {df_raw.shape[1]} columns")

    # 1. Full column leakage audit
    # Note: Audit checks for post-approval/proxy columns (recoveries, total_pymnt, grade, etc.),
    # which are absent from this pre-curated Zenodo extract. Only id, zip_code, title, desc
    # are dropped as ID/text fields, plus addr_state (fair-lending) and experience_c (near-constant) by choice.
    audit_df = audit_columns(df_raw)
    audit_df.to_csv(reports_dir / "01_column_audit.csv", index=False)
    print("\nColumn Audit Summary:")
    print(audit_df["category"].value_counts().to_string())

    # Audit dti_n extreme values before cleaning (38 sentinel 999s + other > 100 values reported, not deleted)
    dti_s = pd.to_numeric(df_raw["dti_n"], errors="coerce")
    n_dti_999 = int((dti_s == 999).sum())
    other_gt100 = dti_s[(dti_s > 100) & (dti_s != 999)]
    print(
        f"\ndti_n Outlier Audit: {n_dti_999} sentinel values == 999 (treated as missing -> Train median); "
        f"{len(other_gt100)} other values > 100 (range {other_gt100.min():.2f}–{other_gt100.max():.2f}, retained)."
    )

    # 2. Clean raw data (drops id, zip_code, title, desc + addr_state and experience_c by choice)
    df_clean = clean_raw_dataset(df_raw, cfg, keep_proxies=False)
    print(f"\nClean dataset shape: {df_clean.shape[0]:,} rows x {df_clean.shape[1]} columns")
    print(f"Overall default rate: {df_clean[target].mean():.4%}")

    # Save clean data for downstream reference & dashboard date summary
    df_clean.to_csv(proc_dir / "clean_data.csv", index=False)

    # 3. Strict chronological OOT 70/15/15 split
    df_train, df_val, df_test = chronological_oot_split(df_clean, cfg)
    split_df = split_summary_table(df_train, df_val, df_test, cfg)
    split_df.to_csv(reports_dir / "01_split_summary.csv", index=False)
    print("\nOut-of-Time Split Summary:")
    print(split_df.to_string(index=False))

    # 4. Fit FeaturePreprocessor strictly on Train & add engineered features (handles dti_n == 999 -> Train median)
    prep = FeaturePreprocessor().fit(df_train, cfg)
    prep.save(models_dir / "feature_preprocessor.pkl")
    print(f"Train dti_n median (excluding 999 sentinel): {prep.train_dti_median_:.2f}")

    tr_eng = prep.add_engineered_features(df_train)
    va_eng = prep.add_engineered_features(df_val)
    te_eng = prep.add_engineered_features(df_test)

    tr_eng.to_csv(proc_dir / "train.csv", index=False)
    va_eng.to_csv(proc_dir / "val.csv", index=False)
    te_eng.to_csv(proc_dir / "test.csv", index=False)

    # Save dataset metadata JSON
    meta = {
        "n_raw_rows": int(len(df_raw)),
        "n_raw_cols": int(df_raw.shape[1]),
        "n_clean_rows": int(len(df_clean)),
        "n_clean_cols": int(df_clean.shape[1]),
        "overall_default_rate": round(float(df_clean[target].mean()), 4),
        "dropped_id_text_cols": [c for c in ["id", "zip_code", "title", "desc"] if c in df_raw.columns],
        "excluded_by_choice_cols": [c for c in cfg["leakage"].get("excluded_columns", []) if c in df_raw.columns],
        "dti_999_count_total": n_dti_999,
        "dti_other_gt100_count_total": int(len(other_gt100)),
        "dti_train_median_imputed": round(prep.train_dti_median_, 2),
        "numeric_features": prep.numeric_cols,
        "categorical_features": prep.categorical_cols,
        "train_revenue_median": round(prep.train_revenue_median_, 2),
        "train_numeric_medians": {k: round(v, 4) for k, v in prep.train_numeric_medians_.items()},
        "train_feature_ranges": {
            c: [round(float(tr_eng[c].quantile(0.01)), 2), round(float(tr_eng[c].quantile(0.99)), 2)]
            for c in prep.numeric_cols
        },
        "fico_range": [int(tr_eng["fico_n"].min()), int(tr_eng["fico_n"].max())]
        if "fico_n" in tr_eng.columns
        else [660, 850],
    }
    with open(reports_dir / "01_dataset_metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    # 5. EDA Overview Figure (2x2 grid)
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # (a) Annual origination volume & default rate
    tmp = df_clean[[date_col, target]].dropna().copy()
    tmp["year"] = pd.to_datetime(tmp[date_col]).dt.year
    yearly = tmp.groupby("year").agg(n=(target, "count"), dr=(target, "mean")).reset_index()
    ax1 = axes[0, 0]
    ax1.bar(yearly["year"], yearly["n"] / 1000, color="#2E86AB", alpha=0.8, label="Loans (k)")
    ax1.set_xlabel("Origination Year")
    ax1.set_ylabel("Loan Volume (Thousands)", color="#2E86AB")
    ax1.set_title("Origination Volume & Default Rate Over Time", fontweight="bold")
    ax1_r = ax1.twinx()
    ax1_r.plot(yearly["year"], yearly["dr"] * 100, color="#E74C3C", marker="o", linewidth=2, label="Default Rate %")
    ax1_r.set_ylabel("Default Rate (%)", color="#E74C3C")

    # (b) FICO distribution by default status
    ax2 = axes[0, 1]
    if "fico_n" in tr_eng.columns:
        ax2.hist(tr_eng.loc[tr_eng[target] == 0, "fico_n"].dropna(), bins=30, density=True, alpha=0.6, color="#27AE60", label="Fully Paid (0)")
        ax2.hist(tr_eng.loc[tr_eng[target] == 1, "fico_n"].dropna(), bins=30, density=True, alpha=0.6, color="#E74C3C", label="Default (1)")
        ax2.set_xlabel("Normalized FICO Score (fico_n)")
        ax2.set_ylabel("Density")
        ax2.set_title("FICO Distribution by Loan Outcome (Train)", fontweight="bold")
        ax2.legend()

    # (c) Loan-to-Revenue ratio distribution (clipped at 1.5 for visual clarity)
    ax3 = axes[1, 0]
    ltr = tr_eng["loan_to_revenue"].clip(0, 1.0)
    ax3.hist(ltr[tr_eng[target] == 0], bins=30, density=True, alpha=0.6, color="#27AE60", label="Fully Paid (0)")
    ax3.hist(ltr[tr_eng[target] == 1], bins=30, density=True, alpha=0.6, color="#E74C3C", label="Default (1)")
    ax3.set_xlabel("Loan-to-Revenue Ratio (capped at 1.0 for plot)")
    ax3.set_ylabel("Density")
    ax3.set_title("Engineered Loan-to-Revenue Ratio by Outcome (Train)", fontweight="bold")
    ax3.legend()

    # (d) Default rate by Home Ownership
    ax4 = axes[1, 1]
    if "home_ownership_n" in tr_eng.columns:
        ho = tr_eng.groupby("home_ownership_n")[target].agg(["count", "mean"]).reset_index()
        ho = ho[ho["count"] >= 500].sort_values("mean", ascending=True)
        ax4.barh(ho["home_ownership_n"], ho["mean"] * 100, color="#8E44AD", alpha=0.85)
        ax4.set_xlabel("Default Rate (%)")
        ax4.set_title("Default Rate by Housing Status (Train)", fontweight="bold")
        for i, (_, r) in enumerate(ho.iterrows()):
            ax4.text(r["mean"] * 100 + 0.3, i, f"{r['mean']*100:.1f}%", va="center", fontsize=9)

    plt.tight_layout()
    plt.savefig(reports_dir / "01_eda_overview.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\nSaved Stage 01 outputs to {proc_dir} and {reports_dir}")


if __name__ == "__main__":
    main()
