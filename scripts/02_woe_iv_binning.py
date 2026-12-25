"""
Stage 02: Weight of Evidence (WOE) & Information Value (IV) Binning.

Fits WOEBinner STRICTLY on the training split, exports IV quality review
and bin-level WOE profiles, and transforms Train / Validation / OOT Test
into WOE feature matrices.

Outputs:
  - models/woe_binner.pkl
  - data/processed/train_woe.csv, val_woe.csv, test_woe.csv
  - reports/02_woe_iv_summary.csv
  - reports/02_woe_bin_details.csv
  - reports/02_iv_and_woe_profiles.png
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.binning import WOEBinner
from src.config import load_config, resolve_path
from src.data_pipeline import FeaturePreprocessor


def main() -> None:
    cfg = load_config()
    proc_dir = resolve_path(cfg["paths"]["processed_dir"])
    models_dir = resolve_path(cfg["paths"]["models_dir"])
    reports_dir = resolve_path(cfg["paths"]["reports_dir"])
    target = cfg["data"]["target_column"]

    print("=" * 72)
    print("STAGE 02: WOE / IV BINNING & QUALITY REVIEW (TRAIN ONLY)")
    print("=" * 72)

    df_train = pd.read_csv(proc_dir / "train.csv", low_memory=False)
    df_val = pd.read_csv(proc_dir / "val.csv", low_memory=False)
    df_test = pd.read_csv(proc_dir / "test.csv", low_memory=False)

    prep = FeaturePreprocessor.load(models_dir / "feature_preprocessor.pkl")
    candidate_features = prep.numeric_cols + prep.categorical_cols
    print(f"Candidate features ({len(candidate_features)}): {candidate_features}\n")

    # Fit WOE strictly on Train
    binner = WOEBinner(cfg["woe"])
    binner.fit(df_train[candidate_features], df_train[target], verbose=True)
    binner.save(models_dir / "woe_binner.pkl")

    iv_df = binner.get_iv_summary()
    iv_df.to_csv(reports_dir / "02_woe_iv_summary.csv", index=False)
    print("\nWOE / IV Quality Summary:")
    print(iv_df.to_string(index=False))

    # Concatenate all bin stats for transparency
    all_bins = pd.concat([binner.get_bin_stats(f) for f in iv_df["feature"]], ignore_index=True)
    all_bins.to_csv(reports_dir / "02_woe_bin_details.csv", index=False)

    # Transform all three splits using frozen training bins
    X_tr_woe = binner.transform(df_train[candidate_features])
    X_va_woe = binner.transform(df_val[candidate_features])
    X_te_woe = binner.transform(df_test[candidate_features])

    X_tr_woe[target] = df_train[target].values
    X_va_woe[target] = df_val[target].values
    X_te_woe[target] = df_test[target].values

    X_tr_woe.to_csv(proc_dir / "train_woe.csv", index=False)
    X_va_woe.to_csv(proc_dir / "val_woe.csv", index=False)
    X_te_woe.to_csv(proc_dir / "test_woe.csv", index=False)

    # Plot IV ranking + WOE profiles of top 3 features
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    # Top-left: IV ranking bar chart
    iv_plot = iv_df.sort_values("iv", ascending=True)
    colors = ["#27AE60" if sel else "#95A5A6" for sel in iv_plot["selected"]]
    axes[0, 0].barh(iv_plot["feature"], iv_plot["iv"], color=colors, alpha=0.9)
    axes[0, 0].axvline(cfg["woe"]["iv_thresholds"]["useless"], color="#E74C3C", linestyle="--", label="IV = 0.02 cutoff")
    axes[0, 0].axvline(0.10, color="#F39C12", linestyle=":", label="IV = 0.10 medium")
    axes[0, 0].set_xlabel("Information Value (IV)")
    axes[0, 0].set_title("Feature Predictive Power (Information Value)", fontweight="bold")
    axes[0, 0].legend(fontsize=8)

    top_feats = iv_df["feature"].head(3).tolist()
    plot_axes = [axes[0, 1], axes[1, 0], axes[1, 1]]
    for ax, feat in zip(plot_axes, top_feats):
        st_df = binner.get_bin_stats(feat)
        st_df = st_df[~st_df["is_missing"]].reset_index(drop=True)
        x = range(len(st_df))
        bars = ax.bar(x, st_df["woe"], color=["#E74C3C" if w > 0 else "#2E86AB" for w in st_df["woe"]], alpha=0.85)
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_xticks(list(x))
        ax.set_xticklabels(st_df["bin"], rotation=35, ha="right", fontsize=8)
        ax.set_ylabel("WOE (higher = higher default risk)")
        ax.set_title(f"WOE Profile: {feat} (IV={binner.iv_[feat]:.4f})", fontweight="bold")
        ax_r = ax.twinx()
        ax_r.plot(list(x), st_df["event_rate"] * 100, color="#2C3E50", marker="o", linewidth=1.8, label="Default Rate %")
        ax_r.set_ylabel("Default Rate (%)", color="#2C3E50")

    plt.tight_layout()
    plt.savefig(reports_dir / "02_iv_and_woe_profiles.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("\nSaved Stage 02 outputs successfully.")


if __name__ == "__main__":
    main()
