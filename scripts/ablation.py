"""
Standalone 4-Way Model Ablation Script (Reproduces reports/04_model_ablation.csv).

Reads the raw CSV directly and uses the exact same chronological split, preprocessing
(including dti_n == 999 Train-median imputation and experience_c exclusion), XGBoost
hyperparameters, and Validation-only Isotonic calibration as the main pipeline.

Tests 4 variants in memory without modifying models/ or data/processed/:
  1. With addr_state + balanced scale_pos_weight (~4.35)
  2. Without addr_state + balanced scale_pos_weight (~4.35)
  3. With addr_state + scale_pos_weight = 1.0
  4. Without addr_state + scale_pos_weight = 1.0  (Adopted production configuration)

Outputs:
  - reports/04_model_ablation.csv (ONLY; pass --dry-run to compare without overwriting)
"""

import argparse
import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import load_config, resolve_path
from src.data_pipeline import FeaturePreprocessor, chronological_oot_split, clean_raw_dataset
from src.evaluation import ece_score, ks_statistic


def _variant_config(base_cfg: dict, include_addr_state: bool) -> dict:
    cfg = copy.deepcopy(base_cfg)
    if include_addr_state:
        excluded = cfg.get("leakage", {}).get("excluded_columns", [])
        cfg["leakage"]["excluded_columns"] = [c for c in excluded if c != "addr_state"]
        cats = cfg["features"]["categorical"]
        if "addr_state" not in cats:
            cfg["features"]["categorical"] = list(cats) + ["addr_state"]
    return cfg


def _eval_split(
    variant_name: str,
    split_name: str,
    n_features: int,
    spw: float,
    best_iter: int,
    y_true: np.ndarray,
    raw_p: np.ndarray,
    cal_p: np.ndarray,
) -> dict:
    return {
        "variant": variant_name,
        "split": split_name,
        "n_features": int(n_features),
        "scale_pos_weight": round(float(spw), 2),
        "best_iter": int(best_iter),
        "raw_ks": round(float(ks_statistic(y_true, raw_p)), 4),
        "raw_auc": round(float(roc_auc_score(y_true, raw_p)), 4),
        "raw_brier": round(float(brier_score_loss(y_true, raw_p)), 4),
        "raw_ece": round(float(ece_score(y_true, raw_p)), 4),
        "cal_ks": round(float(ks_statistic(y_true, cal_p)), 4),
        "cal_auc": round(float(roc_auc_score(y_true, cal_p)), 4),
        "cal_brier": round(float(brier_score_loss(y_true, cal_p)), 4),
        "cal_ece": round(float(ece_score(y_true, cal_p)), 4),
    }


def run_ablation(cfg: dict) -> pd.DataFrame:
    raw_path = resolve_path(cfg["paths"]["raw_data"])
    target = cfg["data"]["target_column"]
    date_col = cfg["data"]["date_column"]
    xgb_cfg = cfg["xgboost"]
    mature_cutoff = pd.Timestamp(cfg["monitoring"]["mature_oot_cutoff"])

    print(f"Loading raw dataset: {raw_path}")
    df_raw = pd.read_csv(raw_path, low_memory=False)

    # Prepare both feature-set views in memory (with and without addr_state)
    prepared = {}
    for include_state in (True, False):
        vcfg = _variant_config(cfg, include_addr_state=include_state)
        df_clean = clean_raw_dataset(df_raw, vcfg, keep_proxies=False)
        df_tr, df_va, df_te = chronological_oot_split(df_clean, vcfg)

        prep = FeaturePreprocessor().fit(df_tr, vcfg)
        X_tr = prep.transform_for_xgb(df_tr)
        X_va = prep.transform_for_xgb(df_va)
        X_te = prep.transform_for_xgb(df_te)

        y_tr = df_tr[target].values
        y_va = df_va[target].values
        y_te = df_te[target].values
        mature_mask = pd.to_datetime(df_te[date_col], errors="coerce") <= mature_cutoff

        prepared[include_state] = {
            "X_tr": X_tr,
            "X_va": X_va,
            "X_te_m": X_te.loc[mature_mask].reset_index(drop=True),
            "y_tr": y_tr,
            "y_va": y_va,
            "y_te_m": y_te[mature_mask.values],
        }

    balanced_spw = round(
        float((prepared[False]["y_tr"] == 0).sum() / (prepared[False]["y_tr"] == 1).sum()),
        2,
    )

    variants = [
        (f"1. Current (with addr_state + spw={balanced_spw})", True, balanced_spw),
        (f"2. Without addr_state (spw={balanced_spw})", False, balanced_spw),
        ("3. Without scale_pos_weight (spw=1.0)", True, 1.0),
        ("4. Without both (no addr_state, spw=1.0)", False, 1.0),
    ]

    mc_map = xgb_cfg.get("monotone_constraints", {})
    rows = []
    for name, include_state, spw in variants:
        data = prepared[include_state]
        X_tr, X_va, X_te_m = data["X_tr"], data["X_va"], data["X_te_m"]
        y_tr, y_va, y_te_m = data["y_tr"], data["y_va"], data["y_te_m"]
        mc_tuple = tuple(int(mc_map.get(c, 0)) for c in X_tr.columns)

        print(f"\nRunning {name} ({X_tr.shape[1]} features, spw={spw}, mc={mc_tuple}) ...")
        model = xgb.XGBClassifier(
            n_estimators=int(xgb_cfg["n_estimators"]),
            max_depth=int(xgb_cfg["max_depth"]),
            learning_rate=float(xgb_cfg["learning_rate"]),
            subsample=float(xgb_cfg["subsample"]),
            colsample_bytree=float(xgb_cfg["colsample_bytree"]),
            min_child_weight=float(xgb_cfg.get("min_child_weight", 20)),
            reg_lambda=float(xgb_cfg.get("reg_lambda", 2.0)),
            scale_pos_weight=spw,
            monotone_constraints=mc_tuple,
            eval_metric="auc",
            early_stopping_rounds=int(xgb_cfg["early_stopping_rounds"]),
            tree_method="hist",
            n_jobs=-1,
            random_state=int(xgb_cfg["random_state"]),
            verbosity=0,
        )
        model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)

        raw_va = model.predict_proba(X_va)[:, 1]
        raw_te_m = model.predict_proba(X_te_m)[:, 1]

        iso = IsotonicRegression(y_min=1e-4, y_max=1.0 - 1e-4, out_of_bounds="clip").fit(raw_va, y_va)
        cal_va = iso.predict(raw_va)
        cal_te_m = iso.predict(raw_te_m)

        rows.append(_eval_split(name, "Validation", X_tr.shape[1], spw, model.best_iteration, y_va, raw_va, cal_va))
        rows.append(_eval_split(name, "2017 Mature OOT", X_tr.shape[1], spw, model.best_iteration, y_te_m, raw_te_m, cal_te_m))

    return pd.DataFrame(rows)


def compare_with_existing(new_df: pd.DataFrame, out_path: Path) -> None:
    if not out_path.exists():
        print(f"\nNo existing file at {out_path}; nothing to compare.")
        return

    old_df = pd.read_csv(out_path)
    print(f"\nComparing new ablation output against existing {out_path.name}:")
    diffs = []
    for idx in range(min(len(old_df), len(new_df))):
        for col in new_df.columns:
            old_val = old_df.loc[idx, col] if col in old_df.columns else None
            new_val = new_df.loc[idx, col]
            if str(old_val) != str(new_val):
                diffs.append(
                    {
                        "row": idx,
                        "variant": new_df.loc[idx, "variant"],
                        "split": new_df.loc[idx, "split"],
                        "column": col,
                        "existing": old_val,
                        "reproduced": new_val,
                    }
                )
    if not diffs:
        print("EXACT MATCH: 0 differences vs existing reports/04_model_ablation.csv.")
    else:
        print(f"Found {len(diffs)} cell difference(s):")
        print(pd.DataFrame(diffs).to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce 4-way XGBoost model ablation.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run ablation and compare against existing CSV without overwriting it.",
    )
    args = parser.parse_args()

    cfg = load_config()
    out_path = resolve_path(cfg["paths"]["reports_dir"]) / "04_model_ablation.csv"

    print("=" * 72)
    print("STANDALONE 4-WAY MODEL ABLATION (NO MODEL FILES OVERWRITTEN)")
    print("=" * 72)

    new_df = run_ablation(cfg)
    print("\nReproduced 4-Way Ablation Results:")
    print(new_df.to_string(index=False))

    compare_with_existing(new_df, out_path)

    if args.dry_run:
        print(f"\n--dry-run set: did NOT overwrite {out_path}.")
    else:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        new_df.to_csv(out_path, index=False)
        print(f"\nWrote {out_path} successfully (no models or processed files modified).")


if __name__ == "__main__":
    main()
