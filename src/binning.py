"""
Weight of Evidence (WOE) & Information Value (IV) Binning Engine.

Design guarantees:
1. Strict train-only fitting: fit() learns bin edges, category mappings, and WOE
   exclusively from training data to prevent target leakage.
2. Pandas 2.x/3.x Arrow StringDtype safe: uses pd.api.types.is_numeric_dtype()
   rather than brittle `dtype == object` checks.
3. Fast vectorized transform(): uses np.searchsorted for numeric bins and dict
   mapping for categorical bins so transforming 1.35M rows takes seconds, not minutes.
4. Monotonicity diagnostics for credit-risk governance review.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import joblib
import numpy as np
import pandas as pd


_NA_STRINGS = {"nan", "None", "NaN", "<NA>", "none", "null", "NULL", ""}


class WOEBinner:
    """Production-style WOE / IV binner for credit risk scorecards."""

    def __init__(self, config: Optional[dict] = None):
        cfg = config or {}
        self.config = cfg
        self.min_bin_size = float(cfg.get("min_bin_size", 0.03))
        self.max_bins = int(cfg.get("max_bins", 10))
        self.eps = float(cfg.get("min_event_rate", 0.0001))
        self.missing_label = str(cfg.get("missing_label", "MISSING"))
        iv_cfg = cfg.get("iv_thresholds", {})
        self.iv_min = float(iv_cfg.get("useless", 0.02))
        self.iv_suspicious = float(iv_cfg.get("suspicious", 1.00))

        self.bins_: Dict[str, Optional[np.ndarray]] = {}
        self.bin_labels_: Dict[str, List[str]] = {}
        self.woe_maps_: Dict[str, Dict[str, float]] = {}
        self.iv_: Dict[str, float] = {}
        self.bin_stats_: Dict[str, pd.DataFrame] = {}
        self.selected_feats_: List[str] = []
        self.cat_feats_: set = set()
        self.is_fitted_: bool = False

    @staticmethod
    def _normalize_cat(series: pd.Series, missing_label: str) -> pd.Series:
        arr = series.to_numpy(dtype=object, na_value=missing_label)
        return pd.Series(
            [missing_label if (v == missing_label or str(v) in _NA_STRINGS) else str(v) for v in arr],
            index=series.index,
            dtype=object,
        )

    def _woe(self, events: int, non_events: int, total_ev: int, total_nev: int) -> float:
        dist_ev = max(events / total_ev, self.eps)
        dist_nev = max(non_events / total_nev, self.eps)
        return float(np.log(dist_ev / dist_nev))

    @staticmethod
    def _iv_bin(events: int, non_events: int, total_ev: int, total_nev: int, woe: float) -> float:
        return float((events / total_ev - non_events / total_nev) * woe)

    @staticmethod
    def iv_strength(iv: float) -> str:
        if iv < 0.02:
            return "Useless"
        if iv < 0.10:
            return "Weak"
        if iv < 0.30:
            return "Medium"
        if iv < 0.50:
            return "Strong"
        if iv < 1.00:
            return "Very Strong"
        return "SUSPICIOUS - Check Leakage"

    def fit(self, X: pd.DataFrame, y: pd.Series, verbose: bool = True) -> "WOEBinner":
        """Fit WOE bins strictly on training data."""
        y_arr = np.asarray(y, dtype=int)
        total_ev = int(y_arr.sum())
        total_nev = int(len(y_arr) - total_ev)
        if total_ev == 0 or total_nev == 0:
            raise ValueError("Target y must contain both events (1) and non-events (0).")

        self.bins_.clear()
        self.bin_labels_.clear()
        self.woe_maps_.clear()
        self.iv_.clear()
        self.bin_stats_.clear()
        self.cat_feats_.clear()

        if verbose:
            print(f"Fitting WOEBinner on {len(X):,} training rows | Default rate: {y_arr.mean():.4%}")

        for feat in X.columns:
            is_num = pd.api.types.is_numeric_dtype(X[feat])
            if is_num:
                stats, woe_map, edges, labels, iv = self._fit_numeric(
                    X[feat], y_arr, feat, total_ev, total_nev
                )
            else:
                self.cat_feats_.add(feat)
                stats, woe_map, edges, labels, iv = self._fit_categorical(
                    X[feat], y_arr, feat, total_ev, total_nev
                )

            self.bins_[feat] = edges
            self.bin_labels_[feat] = labels
            self.woe_maps_[feat] = woe_map
            self.iv_[feat] = round(iv, 4)
            self.bin_stats_[feat] = stats

            if verbose:
                status = "KEEP" if iv >= self.iv_min else "DROP"
                warn = " *** CHECK LEAKAGE" if iv >= self.iv_suspicious else ""
                print(f"  [{status}] {feat:<25} IV={iv:.4f} ({self.iv_strength(iv)}){warn}")

        self.selected_feats_ = [f for f, iv in self.iv_.items() if iv >= self.iv_min]
        self.is_fitted_ = True
        if verbose:
            print(f"Selected {len(self.selected_feats_)}/{len(X.columns)} features (IV >= {self.iv_min})")
        return self

    def _fit_numeric(
        self, series: pd.Series, y_arr: np.ndarray, feat: str, total_ev: int, total_nev: int
    ) -> Tuple[pd.DataFrame, Dict[str, float], np.ndarray, List[str], float]:
        vals = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
        miss_mask = np.isnan(vals)
        clean_vals = vals[~miss_mask]
        clean_y = y_arr[~miss_mask]

        n_unique = len(np.unique(clean_vals))
        n_bins = min(self.max_bins, max(n_unique, 2))
        try:
            _, edges = pd.qcut(clean_vals, q=n_bins, duplicates="drop", retbins=True)
        except Exception:
            _, edges = pd.cut(clean_vals, bins=n_bins, retbins=True)

        edges = np.asarray(edges, dtype=float)
        edges[0] = -np.inf
        edges[-1] = np.inf

        bin_idx = np.searchsorted(edges[1:-1], clean_vals, side="left")
        stats = []
        woe_map: Dict[str, float] = {}
        labels: List[str] = []

        for i in range(len(edges) - 1):
            lo, hi = edges[i], edges[i + 1]
            mask = bin_idx == i
            n = int(mask.sum())
            ev = int(clean_y[mask].sum()) if n > 0 else 0
            nev = n - ev
            er = ev / n if n > 0 else 0.0
            woe = self._woe(ev, nev, total_ev, total_nev)
            iv_b = self._iv_bin(ev, nev, total_ev, total_nev, woe)
            lbl = f"({lo:.4g}, {hi:.4g}]"
            labels.append(lbl)
            woe_map[lbl] = woe
            stats.append(
                {
                    "feature": feat,
                    "bin": lbl,
                    "n": n,
                    "pct": round(n / len(y_arr) * 100, 2),
                    "events": ev,
                    "non_events": nev,
                    "event_rate": round(er, 4),
                    "woe": round(woe, 4),
                    "iv_bin": round(iv_b, 4),
                    "is_missing": False,
                }
            )

        if miss_mask.any():
            n = int(miss_mask.sum())
            ev = int(y_arr[miss_mask].sum())
            nev = n - ev
            er = ev / n
            woe = self._woe(ev, nev, total_ev, total_nev)
            iv_b = self._iv_bin(ev, nev, total_ev, total_nev, woe)
            woe_map[self.missing_label] = woe
            stats.append(
                {
                    "feature": feat,
                    "bin": self.missing_label,
                    "n": n,
                    "pct": round(n / len(y_arr) * 100, 2),
                    "events": ev,
                    "non_events": nev,
                    "event_rate": round(er, 4),
                    "woe": round(woe, 4),
                    "iv_bin": round(iv_b, 4),
                    "is_missing": True,
                }
            )

        iv_total = float(sum(r["iv_bin"] for r in stats))
        return pd.DataFrame(stats), woe_map, edges, labels, iv_total

    def _fit_categorical(
        self, series: pd.Series, y_arr: np.ndarray, feat: str, total_ev: int, total_nev: int
    ) -> Tuple[pd.DataFrame, Dict[str, float], None, List[str], float]:
        norm = self._normalize_cat(series, self.missing_label)
        miss_mask = (norm == self.missing_label).to_numpy()
        min_n = max(1, int(len(norm) * self.min_bin_size))

        counts = norm[~miss_mask].value_counts()
        common = counts[counts >= min_n].index.tolist()
        rare = set(counts[counts < min_n].index.tolist())

        groups: Dict[str, np.ndarray] = {c: (norm == c).to_numpy() for c in common}
        if rare:
            groups["OTHER"] = norm.isin(rare).to_numpy()

        stats = []
        woe_map: Dict[str, float] = {}
        labels = list(groups.keys())

        for cat, mask in groups.items():
            n = int(mask.sum())
            if n == 0:
                continue
            ev = int(y_arr[mask].sum())
            nev = n - ev
            er = ev / n
            woe = self._woe(ev, nev, total_ev, total_nev)
            iv_b = self._iv_bin(ev, nev, total_ev, total_nev, woe)
            woe_map[cat] = woe
            stats.append(
                {
                    "feature": feat,
                    "bin": cat,
                    "n": n,
                    "pct": round(n / len(y_arr) * 100, 2),
                    "events": ev,
                    "non_events": nev,
                    "event_rate": round(er, 4),
                    "woe": round(woe, 4),
                    "iv_bin": round(iv_b, 4),
                    "is_missing": False,
                }
            )

        if miss_mask.any():
            n = int(miss_mask.sum())
            ev = int(y_arr[miss_mask].sum())
            nev = n - ev
            er = ev / n
            woe = self._woe(ev, nev, total_ev, total_nev)
            iv_b = self._iv_bin(ev, nev, total_ev, total_nev, woe)
            woe_map[self.missing_label] = woe
            stats.append(
                {
                    "feature": feat,
                    "bin": self.missing_label,
                    "n": n,
                    "pct": round(n / len(y_arr) * 100, 2),
                    "events": ev,
                    "non_events": nev,
                    "event_rate": round(er, 4),
                    "woe": round(woe, 4),
                    "iv_bin": round(iv_b, 4),
                    "is_missing": True,
                }
            )

        iv_total = float(sum(r["iv_bin"] for r in stats))
        return pd.DataFrame(stats), woe_map, None, labels, iv_total

    def transform(self, X: pd.DataFrame, features: Optional[List[str]] = None) -> pd.DataFrame:
        """Vectorized WOE transformation using learned training bins."""
        if not self.is_fitted_:
            raise RuntimeError("WOEBinner must be fitted before calling transform().")

        use_feats = features if features is not None else self.selected_feats_
        out = pd.DataFrame(index=X.index)

        for feat in use_feats:
            if feat not in X.columns:
                raise KeyError(f"Expected feature '{feat}' not found in input DataFrame.")
            woe_map = self.woe_maps_[feat]
            fallback = woe_map.get("OTHER", woe_map.get(self.missing_label, 0.0))

            if feat in self.cat_feats_:
                norm = self._normalize_cat(X[feat], self.missing_label)
                out[f"{feat}_WOE"] = norm.map(woe_map).fillna(fallback).astype(float)
            else:
                edges = self.bins_[feat]
                labels = self.bin_labels_[feat]
                woe_lookup = np.array([woe_map[lbl] for lbl in labels], dtype=float)
                vals = pd.to_numeric(X[feat], errors="coerce").to_numpy(dtype=float)
                miss_mask = np.isnan(vals)
                res = np.empty(len(vals), dtype=float)
                if (~miss_mask).any():
                    idx = np.searchsorted(edges[1:-1], vals[~miss_mask], side="left")
                    res[~miss_mask] = woe_lookup[idx]
                if miss_mask.any():
                    res[miss_mask] = woe_map.get(self.missing_label, 0.0)
                out[f"{feat}_WOE"] = res

        return out

    def fit_transform(self, X: pd.DataFrame, y: pd.Series, verbose: bool = True) -> pd.DataFrame:
        return self.fit(X, y, verbose=verbose).transform(X)

    def get_iv_summary(self) -> pd.DataFrame:
        """Return IV table sorted descending with monotonicity diagnostics."""
        rows = []
        for feat, iv in self.iv_.items():
            stats = self.bin_stats_[feat]
            non_miss = stats[~stats["is_missing"]]
            if feat in self.cat_feats_ or len(non_miss) < 2:
                mono = "N/A (Categorical)" if feat in self.cat_feats_ else "Single Bin"
            else:
                diffs = np.diff(non_miss["event_rate"].values)
                if np.all(diffs >= -1e-9):
                    mono = "Monotonic Increasing"
                elif np.all(diffs <= 1e-9):
                    mono = "Monotonic Decreasing"
                else:
                    n_reversals = int(np.sum(np.diff(np.sign(diffs)) != 0))
                    mono = f"Non-Monotonic ({n_reversals} reversal(s))"
            rows.append(
                {
                    "feature": feat,
                    "type": "Categorical" if feat in self.cat_feats_ else "Numeric",
                    "n_bins": int(len(stats)),
                    "iv": round(iv, 4),
                    "strength": self.iv_strength(iv),
                    "selected": iv >= self.iv_min,
                    "monotonicity": mono,
                }
            )
        return pd.DataFrame(rows).sort_values("iv", ascending=False).reset_index(drop=True)

    def get_bin_stats(self, feature: str) -> pd.DataFrame:
        if feature not in self.bin_stats_:
            raise KeyError(f"Feature '{feature}' not found in WOEBinner.")
        return self.bin_stats_[feature].copy()

    def save(self, path: Union[str, Path]) -> None:
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: Union[str, Path]) -> "WOEBinner":
        return joblib.load(path)


# Alias for backward compatibility with standard scorecard naming
BinningMaster = WOEBinner
