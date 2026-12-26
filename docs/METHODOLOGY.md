# Methodology, Audit Tables & Sensitivity Analysis

Detailed technical documentation and full audit tables supporting the [Retail Credit Risk & Underwriting Decision Engine](../README.md). Every table below matches the generated files in `reports/`.

---

## 1. Data Hygiene, Leakage Audit & Chronological OOT Split

- **Source Extract:** [Lending Club Loan Granting Model Dataset (Zenodo 11295916)](https://zenodo.org/records/11295916) — `1,347,681` finished loans (`Jun 2007 – Dec 2018`, `15` columns).
- **Column Audit (`reports/01_column_audit.csv`):** The automated audit in `src/data_pipeline.py` checks for post-approval repayment fields (`recoveries`, `total_pymnt`, `out_prncp`, etc.) and lender-assigned risk proxies (`grade`, `sub_grade`, `int_rate`). None of those columns are present in this pre-curated extract.
  - **Dropped (`ID_OR_TEXT`):** `id`, `zip_code`, `title`, `desc`.
  - **Excluded by choice (`EXCLUDED_BY_CHOICE`):**
    - `addr_state` — removed on fair-lending grounds after an earlier pre-removal model audit (`reports/07_pre_removal_addr_state_audit.csv`) showed state ranked in the top-3 risk drivers for **6,817 of 49,382 adverse OOT cases (13.80%)**. Under the final monotonic XGBoost setup, removing `addr_state` lowered 2017 Mature OOT KS by `0.0082` (`0.2597 → 0.2515`, Variant 3 to Variant 4), a simpler and more defensible choice than suppressing an active feature from adverse-action notices.
    - `experience_c` — dropped as near-constant (`1` for `1,347,656` loans vs. `0` for `25` loans; IV = `0.0000`).
- **`dti_n` Outlier Handling:** `38` sentinel rows with `dti_n == 999` (`1` Train, `8` Val, `29` OOT) are treated as missing and imputed with the **Train median (`17.60`)** inside `FeaturePreprocessor`. Another `495` rows with `dti_n > 100` (`33` Train, `56` Val, `406` OOT; range `100.04–991.57`) are documented and retained without deletion.

| Split | Date Range (`issue_d`) | Rows (`N`) | Defaults | Default Rate | Role |
|---|---|---:|---:|---:|---|
| **Train (70%)** | `2007-06` to `2016-04` | 943,376 | 176,347 | 18.69% | WOE binning, model training, medians/vocabularies |
| **Validation (15%)** | `2016-04` to `2017-02` | 202,152 | 50,228 | 24.85% | Early stopping, Isotonic calibration, thresholds, policy selection |
| **OOT Test (15%)** | `2017-02` to `2018-12` | 202,153 | 42,674 | 21.11% | Held out from training and tuning |
| *— Mature OOT (Main View)* | *`2017-02` to `2017-12`* | *145,993* | *33,828* | *23.17%* | *Excludes immature 2018 right-censored loans* |

- **Split Granularity, Point-in-Time Caveat & Validation Reuse:** Rows are sorted chronologically by month (`issue_d`), so boundary months (`2016-04` and `2017-02`) appear in two adjacent splits. Training uses final settled loan outcomes that were not all known at the `2016-04` training cutoff date, so this is a chronological origination split rather than a true point-in-time backtest. Validation (`2016-04` to `2017-02`) is reused for XGBoost early stopping, Isotonic calibration, threshold fitting, and operational tier selection.

---

## 2. 4-Way Model Ablation & Monotonic Constraints (`scripts/ablation.py` → `reports/04_model_ablation.csv`)

Reproduced directly from the raw CSV using the exact main-pipeline split, preprocessing (`experience_c` excluded, `dti_n == 999` imputed with Train median), XGBoost monotonic constraints (`fico_n: -1, revenue: -1, dti_n: +1, loan_amnt: +1, loan_to_revenue: +1`), and Validation-only Isotonic calibration:

| Variant | Features | Val Cal KS | Val Cal AUC | 2017 OOT Raw Brier / ECE | 2017 OOT Cal KS | 2017 OOT Cal AUC | 2017 OOT Cal Brier / ECE |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1. With `addr_state` + `spw=4.35` | 9 | 0.2440 | 0.6712 | 0.2147 / 0.2177 | 0.2592 | 0.6808 | 0.1650 / 0.0047 |
| 2. Without `addr_state` (`spw=4.35`) | 8 | 0.2359 | 0.6666 | 0.2162 / 0.2195 | 0.2516 | 0.6757 | 0.1657 / 0.0052 |
| 3. Without `scale_pos_weight` (`spw=1.0`) | 9 | 0.2432 | 0.6712 | 0.1688 / 0.0572 | 0.2597 | 0.6806 | 0.1650 / 0.0047 |
| **4. Without both (Adopted: no `addr_state`, `spw=1.0`)** | **8** | **0.2362** | **0.6664** | **0.1694 / 0.0571** | **0.2515** | **0.6754** | **0.1658 / 0.0050** |

- **Monotonic Constraints:** Adding XGBoost monotonic constraints (`fico_n -1, revenue -1, dti_n +1, loan_amnt +1, loan_to_revenue +1`) eliminated non-monotonic PD jumps (previously `8.2%` on `+10%` income and `17.4%` on `-10%` loan amount) so improving any numeric risk factor **never increases** calibrated PD (flat steps are possible due to Isotonic calibration). The KS cost was `-0.0005` on Validation (`0.2367 → 0.2362`) and `-0.0016` on 2017 Mature OOT (`0.2531 → 0.2515`), while 2017 OOT ECE improved from `0.0055` to `0.0050`. These constraints apply **only to XGBoost**; the separate LR Scorecard's `loan_amnt` bins still have 4 reversals and do not make the underwriting decision.
- Removing `scale_pos_weight` left Validation and 2017 OOT ranking almost unchanged while cutting raw 2017 OOT ECE nearly 4× (`0.2177 → 0.0571`). Isotonic calibration on Validation further reduces 2017 OOT ECE to `0.0050`.
- Removing `addr_state` (Variant 3 → Variant 4) lowered 2017 Mature OOT KS by `0.0082` (`0.2597 → 0.2515`).

---

## 3. OOT Model Performance, Score Bands & Swap-Set Analysis

### Mature OOT (≤ Dec 2017, Main View) vs. Full OOT (`reports/06_oot_maturity_comparison.csv`)

Because this dataset contains **only finished loans** (`Fully Paid` or `Charged Off`), 2018 originations are heavily right-censored (observed default drops to `1.48%` in Nov 2018 and `1.04%` in Dec 2018 while predicted PD stays `~20%`). Note that 36- and 60-month loans from 2017 and Validation may also be partly immature, so true population calibration cannot be confirmed without live active-loan snapshots.

| OOT View | Model | Loans (`N`) | Observed DR | Mean Pred PD | KS | ROC-AUC | Brier | ECE |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Mature OOT (≤ 2017-12) ★** | **LR Scorecard (Calibrated)** | 145,993 | 23.17% | 23.40% | **0.2316** | **0.6622** | 0.1675 | **0.0039** |
| **Mature OOT (≤ 2017-12) ★** | **XGBoost Challenger (Isotonic)** | 145,993 | 23.17% | 23.62% | **0.2515** | **0.6754** | **0.1658** | **0.0050** |
| Full OOT (`2017-02` – `2018-12`) | LR Scorecard (Calibrated) | 202,153 | 21.11% | 22.87% | 0.2338 `[0.2287, 0.2390]` | 0.6625 `[0.6596, 0.6652]` | 0.1577 | 0.0177 |
| Full OOT (`2017-02` – `2018-12`) | XGBoost Challenger (Isotonic) | 202,153 | 21.11% | 23.20% | 0.2564 | 0.6779 | 0.1560 | 0.0209 |
| Full OOT (`2017-02` – `2018-12`) | Raw XGBoost (`spw=1.0`) | 202,153 | 21.11% | 17.14% | 0.2566 | 0.6779 | 0.1573 | 0.0398 |

*(Full-OOT 95% bootstrap confidence intervals resample all `202,153` rows.)*

### Full OOT CIBIL-Style Score Bands (`reports/03_score_band_analysis.csv`)

| Score Band | 500–550 | 550–600 | 600–650 | 650–700 | 700–750 | 750–800 | 800–900 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Loans (Share %)** | 1,949 (0.96%) | 16,476 (8.15%) | 42,064 (20.81%) | 61,255 (30.30%) | 45,340 (22.43%) | 22,687 (11.22%) | 12,382 (6.13%) |
| **Observed DR (%)** | **48.95%** | **39.92%** | **29.49%** | **21.34%** | **14.83%** | **9.68%** | **6.02%** |

### Swap-Set Analysis at 85% Approval Cutoff (`reports/04_swap_set_analysis.csv`, Full OOT)

| Segment | Loans | Share (%) | Observed Default Rate (%) |
|---|---:|---:|---:|
| Both Reject (High-Risk Consensus) | 25,260 | 12.50% | **39.55%** |
| **XGB Rejects / LR Approves (Swap-Out)** | 6,447 | 3.19% | **36.44%** |
| LR Rejects / XGB Approves (Swap-In) | 7,796 | 3.86% | **28.95%** |
| Both Approve (Low-Risk Consensus) | 162,650 | 80.46% | **17.26%** |

### Champion vs. Challenger Disagreement Audit (2017 Mature OOT)
- Across `145,993` loans in 2017 Mature OOT, calibrated XGBoost and LR Scorecard PDs differ by `> 15 pp` on **`1,105` loans (`0.76%`)**, which have an observed default rate of **`45.25%`**.
- In **`1,104` loans (`0.76%`)** where XGBoost is >15 pp higher, XGBoost was much closer to actual default (`43.8%` predicted vs. `45.2%` actual vs. `25.0%` scorecard).
- Only **`1` loan (`0.00%`)** had the scorecard >15 pp higher than XGBoost.

---

## 4. Underwriting Policy Economics, Margin & LGD Sensitivity

- **Policy Rule (`src/expected_loss.py`):** Decisions take the stricter of the PD limit and the ECL (`PD × EAD × LGD`) limit, frozen strictly on Validation (`reports/05_policy_thresholds.json`).
  - **Balanced ★ Cutoffs (Val 74/7/19):** `ECL Review ≥ $3,753.17`, `ECL Decline ≥ $4,421.70`, `PD Review ≥ 37.11%`, `PD Decline ≥ 40.53%`.
- **Assumptions (`config.yaml`):** `LGD = 60%`, `assumed_lifetime_margin = 20%` on repaid principal (dataset has no `int_rate` or `term`), `review_cost = $50/case`, and `review_recovery_eff = 0.0` (**`REVIEW` has no modelled loss-reduction benefit**). Expected cost uses `(1 - PD) × loan × margin`; backtested cost uses actual default outcomes.
- **Economic Framing:** With margin proportional to loan size, loan amount cancels out so the profit-optimal rule is a **pure PD cutoff** `margin / (margin + LGD) = 25.00%` (`Unconstrained`). `Balanced` was selected on Validation only among the three operational tiers (`Growth`, `Balanced`, `Conservative`) with a `>= 70%` approval floor as a **choice to limit large exposures**, not as the most profitable policy.
- **Period Dependence:** Which policy achieves higher backtested savings depends on the evaluation period. At 20% assumed margin, **`Balanced` (`$62.3M`) and `XGB-Cutoff` (`$62.1M`) show insufficient evidence of a difference at the 5% level on 2017 Mature OOT**, whereas **`XGB-Cutoff` leads `Balanced` on Full OOT (`$70.2M vs. $65.6M`)** because immature 2018 originations have artificially low observed defaults (which rewards higher approval volume ex-post).
- **Live Model-Scope Checks (Not in Backtests):** The live FastAPI `/score` service and Streamlit dashboard share a scope-check layer (`src/expected_loss.py`: `FICO < 660`, `income < $10,000`, `loan < $500` or `> $40,000`, or non-finite values rejected with HTTP `422 "outside model scope"`; `loan > 0.6 × income` escalates `APPROVE → REVIEW` with `trigger = "SCOPE"` while leaving `REVIEW` and `DECLINE` unchanged). Historical OOT backtests below do **not** apply these live scope checks: across Full OOT, **`982`** loans exceed `0.6 × income` and **`174`** of them (approved by `Balanced`) would move to `REVIEW`; for 2017 Mature OOT, **`36`** of **`201`** loans exceeding `0.6 × income` would move to `REVIEW`.

### Policy Comparison: Mature OOT (≤ Dec 2017) vs. Full OOT (`reports/05_policy_mature_vs_full.csv`, 20% Margin)

| Policy Tier | Mature Approve % | Mature Bad Rate | Mature Exp / Backtested Savings | Mature Exp / Backtested BE% | Full Approve % | Full Bad Rate | Full Exp / Backtested Savings | Full Exp / Backtested BE% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Approve-All** | 100.00% | 23.17% | `$0 / $0` | — | 100.00% | 21.11% | `$0 / $0` | — |
| **LR-Cutoff** | 86.39% | 20.29% | `$55.4M / $53.0M` | 44.5% / 43.1% | 87.21% | 18.52% | `$74.0M / $57.7M` | 44.8% / 38.1% |
| **XGB-Cutoff** | 85.32% | 19.85% | `$65.3M / $62.1M` | 45.8% / 44.2% | 85.71% | 18.02% | `$90.2M / $70.2M` | 45.9% / 38.8% |
| **Unconstrained** *(PD ≤ 25%)* | 59.45% | 15.75% | `$89.8M / $81.4M` | 33.2% / 31.8% | 60.94% | 14.24% | `$123.3M / $83.4M` | 33.3% / 28.6% |
| **Growth** *(Val 81/6/13)* | 82.33% | 19.93% | `$59.4M / $54.2M` | 39.7% / 37.6% | 82.30% | 18.05% | `$83.3M / $59.5M` | 39.4% / 32.9% |
| **Balanced ★** *(Val 74/7/19)* | **76.15%** | **18.91%** | **`$68.4M / $62.3M`** | **36.2% / 34.5%** | **76.35%** | **17.10%** | **`$95.3M / $65.6M`** | **36.0% / 30.3%** |
| **Conservative** *(Val 68/11/21)* | 70.16% | 18.02% | `$71.8M / $66.0M` | 36.2% / 34.7% | 70.56% | 16.27% | `$99.5M / $69.5M` | 35.9% / 30.5% |

### Single-Borrower Exposure Trade-Off & Paired Bootstrap CIs (`scripts/exposure_analysis.py` → `reports/05_exposure_comparison.csv`, `reports/05_exposure_bootstrap.csv`, 2017 Mature OOT)

Comparing `Balanced` (all non-declined loans: `76.15%` auto-approved + `6.18%` manual review = `82.33%`) against `XGB-Cutoff` (`PD < 37.11%`) and two Validation-calibrated PD-only rules: one matched to `Balanced`'s Validation non-decline **loan count** (`PD < 34.44%`), and one matched to `Balanced`'s Validation non-decline **principal** (`PD < 31.17%`):

| Policy (2017 Mature OOT, `N = 145,993`) | Non-Declined % | Principal (`$M`) | Realised Loss / `$100` Lent | P95 ECL (`$`) | P99 ECL (`$`) | Max ECL (`$`) | Backtested Savings (`$M`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **XGB-Cutoff** (Top-15% Benchmark) | 85.32% | `$1,636.4M` | `$12.69` | `$5,025` | `$6,764` | `$8,862` | `$62.09M` |
| **PD-Only (Matched Volume)** | 83.38% | `$1,584.0M` | `$12.46` | `$4,824` | `$6,484` | `$8,067` | `$65.38M` |
| **PD-Only (Matched Principal)** | 77.54% | `$1,434.1M` | **`$11.75`** | `$4,420` | `$6,120` | `$7,410` | **`$73.78M`** |
| **Balanced (Approve + Review)** | 82.33% | `$1,404.7M` | `$12.27` | **`$3,696`** | **`$4,256`** | **`$4,421`** | `$62.26M` |

#### Paired Bootstrap 95% CIs (`1,000` Resamples, 2017 Mature OOT Backtested Savings)

| Comparison | Resample Unit | Units | Point Diff (`$M`) | 95% CI (`$M`) | Excludes 0 (5%) |
|---|---|---:|---:|---:|---|
| **Balanced minus XGB-Cutoff** | Loan | 145,993 | `+$0.17M` | `[-$2.17M, +$2.35M]` | No |
| **Balanced minus XGB-Cutoff** | Month *(rough check)* | 11 | `+$0.17M` | `[-$1.99M, +$2.27M]` | No |
| **Balanced minus PD-Only (Matched Volume)** | Loan | 145,993 | **`-$3.12M`** | **`[-$5.48M, -$0.81M]`** | **Yes** |
| **Balanced minus PD-Only (Matched Volume)** | Month *(rough check)* | 11 | **`-$3.12M`** | **`[-$5.66M, -$0.71M]`** | **Yes** |
| **Balanced minus PD-Only (Matched Principal)** | Loan | 145,993 | **`-$11.52M`** | **`[-$13.69M, -$9.43M]`** | **Yes** |
| **Balanced minus PD-Only (Matched Principal)** | Month *(rough check)* | 11 | **`-$11.52M`** | **`[-$15.14M, -$7.58M]`** | **Yes** |

- **Exposure vs. Savings Trade-Off (By Design):** `Balanced`'s `$4,421.70` ECL decline cap roughly halves maximum single-loan expected loss (`$4,421` vs. `$7,410–$8,862` for PD-only rules) and cuts 99th-percentile ECL to `$4,256`, **but gives up statistically significant backtested savings versus both matched PD-only rules** (`-$3.12M` vs. volume-matched; `-$11.52M` vs. principal-matched, which also achieves a lower realised loss of `$11.75` per `$100` lent vs. `Balanced`'s `$12.27`).
- **Bootstrap Caveat:** Versus `XGB-Cutoff` (`+$0.17M`), there is **insufficient evidence of a difference at the 5% level**. Because 2017 Mature OOT spans only **11 origination months**, the monthly block bootstrap has a small number of clusters and serves only as a rough robustness check alongside the loan-level bootstrap.

### Margin Sensitivity — 2017 Mature OOT (`reports/05_margin_sensitivity_mature.csv`, Exp / Backtested `$M`)

| Policy Tier | 10% Margin | 15% Margin | 20% Margin | 25% Margin | 30% Margin | 35% Margin | Exp / Backtested BE% |
|---|---:|---:|---:|---:|---:|---:|---:|
| **XGB-Cutoff** | `$90.6 / $87.8` | `$78.0 / $74.9` | `$65.3 / $62.1` | `$52.7 / $49.3` | `$40.1 / $36.4` | `$27.4 / $23.6` | 45.8% / 44.2% |
| **Growth** | `$89.6 / $85.1` | `$74.5 / $69.7` | `$59.4 / $54.3` | `$44.3 / $38.8` | `$29.2 / $23.4` | `$14.1 / $8.0` | 39.7% / 37.6% |
| **Balanced ★** | `$110.7 / $105.3` | `$89.6 / $83.8` | `$68.5 / $62.3` | `$47.3 / $40.8` | `$26.2 / $19.3` | `$5.1 / -$2.2` | 36.2% / 34.5% |
| **Conservative** | `$116.1 / $111.1` | `$93.9 / $88.5` | `$71.8 / $66.0` | `$49.6 / $43.5` | `$27.4 / $21.0` | `$5.3 / -$1.5` | 36.2% / 34.7% |
| **Unconstrained** | `$157.7 / $150.3` | `$123.7 / $115.9` | `$89.8 / $81.4` | `$55.9 / $47.0` | `$22.0 / $12.5` | `-$12.0 / -$21.9` | 33.2% / 31.8% |

### Margin Sensitivity — Full OOT (`reports/05_margin_sensitivity.csv`, Exp / Backtested `$M`)

| Policy Tier | 10% Margin | 15% Margin | 20% Margin | 25% Margin | 30% Margin | 35% Margin | Exp / Backtested BE% |
|---|---:|---:|---:|---:|---:|---:|---:|
| **XGB-Cutoff** | `$125.0 / $107.5` | `$107.6 / $88.9` | `$90.2 / $70.3` | `$72.8 / $51.6` | `$55.4 / $33.0` | `$38.0 / $14.3` | 45.9% / 38.8% |
| **Growth** | `$126.4 / $105.5` | `$104.9 / $82.5` | `$83.4 / $59.5` | `$61.8 / $36.5` | `$40.3 / $13.5` | `$18.8 / -$9.5` | 39.4% / 32.9% |
| **Balanced ★** | `$155.0 / $129.0` | `$125.1 / $97.3` | `$95.3 / $65.6` | `$65.4 / $33.9` | `$35.6 / $2.2` | `$5.7 / -$29.5` | 36.0% / 30.3% |
| **Conservative** | `$161.9 / $135.7` | `$130.7 / $102.6` | `$99.5 / $69.5` | `$68.3 / $36.5` | `$37.1 / $3.4` | `$5.9 / -$29.7` | 35.9% / 30.5% |
| **Unconstrained** | `$215.8 / $180.9` | `$169.6 / $132.2` | `$123.3 / $83.4` | `$77.0 / $34.6` | `$30.7 / -$14.2` | `-$15.5 / -$62.9` | 33.3% / 28.6% |

### LGD Sensitivity (`reports/05_lgd_sensitivity.csv`, 20% Assumed Margin)

| Assumed LGD | 45% | **60% (Baseline)** | 75% | 90% |
|---|---:|---:|---:|---:|
| **Profit-Optimal Pure PD Cutoff (`margin / (margin + LGD)`)** | **30.77%** | **25.00%** | **21.05%** | **18.18%** |

---

## 5. Monitoring (PSI / CSI), Monthly Alerts & Explainability

- **Aggregate PSI (Train → Full OOT, `reports/06_psi_summary.csv`):** XGB Calibrated PD = `0.0372` (`GREEN`), ECL = `0.0524` (`GREEN`), LR Score = `0.0712` (`GREEN`). All feature CSIs `< 0.07` (`GREEN`, highest `loan_to_revenue = 0.0656`).
- **Monthly Alerts (`139` monthly cohorts, `243` total alerts, `reports/06_alert_by_split.csv`):**

| Period Group | RED Alerts | AMBER Alerts | Total | Primary Cause |
|---|---:|---:|---:|---|
| **Train (`2007–2011`)** | 54 | 98 | 152 | Early origination mix and small cohort sizes vs. `2016–2017` Validation baseline |
| **Train (`2012–2016`)** | 0 | 64 | 64 | All 51 months from `2012-01` to `2016-03` show a +4.1 to +10.3 pp calibration gap from calibrating on `24.85%` Validation vs. `18.69%` Train |
| **Validation (`2016–2017`)** | 0 | 0 | 0 | Reference baseline period |
| **OOT Test (`2017` Mature)** | 0 | 0 | 0 | Stable across all 11 monthly cohorts in 2017 |
| **OOT Test (`2018` Immature)** | 3 | 24 | 27 | Late-2018 right-censoring pulls observed DR down to `1–4%` vs. `~20%` predicted PD |

- **Decision-Aligned Explainability (`src/explainability.py`, `reports/07_reason_code_frequency.csv`):**
  - One shared TreeSHAP + exposure-limit explainer powers `scripts/07`, FastAPI `/score`, and Streamlit.
  - SHAP values are computed in raw XGBoost log-odds space (before Isotonic calibration). Only risk-increasing factors `>= 0.05` log-odds are shown (with fallback to the top positive factor so every `DECLINE`/`REVIEW` receives ≥1 reason; `APPROVE` returns `[]`).
  - Top customer-facing reasons on Full OOT: `ecl_exposure_limit` (`37,621`, `27.76%`), `loan_to_revenue` (`31,407`, `23.18%`), `fico_n` (`24,488`, `18.07%`), `dti_n` (`17,938`, `13.24%`), `purpose` (`10,040`, `7.41%`), `home_ownership_n` (`9,661`, `7.13%`).
  - `reports/03_scorecard_points_table.csv` is kept separately and explains the 300–900 LR Scorecard only.

---

## 6. Dataset Citation

- **Dataset:** Ariza-Garzón, M. J., Sanz-Guerrero, M., Arroyo Gallardo, J., & Lending Club (2024). *Lending Club loan dataset for granting models*. Zenodo. https://doi.org/10.5281/zenodo.11295916
- **Associated Research:**
  - Ariza-Garzón, M. J., Arroyo, J., Caparrini, A., & Segovia-Vargas, M. J. (2020). *Explainability of a Machine Learning Granting Scoring Model in Peer-to-Peer Lending*. IEEE Access, 8, 64873–64890.
  - Sanz-Guerrero, M., & Arroyo, J. (2024). *Credit Risk Meets Large Language Models: Building a Risk Indicator from Loan Descriptions in P2P Lending* (arXiv:2401.16458).
