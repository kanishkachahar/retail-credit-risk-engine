# Methodology, Audit Tables & Sensitivity Analysis

Detailed technical documentation and full audit tables supporting the [Retail Credit Risk & Underwriting Decision Engine](../README.md). Every table below matches the generated files in `reports/`.

---

## 1. Data Hygiene, Leakage Audit & Chronological OOT Split

- **Source Extract:** [Lending Club Loan Granting Model Dataset (Zenodo 11295916)](https://zenodo.org/records/11295916) — `1,347,681` finished loans (`Jun 2007 – Dec 2018`, `15` columns).
- **Column Audit (`reports/01_column_audit.csv`):** The automated audit in `src/data_pipeline.py` checks for post-approval repayment fields (`recoveries`, `total_pymnt`, `out_prncp`, etc.) and lender-assigned risk proxies (`grade`, `sub_grade`, `int_rate`). None of those columns are present in this pre-curated extract.
  - **Dropped (`ID_OR_TEXT`):** `id`, `zip_code`, `title`, `desc`.
  - **Excluded by choice (`EXCLUDED_BY_CHOICE`):**
    - `addr_state` — removed on fair-lending grounds after an earlier SHAP audit (`reports/07_pre_removal_addr_state_audit.csv`) showed state ranked in the top-3 risk drivers for **6,817 of 49,382 adverse OOT cases (13.80%)**. Removing it lowered 2017 Mature OOT KS by `0.0070` (`0.2601 → 0.2531`, Variant 3 to Variant 4), a simpler and more defensible choice than suppressing an active feature from adverse-action notices.
    - `experience_c` — dropped as near-constant (`1` for `1,347,656` loans vs. `0` for `25` loans; IV = `0.0000`).
- **`dti_n` Outlier Handling:** `38` sentinel rows with `dti_n == 999` (`1` Train, `8` Val, `29` OOT) are treated as missing and imputed with the **Train median (`17.60`)** inside `FeaturePreprocessor`. Another `495` rows with `dti_n > 100` (`33` Train, `56` Val, `406` OOT; range `100.04–991.57`) are documented and retained without deletion.

| Split | Date Range (`issue_d`) | Rows (`N`) | Defaults | Default Rate | Role |
|---|---|---:|---:|---:|---|
| **Train (70%)** | `2007-06` to `2016-04` | 943,376 | 176,347 | 18.69% | WOE binning, model training, medians/vocabularies |
| **Validation (15%)** | `2016-04` to `2017-02` | 202,152 | 50,228 | 24.85% | Early stopping, Isotonic calibration, thresholds, policy selection |
| **OOT Test (15%)** | `2017-02` to `2018-12` | 202,153 | 42,674 | 21.11% | Held out from training and tuning |
| *— Mature OOT (Main View)* | *`2017-02` to `2017-12`* | *145,993* | *33,828* | *23.17%* | *Excludes immature 2018 right-censored loans* |

- **Split Granularity & Validation Reuse:** Rows are sorted chronologically by month (`issue_d`), so boundary months (`2016-04` and `2017-02`) appear in two adjacent splits. Validation (`2016-04` to `2017-02`) is reused for XGBoost early stopping, Isotonic calibration, threshold fitting, and operational tier selection.

---

## 2. 4-Way Model Ablation (`scripts/ablation.py` → `reports/04_model_ablation.csv`)

Reproduced directly from the raw CSV using the exact main-pipeline split, preprocessing (`experience_c` excluded, `dti_n == 999` imputed with Train median), XGBoost hyperparameters, and Validation-only Isotonic calibration:

| Variant | Features | Val Cal KS | Val Cal AUC | 2017 OOT Raw Brier / ECE | 2017 OOT Cal KS | 2017 OOT Cal AUC | 2017 OOT Cal Brier / ECE |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1. With `addr_state` + `spw=4.35` | 9 | 0.2436 | 0.6713 | 0.2154 / 0.2200 | 0.2610 | 0.6816 | 0.1649 / 0.0050 |
| 2. Without `addr_state` (`spw=4.35`) | 8 | 0.2377 | 0.6672 | 0.2165 / 0.2209 | 0.2545 | 0.6770 | 0.1656 / 0.0053 |
| 3. Without `scale_pos_weight` (`spw=1.0`) | 9 | 0.2434 | 0.6713 | 0.1686 / 0.0557 | 0.2601 | 0.6815 | 0.1649 / 0.0052 |
| **4. Without both (Adopted: no `addr_state`, `spw=1.0`)** | **8** | **0.2367** | **0.6671** | **0.1692 / 0.0557** | **0.2531** | **0.6768** | **0.1656 / 0.0055** |

- Removing `scale_pos_weight` left Validation and 2017 OOT ranking almost unchanged while cutting raw 2017 OOT ECE nearly 4× (`0.2200 → 0.0557`). Isotonic calibration on Validation further reduces 2017 OOT ECE to `0.0055`.
- Removing `addr_state` (Variant 3 → Variant 4) lowered 2017 Mature OOT KS by `0.0070` (`0.2601 → 0.2531`).

---

## 3. OOT Model Performance, Score Bands & Swap-Set Analysis

### Mature OOT (≤ Dec 2017, Main View) vs. Full OOT (`reports/06_oot_maturity_comparison.csv`)

Because this dataset contains **only finished loans** (`Fully Paid` or `Charged Off`), 2018 originations are heavily right-censored (observed default drops to `1.48%` in Nov 2018 and `1.04%` in Dec 2018 while predicted PD stays `~20%`). Note that 36- and 60-month loans from 2017 and Validation may also be partly immature, so true population calibration cannot be confirmed without live active-loan snapshots.

| OOT View | Model | Loans (`N`) | Observed DR | Mean Pred PD | KS | ROC-AUC | Brier | ECE |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Mature OOT (≤ 2017-12) ★** | **LR Scorecard (Calibrated)** | 145,993 | 23.17% | 23.40% | **0.2316** | **0.6622** | 0.1675 | **0.0039** |
| **Mature OOT (≤ 2017-12) ★** | **XGBoost Challenger (Isotonic)** | 145,993 | 23.17% | 23.70% | **0.2531** | **0.6768** | **0.1656** | **0.0055** |
| Full OOT (`2017-02` – `2018-12`) | LR Scorecard (Calibrated) | 202,153 | 21.11% | 22.87% | 0.2338 `[0.2287, 0.2390]` | 0.6625 `[0.6596, 0.6652]` | 0.1577 | 0.0177 |
| Full OOT (`2017-02` – `2018-12`) | XGBoost Challenger (Isotonic) | 202,153 | 21.11% | 23.27% | 0.2576 | 0.6796 | 0.1558 | 0.0216 |
| Full OOT (`2017-02` – `2018-12`) | Raw XGBoost (`spw=1.0`) | 202,153 | 21.11% | 17.28% | 0.2591 | 0.6798 | 0.1570 | 0.0383 |

*(Full-OOT 95% bootstrap confidence intervals resample all `202,153` rows.)*

### Full OOT CIBIL-Style Score Bands (`reports/03_score_band_analysis.csv`)

| Score Band | 500–550 | 550–600 | 600–650 | 650–700 | 700–750 | 750–800 | 800–900 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Loans (Share %)** | 1,949 (0.96%) | 16,476 (8.15%) | 42,064 (20.81%) | 61,255 (30.30%) | 45,340 (22.43%) | 22,687 (11.22%) | 12,382 (6.13%) |
| **Observed DR (%)** | **48.95%** | **39.92%** | **29.49%** | **21.34%** | **14.83%** | **9.68%** | **6.02%** |

### Swap-Set Analysis at 85% Approval Cutoff (`reports/04_swap_set_analysis.csv`, Full OOT)

| Segment | Loans | Share (%) | Observed Default Rate (%) |
|---|---:|---:|---:|
| Both Reject (High-Risk Consensus) | 24,260 | 12.00% | **39.91%** |
| **XGB Rejects / LR Approves (Swap-Out)** | 6,912 | 3.42% | **36.37%** |
| LR Rejects / XGB Approves (Swap-In) | 8,796 | 4.35% | **29.17%** |
| Both Approve (Low-Risk Consensus) | 162,185 | 80.23% | **17.21%** |

### Champion vs. Challenger Disagreement Audit (2017 Mature OOT)
- Across `145,993` loans in 2017 Mature OOT, calibrated XGBoost and LR Scorecard PDs differ by `> 15 pp` on **`1,429` loans (`0.98%`)**, which have an observed default rate of **`42.41%`**.
- In **`1,394` loans (`0.95%`)** where XGBoost is >15 pp higher, XGBoost was much closer to actual default (`41%` predicted vs. `43%` actual vs. `22%` scorecard).
- In the remaining **`35` loans (`0.02%`)** where the scorecard is >15 pp higher, the sample is too small to conclude which model is better.

---

## 4. Underwriting Policy Economics, Margin & LGD Sensitivity

- **Policy Rule (`src/expected_loss.py`):** Decisions take the stricter of the PD limit and the ECL (`PD × EAD × LGD`) limit, frozen strictly on Validation (`reports/05_policy_thresholds.json`).
  - **Balanced ★ Cutoffs (Val 75/6/19):** `ECL Review ≥ $3,767.42`, `ECL Decline ≥ $4,390.81`, `PD Review ≥ 35.89%`, `PD Decline ≥ 38.88%`.
- **Assumptions (`config.yaml`):** `LGD = 60%`, `assumed_lifetime_margin = 20%` on repaid principal (dataset has no `int_rate` or `term`), `review_cost = $50/case`, and `review_recovery_eff = 0.0` (**`REVIEW` has no modelled loss-reduction benefit**). Expected cost uses `(1 - PD) × loan × margin`; backtested cost uses actual default outcomes.
- **Economic Framing:** With margin proportional to loan size, loan amount cancels out so the profit-optimal rule is a **pure PD cutoff** `margin / (margin + LGD) = 25.00%` (`Unconstrained`). `Balanced` was selected on Validation only among the three operational tiers (`Growth`, `Balanced`, `Conservative`) with a `>= 70%` approval floor as a **choice to limit large exposures**, not as the most profitable policy.
- **Period Dependence:** Which policy achieves higher actual savings depends on the evaluation period. At 20% assumed margin, **`Balanced` leads `XGB-Cutoff` on 2017 Mature OOT (`$62.8M vs. $60.0M`)**, whereas **`XGB-Cutoff` leads `Balanced` on Full OOT (`$68.6M vs. $66.3M`)** because immature 2018 originations have artificially low observed defaults (which rewards higher approval volume ex-post).
- **Live Model-Scope Checks (Not in Backtests):** The live FastAPI `/score` service and Streamlit dashboard share a scope-check layer (`src/expected_loss.py`: `FICO < 660`, `income < $10,000`, `loan < $500` or `> $40,000`, or non-finite values rejected with HTTP `422 "outside model scope"`; `loan > 0.6 × income` escalates `APPROVE → REVIEW` with `trigger = "SCOPE"` while leaving `REVIEW` and `DECLINE` unchanged). Historical OOT backtests below do **not** apply these live scope checks: across Full OOT, **`982`** loans exceed `0.6 × income` and **`173`** of them (approved by `Balanced`) would move to `REVIEW`; for 2017 Mature OOT, **`38`** of **`201`** loans exceeding `0.6 × income` would move to `REVIEW`.

### Policy Comparison: Mature OOT (≤ Dec 2017) vs. Full OOT (`reports/05_policy_mature_vs_full.csv`, 20% Margin)

| Policy Tier | Mature Approve % | Mature Bad Rate | Mature Exp / Act Savings | Mature Exp / Act BE% | Full Approve % | Full Bad Rate | Full Exp / Act Savings | Full Exp / Act BE% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Approve-All** | 100.00% | 23.17% | `$0 / $0` | — | 100.00% | 21.11% | `$0 / $0` | — |
| **LR-Cutoff** | 86.39% | 20.29% | `$54.9M / $53.0M` | 44.2% / 43.1% | 87.21% | 18.52% | `$72.5M / $57.7M` | 44.2% / 38.1% |
| **XGB-Cutoff** | 85.77% | 19.97% | `$63.8M / $60.0M` | 46.2% / 44.1% | 86.23% | 18.12% | `$86.7M / $68.6M` | 46.0% / 39.3% |
| **Unconstrained** *(PD ≤ 25%)* | 59.69% | 15.69% | `$90.1M / $82.2M` | 33.5% / 32.1% | 61.08% | 14.16% | `$122.6M / $84.8M` | 33.4% / 28.8% |
| **Growth** *(Val 81/6/13)* | 82.15% | 19.87% | `$58.8M / $54.8M` | 39.5% / 37.9% | 82.18% | 18.00% | `$81.2M / $59.9M` | 38.9% / 33.2% |
| **Balanced ★** *(Val 75/6/19)* | **76.26%** | **18.96%** | **`$68.5M / $62.8M`** | **36.1% / 34.5%** | **76.38%** | **17.14%** | **`$94.1M / $66.3M`** | **35.6% / 30.4%** |
| **Conservative** *(Val 68/11/21)* | 69.83% | 17.91% | `$71.9M / $65.9M` | 36.1% / 34.5% | 70.19% | 16.16% | `$98.5M / $69.4M` | 35.7% / 30.4% |

### Margin Sensitivity — 2017 Mature OOT (`reports/05_margin_sensitivity_mature.csv`, Exp / Act `$M`)

| Policy Tier | 10% Margin | 15% Margin | 20% Margin | 25% Margin | 30% Margin | 35% Margin | Exp / Act BE% |
|---|---:|---:|---:|---:|---:|---:|---:|
| **XGB-Cutoff** | `$88.2 / $84.9` | `$76.0 / $72.4` | `$63.8 / $60.0` | `$51.6 / $47.6` | `$39.4 / $35.1` | `$27.2 / $22.7` | 46.2% / 44.1% |
| **Growth** | `$88.9 / $85.4` | `$73.8 / $70.1` | `$58.8 / $54.8` | `$43.7 / $39.5` | `$28.6 / $24.1` | `$13.6 / $8.8` | 39.5% / 37.9% |
| **Balanced ★** | `$111.1 / $106.1` | `$89.8 / $84.5` | `$68.5 / $62.8` | `$47.3 / $41.2` | `$26.0 / $19.6` | `$4.7 / -$2.1` | 36.1% / 34.5% |
| **Conservative** | `$116.6 / $111.3` | `$94.2 / $88.6` | `$71.9 / $65.9` | `$49.6 / $43.2` | `$27.3 / $20.5` | `$4.9 / -$2.3` | 36.1% / 34.5% |
| **Unconstrained** | `$156.9 / $150.0` | `$123.5 / $116.1` | `$90.1 / $82.2` | `$56.6 / $48.2` | `$23.2 / $14.3` | `-$10.3 / -$19.7` | 33.5% / 32.1% |

### Margin Sensitivity — Full OOT (`reports/05_margin_sensitivity.csv`, Exp / Act `$M`)

| Policy Tier | 10% Margin | 15% Margin | 20% Margin | 25% Margin | 30% Margin | 35% Margin | Exp / Act BE% |
|---|---:|---:|---:|---:|---:|---:|---:|
| **XGB-Cutoff** | `$120.0 / $104.2` | `$103.3 / $86.4` | `$86.7 / $68.6` | `$70.0 / $50.9` | `$53.4 / $33.1` | `$36.8 / $15.3` | 46.0% / 39.3% |
| **Growth** | `$124.1 / $105.5` | `$102.7 / $82.7` | `$81.2 / $60.0` | `$59.8 / $37.2` | `$38.3 / $14.4` | `$16.9 / -$8.4` | 38.9% / 33.2% |
| **Balanced ★** | `$154.3 / $130.0` | `$124.2 / $98.1` | `$94.1 / $66.3` | `$64.0 / $34.5` | `$33.9 / $2.6` | `$3.8 / -$29.2` | 35.6% / 30.4% |
| **Conservative** | `$161.4 / $136.0` | `$129.9 / $102.7` | `$98.5 / $69.4` | `$67.0 / $36.1` | `$35.5 / $2.8` | `$4.1 / -$30.4` | 35.7% / 30.4% |
| **Unconstrained** | `$214.1 / $181.1` | `$168.4 / $133.0` | `$122.6 / $84.9` | `$76.9 / $36.7` | `$31.1 / -$11.4` | `-$14.6 / -$59.5` | 33.4% / 28.8% |

### LGD Sensitivity (`reports/05_lgd_sensitivity.csv`, 20% Assumed Margin)

| Assumed LGD | 45% | **60% (Baseline)** | 75% | 90% |
|---|---:|---:|---:|---:|
| **Profit-Optimal Pure PD Cutoff (`margin / (margin + LGD)`)** | **30.77%** | **25.00%** | **21.05%** | **18.18%** |

---

## 5. Monitoring (PSI / CSI), Monthly Alerts & Explainability

- **Aggregate PSI (Train → Full OOT, `reports/06_psi_summary.csv`):** XGB Calibrated PD = `0.0309` (`GREEN`), ECL = `0.0515` (`GREEN`), LR Score = `0.0712` (`GREEN`). All feature CSIs `< 0.07` (`GREEN`, highest `loan_to_revenue = 0.0656`).
- **Monthly Alerts (`139` monthly cohorts, `235` total alerts, `reports/06_alert_by_split.csv`):**

| Period Group | RED Alerts | AMBER Alerts | Total | Primary Cause |
|---|---:|---:|---:|---|
| **Train (`2007–2011`)** | 49 | 98 | 147 | Early origination mix and small cohort sizes vs. `2016–2017` Validation baseline |
| **Train (`2012–2016`)** | 0 | 63 | 63 | All 51 months from `2012-01` to `2016-03` show a +4 to +10 pp calibration gap from calibrating on `24.85%` Validation vs. `18.69%` Train |
| **Validation (`2016–2017`)** | 0 | 0 | 0 | Reference baseline period |
| **OOT Test (`2017` Mature)** | 0 | 0 | 0 | Stable across all 11 monthly cohorts in 2017 |
| **OOT Test (`2018` Immature)** | 3 | 22 | 25 | Late-2018 right-censoring pulls observed DR down to `1–4%` vs. `~20%` predicted PD |

- **Decision-Aligned Explainability (`src/explainability.py`, `reports/07_reason_code_frequency.csv`):**
  - One shared TreeSHAP + exposure-limit explainer powers `scripts/07`, FastAPI `/score`, and Streamlit.
  - SHAP values are computed in raw XGBoost log-odds space (before Isotonic calibration). Only risk-increasing factors `>= 0.05` log-odds are shown (with fallback to the top positive factor so every `DECLINE`/`REVIEW` receives ≥1 reason; `APPROVE` returns `[]`).
  - Top customer-facing reasons on Full OOT: `ecl_exposure_limit` (`37,942`, `27.64%`), `loan_to_revenue` (`29,771`, `21.69%`), `fico_n` (`24,318`, `17.71%`), `dti_n` (`17,726`, `12.91%`), `home_ownership_n` (`9,751`, `7.10%`), `purpose` (`9,711`, `7.07%`).
  - `reports/03_scorecard_points_table.csv` is kept separately and explains the 300–900 LR Scorecard only.

---

## 6. Dataset Citation

- **Dataset:** Ariza-Garzón, M. J., Sanz-Guerrero, M., Arroyo Gallardo, J., & Lending Club (2024). *Lending Club loan dataset for granting models*. Zenodo. https://doi.org/10.5281/zenodo.11295916
- **Associated Research:**
  - Ariza-Garzón, M. J., Arroyo, J., Caparrini, A., & Segovia-Vargas, M. J. (2020). *Explainability of a Machine Learning Granting Scoring Model in Peer-to-Peer Lending*. IEEE Access, 8, 64873–64890.
  - Sanz-Guerrero, M., & Arroyo, J. (2024). *Credit Risk Meets Large Language Models: Building a Risk Indicator from Loan Descriptions in P2P Lending* (arXiv:2401.16458).
