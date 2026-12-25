# Retail Credit Risk & Underwriting Decision Engine

**Author:** [Kanishka Chahar](https://github.com/kanishkachahar)  
**Dataset:** [Lending Club Loan Granting Model Dataset (Zenodo 11295916)](https://zenodo.org/records/11295916) — **1,347,681 loans** (Jun 2007 – Dec 2018)

---

## Overview

Consumer lenders must estimate default probability accurately and control single-borrower dollar exposure before disbursing funds. This repository implements an end-to-end **Retail Credit Risk & Underwriting Decision Engine**:
- **Interpretable WOE/IV Logistic Scorecard (300–900 CIBIL-style scale)** with portfolio-anchored PDO scaling, Isotonic calibration, and an auditable scorecard-only points table
- **Calibrated XGBoost Challenger** (`8` clean features, `scale_pos_weight = 1.0`, Isotonic calibration on Validation) benchmarked via 4-way ablation and Swap-Set Analysis
- **2D Underwriting Decision Engine (`PD Cap + ECL Cap`)** across `Growth`, `Balanced` *(chosen to limit large single-borrower exposures)*, and `Conservative` tiers, with lifetime-margin & LGD sensitivity analysis
- **Governance & Drift Monitoring** across **139 monthly cohorts** (`PSI`, `CSI`, Mature ≤ Dec 2017 vs. Full OOT comparison, and Train/OOT alert diagnostics)
- **Decision-Aligned TreeSHAP + Exposure-Limit Reason Codes** (`min_shap_log_odds = 0.05`, no hidden model features, `[]` for `APPROVE`)
- **FastAPI Real-Time `/score` Microservice** (with strict HTTP 422 validation) & **6-Tab Streamlit Dashboard** (including deterministic PD/LGD **Scenario Analysis**)

---

## Architecture & Engineering Decisions

1. **Leakage Audit, Feature Exclusions & Chronological OOT Split**
   - Our automated column audit (`src/data_pipeline.py`) checks for post-approval repayment columns (`recoveries`, `total_pymnt`, etc.) and lender-assigned proxies (`grade`, `sub_grade`, `int_rate`); **those columns are not present in this pre-curated Zenodo extract**.
   - During cleaning, only **`id`, `zip_code`, `title`, and `desc`** were dropped as ID/free-text columns, plus two features removed deliberately by choice:
     - **`addr_state`** — removed on **fair-lending grounds**: a pre-removal explainability audit (`reports/07_pre_removal_addr_state_audit.csv`, archived from the earlier model before `addr_state` was removed) showed `addr_state` ranked in the top-3 positive SHAP risk drivers for **6,817 of 49,382 adverse OOT cases (13.80%)**. Hiding a top model driver violates adverse-action accuracy, while disclosing state raises fair-lending concerns — so removing it from the model and accepting a small KS cost (about `0.007` on 2017 OOT: `0.2601 → 0.2531`, Variant 3 to Variant 4) is a simpler, more defensible choice.
     - **`experience_c`** — dropped as near-constant (`1` for `1,347,656` loans vs. `0` for `25` loans; IV = `0.0000`).
   - **`dti_n` Outlier Hygiene:** `38` placeholder rows with `dti_n == 999` (`1` Train, `8` Val, `29` OOT) are treated as missing and imputed with the **Train median (`17.60`)**; `495` other rows with `dti_n > 100` (`33` Train, `56` Val, `406` OOT; range `100.04–991.57`) are documented and retained without deletion.
   - **Chronological OOT Split (`issue_d`):**
     - **Train (70%):** `943,376` loans (`2007-06` – `2016-04`), Default Rate = `18.69%`
     - **Validation (15%):** `202,152` loans (`2016-04` – `2017-02`), Default Rate = `24.85%`
     - **OOT Test (15%):** `202,153` loans (`2017-02` – `2018-12`), Default Rate = `21.11%` *(Mature OOT ≤ `2017-12`: `145,993` loans, DR = `23.17%`)*

2. **4-Way Model Ablation (`scripts/ablation.py` → `reports/04_model_ablation.csv`)**

| Variant | Features | Val Cal KS | Val Cal AUC | 2017 OOT Cal KS | 2017 OOT Cal AUC | 2017 OOT Raw Brier / ECE | 2017 OOT Cal Brier / ECE |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1. With `addr_state` + `spw=4.35` | 9 | 0.2436 | 0.6713 | 0.2610 | 0.6816 | 0.2154 / 0.2200 | 0.1649 / 0.0050 |
| 2. Without `addr_state` (`spw=4.35`) | 8 | 0.2377 | 0.6672 | 0.2545 | 0.6770 | 0.2165 / 0.2209 | 0.1656 / 0.0053 |
| 3. Without `scale_pos_weight` (`spw=1.0`) | 9 | 0.2434 | 0.6713 | 0.2601 | 0.6815 | 0.1686 / 0.0557 | 0.1649 / 0.0052 |
| **4. Without both (Adopted: no `addr_state`, `spw=1.0`)** | **8** | **0.2367** | **0.6671** | **0.2531** | **0.6768** | **0.1692 / 0.0557** | **0.1656 / 0.0055** |

   - Removing `scale_pos_weight` left Validation/OOT ranking almost unchanged while eliminating the 2× raw PD inflation (raw OOT Brier improved from `0.2154 → 0.1692`, raw ECE from `0.2200 → 0.0557`). Isotonic calibration on Validation still aligns predicted PDs to the Validation base rate (2017 OOT ECE `0.0557 → 0.0055`).

---

## OOT Test Set Results

### Mature OOT (≤ Dec 2017, Main View) vs. Full OOT Period

Because the Zenodo extract contains **only finished loans** (`Fully Paid` or `Charged Off`), 2018 originations are heavily right-censored toward early prepayments (observed default drops to **1.48%** in Nov 2018 and **1.04%** in Dec 2018 while predicted PD stays ~20%). The main evaluation view focuses on loans issued through **Dec 2017**, shown beside the full OOT period. *(Caveat: 36- and 60-month loans from 2017 and Validation may also be partly immature.)*

| OOT View | Model | Loans (`N`) | Observed DR | Mean Pred PD | KS | ROC-AUC | Brier | ECE |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Mature OOT (≤ 2017-12) ★** | **LR Scorecard (Calibrated)** | 145,993 | 23.17% | 23.40% | **0.2316** | **0.6622** | 0.1675 | **0.0039** |
| **Mature OOT (≤ 2017-12) ★** | **XGBoost Challenger (Isotonic)** | 145,993 | 23.17% | 23.70% | **0.2531** | **0.6768** | **0.1656** | **0.0055** |
| Full OOT (`2017-02` – `2018-12`) | LR Scorecard (Calibrated) | 202,153 | 21.11% | 22.87% | 0.2338 `[0.2287, 0.2390]` | 0.6625 `[0.6596, 0.6652]` | 0.1577 | 0.0177 |
| Full OOT (`2017-02` – `2018-12`) | XGBoost Challenger (Isotonic) | 202,153 | 21.11% | 23.27% | 0.2576 | 0.6796 | 0.1558 | 0.0216 |
| Full OOT (`2017-02` – `2018-12`) | Raw XGBoost (`spw=1.0`) | 202,153 | 21.11% | 17.28% | 0.2591 | 0.6798 | 0.1570 | 0.0383 |

> *Calibration Note:* Calibration is strong on finished 2017 loans (XGBoost ECE = **0.0055**, LR ECE = **0.0039**), but Validation and 2017 may share the same finished-loans bias, so true population calibration cannot be confirmed without live active-loan snapshots. Full-OOT 95% bootstrap CIs resample all `202,153` rows.

### OOT CIBIL-Style Score Bands (LR Scorecard — 7 Populated Bands, Monotonic 8.1× Spread)

| Score Band | 500–550 | 550–600 | 600–650 | 650–700 | 700–750 | 750–800 | 800–900 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Loans (Share %)** | 1,952 (0.97%) | 16,477 (8.15%) | 42,063 (20.81%) | 61,260 (30.30%) | 45,340 (22.43%) | 22,680 (11.22%) | 12,381 (6.12%) |
| **Observed DR (%)** | **48.98%** | **39.92%** | **29.48%** | **21.34%** | **14.83%** | **9.68%** | **6.03%** |

### Swap-Set Analysis (85% Approval Cutoff on Full OOT)

| Segment | Loans | Share (%) | Observed Default Rate (%) |
|---|---:|---:|---:|
| Both Reject (High-Risk Consensus) | 24,260 | 12.00% | **39.91%** |
| **XGB Rejects / LR Approves (Swap-Out)** | 6,912 | 3.42% | **36.37%** |
| LR Rejects / XGB Approves (Swap-In) | 8,796 | 4.35% | **29.17%** |
| Both Approve (Low-Risk Consensus) | 162,185 | 80.23% | **17.21%** |

---

## Expected Credit Loss + Maximum PD Underwriting Tiers

- **Policy Rule (`ExpectedLossEngine.diagnose_policy_trigger`):** Stricter of the PD limit and the ECL (`PD × EAD × LGD`) limit, fitted strictly on Validation (`reports/05_policy_thresholds.json`).
  - **Balanced ★ Cutoffs (Val 75/6/19):** `ECL Review ≥ $3,767.42`, `ECL Decline ≥ $4,390.81`, `PD Review ≥ 35.89%`, `PD Decline ≥ 38.88%`.
- **Policy Selection & Role of `Balanced`:** `Balanced` was selected strictly on Validation **only among the three operational tiers** (`Growth`, `Balanced`, `Conservative`) with a `>= 70%` validation approval floor as a **choice to limit large single-borrower exposures**, not as the most profitable policy. With lifetime margin proportional to loan size (assumed **20%** on repaid principal; no `int_rate` or `term` in data), loan amount cancels out — so the profit-optimal rule is a **pure PD cutoff** `margin / (margin + LGD) = 25%` (`Unconstrained`). The ECL dollar cap acts strictly as an **exposure limit**.
- **Conservative Assumptions (`config.yaml`):** `LGD = 60%`, `assumed_lifetime_margin = 20%`, review cost = `\$50/case`, and `review_recovery_eff = 0.0` (**`REVIEW` has no modelled loss-reduction benefit**). Expected cost uses `(1 - PD) × loan × margin`; backtested cost uses actual outcomes.

#### Policy Comparison & Break-Even Margins: Mature OOT (≤ Dec 2017, Main) vs. Full OOT (20% Assumed Margin)

| Policy Tier | Mature Approve % | Mature Bad Rate | Mature Exp / Act Savings | Mature Exp / Act BE% | Full OOT Approve % | Full OOT Exp / Act Savings | Full OOT Exp / Act BE% |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Approve-All** (Baseline) | 100.00% | 23.17% | `$0 / $0` | — | 100.00% | `$0 / $0` | — |
| **LR-Cutoff** (Top-15% Benchmark) | 86.39% | 20.29% | `$54.9M / $53.0M` | 44.2% / 43.1% | 87.21% | `$72.5M / $57.7M` | 44.2% / 38.1% |
| **XGB-Cutoff** (Top-15% Benchmark) | 85.77% | 19.97% | `$63.8M / $60.0M` | 46.2% / 44.1% | 86.23% | `$86.7M / $68.6M` | 46.0% / 39.3% |
| **Unconstrained** *(Profit-Optimal PD ≤ 25%)* | 59.69% | 15.69% | `$90.1M / $82.2M` | 33.5% / 32.1% | 61.08% | `$122.6M / $84.8M` | 33.4% / 28.8% |
| **Growth** *(Val 81/6/13)* | 82.15% | 19.87% | `$58.8M / $54.8M` | 39.5% / 37.9% | 82.18% | `$81.2M / $59.9M` | 38.9% / 33.2% |
| **Balanced ★** *(Val 75/6/19 — Exposure Limit)* | **76.26%** | **18.96%** | **`$68.5M / $62.8M`** | **36.1% / 34.5%** | **76.38%** | **`$94.1M / $66.3M`** | **35.6% / 30.4%** |
| **Conservative** *(Val 68/11/21)* | 69.83% | 17.91% | `$71.9M / $65.9M` | 36.1% / 34.5% | 70.19% | `$98.5M / $69.4M` | 35.7% / 30.4% |

#### Lifetime Margin Sensitivity — Full OOT Expected Savings (`$M`)

| Policy Tier | 10% Margin | 15% Margin | 20% Margin | 25% Margin | 30% Margin | 35% Margin | Exp. BE% | Act. BE% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **XGB-Cutoff** | `$120.0M` | `$103.3M` | `$86.7M` | `$70.0M` | `$53.4M` | `$36.8M` | 46.0% | 39.3% |
| **Growth** | `$124.1M` | `$102.7M` | `$81.2M` | `$59.8M` | `$38.3M` | `$16.9M` | 38.9% | 33.2% |
| **Balanced ★** | `$154.3M` | `$124.2M` | `$94.1M` | `$64.0M` | `$33.9M` | `$3.8M` | 35.6% | 30.4% |
| **Conservative** | `$161.4M` | `$129.9M` | `$98.5M` | `$67.0M` | `$35.5M` | `$4.1M` | 35.7% | 30.4% |
| **Unconstrained** | `$214.1M` | `$168.4M` | `$122.6M` | `$76.9M` | `$31.1M` | `-$14.6M` | 33.4% | 28.8% |

#### LGD Sensitivity — Profit-Optimal Pure PD Cutoff (`margin / (margin + LGD)` at 20% Margin)

| Assumed LGD | 45% | **60% (Baseline)** | 75% | 90% |
|---|---:|---:|---:|---:|
| **Profit-Optimal PD Cutoff** | **30.77%** | **25.00%** | **21.05%** | **18.18%** |

---

## Monitoring (PSI / CSI), Alerts & Decision-Aligned Explainability

- **PSI (Train → Full OOT):** XGB Calibrated PD = **`0.0309`** (`GREEN`) | ECL = **`0.0515`** (`GREEN`) | LR Score = **`0.0712`** (`GREEN`). All feature CSIs `< 0.07` (`GREEN`).
- **Monthly Cohort Alerts (139 monthly windows, `235` total alerts):**

| Period Group | RED Alerts | AMBER Alerts | Total | Primary Cause |
|---|---:|---:|---:|---|
| **Train (`2007–2011`)** | **49** | **98** | **147** | Early origination mix and small cohort sizes vs. the `2016–2017` Validation baseline. |
| **Train (`2012–2016`)** | **0** | **63** | **63** | All 51 months from `2012-01` to `2016-03` show a **+4.1 to +10.0 pp calibration gap**, because calibration used Validation (`24.85%` DR) while Train had `18.69%` DR. |
| **Validation (`2016–2017`)** | **0** | **0** | **0** | Reference baseline period. |
| **OOT Test (`2017` Mature)** | **0** | **0** | **0** | Stable across all 11 monthly cohorts in 2017. |
| **OOT Test (`2018` Immature)** | **3** | **22** | **25** | Late-2018 right-censoring drives observed DR down to `1–4%` vs. `~20%` predicted PD. |

- **Decision-Aligned Explainability (`src/explainability.py`):**
  - Uses ONE shared XGBoost TreeSHAP + exposure-limit engine across `scripts/07`, FastAPI `/score`, and Streamlit.
  - TreeSHAP explains **raw XGBoost log-odds (before Isotonic calibration)**. Only risk-increasing factors `>= 0.05` log-odds are shown (falling back to the top positive factor if needed so every `DECLINE`/`REVIEW` gets ≥1 reason; `APPROVE` returns `[]`).
  - Because `addr_state` was removed from the model, **every remaining model feature can appear honestly as a reason** (no hidden features). `03_scorecard_points_table.csv` is kept separately and explains the **300–900 LR Scorecard only**.
  - **Global Feature Consensus:** Both WOE IV and XGBoost TreeSHAP rank the exact same top-3 drivers: **`fico_n` (`IV=0.1232`, `|SHAP|=0.3359`) → `loan_to_revenue` (`IV=0.1219`, `|SHAP|=0.2453`) → `dti_n` (`IV=0.0772`, `|SHAP|=0.1823`)**.

---

## Quickstart

```bash
git clone https://github.com/kanishkachahar/retail-credit-risk-engine.git
cd retail-credit-risk-engine
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# macOS Apple Silicon prerequisite for XGBoost OpenMP runtime: brew install libomp

python scripts/download_data.py        # Download Zenodo dataset (167 MB)
python run_pipeline.py                 # Run all 7 stages (~65 seconds)
pytest -v                              # Run 13 unit & FastAPI integration tests
streamlit run app/app.py               # Launch 6-tab dashboard (http://localhost:8501)
uvicorn api.main:app --reload          # Launch FastAPI /score API (http://localhost:8000/docs)
```

---

## Dataset Citation

- **Dataset:** Ariza-Garzón, M. J., Sanz-Guerrero, M., Arroyo Gallardo, J., & Lending Club (2024). *Lending Club loan dataset for granting models*. Zenodo. https://doi.org/10.5281/zenodo.11295916
- **Associated Research:**
  - Ariza-Garzón, M. J., Arroyo, J., Caparrini, A., & Segovia-Vargas, M. J. (2020). *Explainability of a Machine Learning Granting Scoring Model in Peer-to-Peer Lending*. IEEE Access, 8, 64873–64890.
  - Sanz-Guerrero, M., & Arroyo, J. (2024). *Credit Risk Meets Large Language Models: Building a Risk Indicator from Loan Descriptions in P2P Lending* (arXiv:2401.16458).

---

## Limitations & Future Roadmap

- **Model Disagreement on Extreme Profiles:** On 2017 Mature OOT (`145,993` loans), calibrated XGBoost and LR Scorecard PDs differ by `> 15 pp` on **`1,429` loans (`0.98%`)**, which experience an actual default rate of **`42.41%`**. In `1,394` of those cases (`0.95%`), XGBoost predicted higher risk and was much closer to actual default (`41%` predicted vs. `43%` actual vs. `22%` scorecard); the remaining `35` cases (`0.02%`, scorecard > XGBoost by `> 15 pp`) are too small a sample to conclude which model is better.
- **Empirical LGD & Margin:** Estimating LGD from post-default recoveries and margin from actual `int_rate` & `term` on the full Lending Club release (using recoveries strictly for LGD estimation, never as a PD model input).
- **Bureau Data Ceiling:** Adding credit-bureau tradelines, revolving utilization, and delinquency history would raise KS into the 0.35–0.55 production range.
- **Reject Inference & Maturation Windows:** Applying parceling/augmentation for declined applicants and enforcing fixed 12–24 month outcome windows instead of finished-loan snapshots.
