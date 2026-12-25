# Retail Credit Risk & Underwriting Decision Engine

**Author:** [Kanishka Chahar](https://github.com/kanishkachahar)  
**Dataset:** [Lending Club Loan Granting Model Dataset (Zenodo 11295916)](https://zenodo.org/records/11295916) — **1,347,681 loans** (Jun 2007 – Dec 2018)

---

## Overview

Consumer lenders must make two tightly coupled decisions on every loan application: **estimate the probability of default accurately** and **quantify dollar exposure before disbursing funds**.

| Underwriting Error | Financial Impact |
|---|---|
| Approve a defaulting borrower | Direct principal loss (`EAD × LGD`) |
| Decline a creditworthy borrower | Forgone interest income & customer acquisition cost |

This repository implements an end-to-end **Retail Credit Risk & Underwriting Decision Engine** featuring:
- **Interpretable WOE/IV Logistic Scorecard (300–900 CIBIL-style scale)** with portfolio-anchored PDO scaling, Isotonic calibration, and an auditable bin-level points table
- **Calibrated XGBoost Challenger** (`Isotonic` vs `Platt Sigmoid`) benchmarked via **Swap-Set Analysis**
- **Expected Credit Loss Decisioning (`ECL = Calibrated PD × EAD × LGD`)** with validation-frozen **Growth / Balanced / Conservative** underwriting tiers
- **Production-Style Governance & Drift Monitoring** across **139 monthly origination cohorts** (`PSI`, `CSI`, monthly `AUC`/`KS`, calibration drift, and automated `GREEN` / `AMBER` / `RED` alerts)
- **Dual Explainability Layer** combining intrinsic linear WOE adverse-action reason codes with **TreeSHAP** global and dependence diagnostics
- **FastAPI Real-Time `/score` Microservice** returning instant JSON underwriting decisions & reason codes
- **Interactive 6-Tab Streamlit Dashboard** including a live **Applicant Scorer** and a **Basel-Style Macroeconomic Stress-Testing Simulator**

---

## Architecture & Engineering Highlights

1. **Leakage Audit & Chronological Out-of-Time (OOT) Validation**
   - Every raw feature is screened through a domain leakage catalog (`src/data_pipeline.py`), removing post-approval repayment attributes, IDs, free-text fields, and lender-assigned risk proxies (`grade`, `sub_grade`, `int_rate`).
   - Loans are split **strictly chronologically by `issue_d`** (never randomly):
     - **Train (70%):** `943,376` loans (`2007-06` to `2016-04`), Default Rate = `18.69%`
     - **Validation (15%):** `202,152` loans (`2016-04` to `2017-02`), Default Rate = `24.85%`
     - **OOT Test (15%):** `202,153` loans (`2017-02` to `2018-12`), Default Rate = `21.11%`
   - All stateful preprocessing (median imputation, `loan_to_revenue` engineering, categorical vocabularies, and `WOEBinner`) is fitted **exclusively on Train**.

2. **Portfolio-Anchored CIBIL 300–900 PDO Scaling**
   - Anchoring `base_score = 650` at portfolio `base_odds = 4.0` (~20% PD) with `PDO = 75` populates **7 distinct CIBIL-style risk bands** (`500–550` through `800–900`) with strictly monotonic OOT default rates from **48.98%** down to **6.03%** (**8.1× separation**).

3. **Mandatory Probability Calibration (Both Champion & Challenger)**
   - Training XGBoost with `scale_pos_weight = 4.35` inflates raw predicted PDs >2× (`mean PD = 0.4454` vs actual `0.2111`), resulting in a raw Brier score (`0.2123`) worse than a naive baseline (`0.1665`).
   - Validation-fitted Isotonic calibration lowers XGBoost Brier by **26.9%** (`0.2123 → 0.1552`) and ECE by **11×** (`0.2343 → 0.0211`), while also calibrating the LR Scorecard (`ECE 0.0451 → 0.0177`, `Brier 0.1596 → 0.1577`).

4. **Single Source of Truth & Automated Verification**
   - Unified [config.yaml](config.yaml) governs all 7 pipeline stages, frozen policy thresholds (`reports/05_policy_thresholds.json`), notebooks, FastAPI service, and Streamlit dashboard — verified by automated unit & API integration tests (`pytest`).

---

## OOT Test Set Results (`N = 202,153`)

### Champion (LR Scorecard) vs Challenger (XGBoost)

| Model | KS (95% CI) | Gini | ROC-AUC (95% CI) | PR-AUC | Brier | ECE |
|---|---|---|---|---|---|---|
| **LR Scorecard (Calibrated)** | **0.2338** `[0.2242, 0.2423]` | **0.3249** | **0.6625** `[0.6558, 0.6676]` | 0.3309 | 0.1577 | **0.0177** |
| **XGBoost Challenger (Isotonic)** | **0.2640** `[0.2541, 0.2749]` | **0.3682** | **0.6841** `[0.6777, 0.6893]` | **0.3499** | **0.1552** | 0.0211 |
| Raw XGBoost (Uncalibrated) | 0.2653 | 0.3686 | 0.6843 | — | 0.2123 *(worse than naive 0.1665)* | 0.2343 |

> *Note: Because this dataset extract captures application-time fields without bureau tradelines or delinquency history, max feature IV is ~0.12 (`fico_n`, `loan_to_revenue`), establishing a natural KS range of 0.23–0.27. Bureau-enriched production scorecards typically reach KS 0.35–0.55.*

### OOT CIBIL-Style Score Bands (LR Scorecard)

| Score Band | Loans | Share (%) | Observed Default Rate (%) |
|---|---:|---:|---:|
| 500–550 | 1,952 | 0.97% | **48.98%** |
| 550–600 | 16,477 | 8.15% | **39.92%** |
| 600–650 | 42,063 | 20.81% | **29.48%** |
| 650–700 | 61,260 | 30.30% | **21.34%** |
| 700–750 | 45,340 | 22.43% | **14.83%** |
| 750–800 | 22,680 | 11.22% | **9.68%** |
| 800–900 | 12,381 | 6.12% | **6.03%** |

### Swap-Set Analysis (85% Approval Cutoff on OOT Test)

| Segment | Loans | Share (%) | Observed Default Rate (%) | Takeaway |
|---|---:|---:|---:|---|
| Both Reject (High-Risk Consensus) | 24,113 | 11.93% | **40.57%** | Clearest high-risk pool |
| **XGB Rejects / LR Approves (Swap-Out)** | 7,488 | 3.70% | **37.51%** | **XGB catches substantial hidden risk missed by LR** |
| LR Rejects / XGB Approves (Swap-In) | 8,949 | 4.43% | **27.53%** | LR flags above-average risk |
| Both Approve (Low-Risk Consensus) | 161,603 | 79.94% | **17.09%** | Core low-risk pool |

### Expected Credit Loss + Maximum PD Underwriting Tiers (`ECL = Calibrated PD × EAD × LGD 60%`)

Each operational tier applies a **2D policy rule** (the stricter of the PD limit and the ECL limit), with all thresholds fitted strictly on **Validation** (`reports/05_policy_thresholds.json`) via one shared function (`ExpectedLossEngine.apply_underwriting_policy`):
- **Policy Selection Rule:** `Balanced` was selected strictly on Validation **only among the three operational tiers** (`Growth`, `Balanced`, `Conservative`) subject to a `>= 70%` validation approval floor. `XGB-Cutoff` is a benchmark and was not eligible for selection.
- **Role of the ECL Cap vs. Pure PD Cutoff:** Because lifetime margin is proportional to loan size, loan principal cancels out of the net-profit condition — making the profit-optimal rule a **pure PD cutoff**: `margin / (margin + LGD) = 20% / (20% + 60%) = 25%` (`Unconstrained`). The ECL dollar cap (`Balanced`: `ECL Review ≥ $3,764.14`, `ECL Decline ≥ $4,456.69`, alongside `PD Review ≥ 37.20%`, `PD Decline ≥ 40.73%`) acts as a **single-borrower exposure limit**, not a profit optimizer.
- **Economic Assumptions (configured in `config.yaml`):** Because this Lending Club extract contains **no interest rate or loan term**, forgone revenue on declined good loans is modeled as `loan_amnt × assumed_lifetime_margin` (baseline **20%** on repaid principal), with `LGD = 60%` and review admin cost = `\$50/case`. **`REVIEW` has no modelled loss-reduction benefit** because `review_recovery_eff = 0.0` (it serves purely as a manual-referral queue). Expected cost uses `(1 - PD) × loan × margin`; backtested actual cost uses realized outcomes.

| Policy Tier | Approve % | Review % | Decline % | Approved Bad Rate | Expected Savings (20% Margin) | Backtested Actual Savings (20% Margin) | Exp. Break-Even Margin | Act. Break-Even Margin |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Approve-All** (Baseline) | 100.00% | 0.00% | 0.00% | 21.11% | `$0` | `$0` | — | — |
| **LR-Cutoff** (Top-15% Benchmark) | 87.08% | 0.00% | 12.92% | 18.50% | `$74.0M` | `$57.9M` | 44.5% | 38.0% |
| **XGB-Cutoff** (Top-15% Benchmark) | 84.37% | 0.00% | 15.63% | 17.64% | `$95.3M` | `$77.4M` | 45.6% | 39.6% |
| **Unconstrained** *(Profit-Optimal PD ≤ 25%)* | 60.16% | 0.00% | 39.84% | 13.85% | `$125.3M` | `$87.7M` | 33.5% | 29.0% |
| **Growth** *(2D PD≤45.2%, ECL≤$5,361; Val 81/7/12)* | 81.89% | 5.95% | 12.15% | 17.81% | `$81.6M` | `$61.7M` | 39.5% | 33.9% |
| **Balanced ★** *(2D PD≤40.7%, ECL≤$4,457; Val 74/7/19)* | **75.57%** | **6.32%** | **18.11%** | **16.80%** | **`$97.4M`** | **`$70.7M`** | **36.2%** | **31.2%** |
| **Conservative** *(2D PD≤37.2%, ECL≤$4,457; Val 68/8/23)* | 70.72% | 7.76% | 21.52% | 16.12% | `$105.8M` | `$77.1M` | 36.2% | 31.2% |

#### Lifetime Margin Sensitivity — OOT Expected Savings (`$M`)

| Policy Tier | 10% Margin | 15% Margin | 20% Margin | 25% Margin | 30% Margin | 35% Margin | Exp. Break-Even | Act. Break-Even |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **XGB-Cutoff** | `$132.6M` | `$113.9M` | `$95.3M` | `$76.7M` | `$58.1M` | `$39.4M` | 45.6% | 39.6% |
| **Growth** | `$123.5M` | `$102.6M` | `$81.6M` | `$60.7M` | `$39.8M` | `$18.9M` | 39.5% | 33.9% |
| **Balanced ★** | `$157.5M` | `$127.5M` | `$97.4M` | `$67.4M` | `$37.4M` | `$7.4M` | 36.2% | 31.2% |
| **Conservative** | `$171.1M` | `$138.5M` | `$105.8M` | `$73.2M` | `$40.5M` | `$7.8M` | 36.2% | 31.2% |
| **Unconstrained** | `$217.9M` | `$171.6M` | `$125.3M` | `$79.0M` | `$32.7M` | `-$13.6M` | 33.5% | 29.0% |

> *Honest Benchmark Comparison:* On OOT at 20% assumed lifetime margin, the `XGB-Cutoff` benchmark approves more applicants (**84.4%** vs **75.6%**) and achieves higher backtested actual savings (**\$77.4M** vs **\$70.7M**), while `Balanced` delivers slightly higher expected savings (**\$97.4M** vs **\$95.3M**), a lower approved bad rate (**16.8%** vs **17.6%**), and caps single-borrower dollar exposure. At margins `>= 25%`, `XGB-Cutoff` overtakes `Balanced` on expected savings as well; above **31.2%** actual lifetime margin, `Balanced` stops outperforming `Approve-All`.

### Monitoring Stability (PSI / CSI) & Feature Agreement

- **PSI (Train → OOT Test):** XGB Calibrated PD = **`0.0307`** (`GREEN`) | ECL = **`0.0500`** (`GREEN`) | LR Score = **`0.0712`** (`GREEN`)
- **CSI (Train → OOT Test):** All features `< 0.07` (`GREEN`) — `loan_to_revenue` (`0.0656`), `fico_n` (`0.0454`), `revenue` (`0.0430`), `loan_amnt` (`0.0380`), `dti_n` (`0.0077`), `home_ownership_n` (`0.0072`)
- **Cross-Model Consensus:** Both WOE Information Value and XGBoost TreeSHAP rank the exact same top-3 drivers: **`fico_n` (`IV=0.1232`, `|SHAP|=0.3383`) → `loan_to_revenue` (`IV=0.1219`, `|SHAP|=0.2515`) → `dti_n` (`IV=0.0772`, `|SHAP|=0.1824`)**.

---

## Repository Structure

```text
retail-credit-risk-engine/
├── config.yaml                                  # Unified configuration (single source of truth)
├── run_pipeline.py                              # One-command full 7-stage pipeline runner
├── requirements.txt                             # Frozen Python dependencies
├── pytest.ini                                   # Pytest configuration
├── src/
│   ├── config.py                                # YAML loader & root-safe path resolution
│   ├── data_pipeline.py                         # Leakage audit, chronological OOT split, FeaturePreprocessor
│   ├── binning.py                               # Vectorized train-only WOEBinner (Arrow StringDtype safe)
│   ├── scorecard.py                             # Calibrated CreditScorecard + CIBIL 300-900 PDO points table
│   ├── evaluation.py                            # KS, Gini, ROC-AUC, PR-AUC, Brier, ECE, Bootstrap 95% CI
│   ├── expected_loss.py                         # ECL = PD x EAD x LGD & 7-policy simulation engine
│   ├── monitoring.py                            # PSI & WOE-aligned CSI calculators + traffic lights
│   └── explainability.py                        # Linear WOE adverse-action reason codes
├── scripts/
│   ├── download_data.py                         # Zenodo dataset downloader
│   ├── 01_eda_and_leakage.py                    # Stage 1: EDA, leakage audit, chronological OOT split
│   ├── 02_woe_iv_binning.py                     # Stage 2: Train-only WOE/IV binning & monotonicity audit
│   ├── 03_logistic_scorecard.py                 # Stage 3: Calibrated LR Scorecard + CIBIL 300-900 scaling
│   ├── 04_xgboost_challenger.py                 # Stage 4: XGBoost challenger, Isotonic vs Platt, Swap-Set
│   ├── 05_expected_loss_decision.py             # Stage 5: ECL calculation, policy tiers & stress sample
│   ├── 06_psi_csi_monitoring.py                 # Stage 6: PSI/CSI & 139-month cohort tracking
│   └── 07_explainability_and_reason_codes.py    # Stage 7: Adverse-action reason codes + TreeSHAP
├── api/
│   └── main.py                                  # FastAPI real-time /score & /health microservice
├── app/
│   ├── app.py                                   # 6-tab Streamlit dashboard (with Macro Stress Testing)
│   └── README.md
├── notebooks/
│   ├── 01_eda_and_leakage.ipynb
│   ├── 02_woe_iv_binning.ipynb
│   ├── 03_logistic_scorecard.ipynb
│   ├── 04_xgboost_challenger.ipynb
│   ├── 05_expected_loss_decision.ipynb
│   ├── 06_psi_csi_monitoring.ipynb
│   └── 07_reason_codes_and_explainability.ipynb
├── tests/
│   ├── test_core.py                             # Unit tests for binning, leakage, PDO, ECL, PSI
│   └── test_api.py                              # FastAPI integration tests
├── models/                                      # Serialized preprocessor, WOEBinner, LR & XGBoost models
└── reports/                                     # Generated CSV/JSON tables and PNG charts
```

---

## Quickstart

```bash
# 1. Clone repository
git clone https://github.com/kanishkachahar/retail-credit-risk-engine.git
cd retail-credit-risk-engine

# 2. Create virtual environment & install dependencies (Python 3.11)
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# macOS (Apple Silicon) prerequisite for XGBoost OpenMP runtime:
# brew install libomp

# 3. Download Lending Club dataset (167 MB from Zenodo)
python scripts/download_data.py

# 4. Run full 7-stage pipeline end-to-end (~85 seconds)
python run_pipeline.py

# 5. Run unit & API integration tests
pytest -v

# 6. Launch the 6-tab Streamlit dashboard (http://localhost:8501)
streamlit run app/app.py

# 7. Launch the FastAPI real-time scoring API (http://localhost:8000/docs)
uvicorn api.main:app --reload --port 8000
```

### Example Real-Time Scoring Request (`POST /score`)

```bash
curl -X POST http://localhost:8000/score \
  -H "Content-Type: application/json" \
  -d '{
    "fico_n": 705,
    "dti_n": 18.5,
    "loan_amnt": 15000,
    "revenue": 68000,
    "home_ownership_n": "MORTGAGE",
    "emp_length": "10+ years",
    "purpose": "debt_consolidation",
    "policy_tier": "Balanced"
  }'
```

---

## Limitations & Future Roadmap

- **Bureau Data Ceiling:** Integrating credit bureau tradelines, revolving utilization, and delinquency history would raise KS into the 0.35–0.55 range typical of production bank scorecards.
- **Dynamic LGD Modeling:** Extending the constant 60% unsecured LGD assumption to a dedicated two-stage recovery model conditioned on collateral and macro factors.
- **Reject Inference:** Applying parceling/augmentation to adjust for historical approval selection bias.
- **Vintage Maturity Windows:** Enforcing a 12–18 month performance maturation window to remove late-2018 right-censoring drift.

> *Disclaimer: Built on historical Lending Club data for analytics demonstration and research. Not a live production underwriting system or legally compliant ECOA / Regulation B adverse-action notice generator.*
