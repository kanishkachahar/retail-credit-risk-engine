# Retail Credit Risk & Underwriting Decision Engine

**Author:** [Kanishka Chahar](https://github.com/kanishkachahar)  
**Dataset:** [Lending Club Loan Granting Model Dataset (Zenodo 11295916)](https://zenodo.org/records/11295916) — **1,347,681 loans** (Jun 2007 – Dec 2018)

---

## The Problem

Retail lenders must estimate a borrower's Probability of Default (PD) before disbursing funds and limit single-borrower dollar losses (`ECL = PD × Loan Amount × LGD`). A pure dollar-loss cutoff can still approve small, very risky loans, while an uncalibrated tree model produces distorted PDs and opaque declines. This project builds an end-to-end underwriting engine combining an interpretable 300–900 WOE/IV logistic scorecard, a calibrated XGBoost challenger, a 2D `PD + ECL` decision policy, monthly drift monitoring, decision-aligned TreeSHAP + exposure-limit reason codes, a FastAPI `/score` service, and a 6-tab Streamlit dashboard.

---

## Key Results (2017 Mature OOT, `N = 145,993`, Default Rate = `23.2%`)

Because this dataset includes only finished loans, 2018 originations are heavily right-censored toward early payoffs; loans issued through Dec 2017 are the main out-of-time evaluation view. Full tables—including Full OOT, 4-way model ablation, margin/LGD sensitivity, swap-set analysis, and monthly alerts—are in [docs/METHODOLOGY.md](docs/METHODOLOGY.md).

### Models (2017 Mature OOT)

| Model | Features | KS | ROC-AUC | ECE |
|---|---:|---:|---:|---:|
| **LR Scorecard (Calibrated)** | 6 WOE | 0.232 | 0.662 | 0.0039 |
| **XGBoost Challenger (Isotonic, Monotonic)** | 8 clean | **0.252** | **0.675** | 0.0050 |

> **Overfitting check (KS, Train / Validation / 2017 OOT):** Scorecard `0.217 / 0.225 / 0.232`; XGBoost `0.236 / 0.236 / 0.252`. Performance does not drop on newer loans.

### Policies at Assumed 20% Lifetime Margin & 60% LGD (2017 Mature OOT)

| Policy | Approval % | Approved Bad Rate | Expected Savings | Backtested Savings |
|---|---:|---:|---:|---:|
| **Approve-All** (Baseline) | 100.0% | 23.2% | `$0M` | `$0M` |
| **XGB-Cutoff** (Top-15% Benchmark) | 85.3% | 19.9% | `$65M` | `$62M` |
| **Balanced ★** (2D PD + ECL Tier) | **76.2%** | **18.9%** | **`$68M`** | **`$62M`** |

> `Balanced` was chosen on Validation among the three operational tiers (with a `>= 70%` approval floor) to **limit large single-borrower exposures**, not as the most profitable policy. By design of its ECL cap, `Balanced` roughly halves maximum single-loan expected loss (`$4,421` vs. `$7,410–$8,862` for PD-only rules), but gives up statistically significant backtested savings versus both matched PD-only rules (`-$3.1M` vs. volume-matched, `-$11.5M` vs. principal-matched); versus `XGB-Cutoff` (`+$0.2M`, 95% loan CI `[-$2.2M, +$2.4M]`), there is insufficient evidence of a difference at the 5% level (see [docs/METHODOLOGY.md](docs/METHODOLOGY.md)).

---

## Key Charts

### 1. Monotonic Score Bands — Full OOT (`2017-02` to `2018-12`, `N = 202,153`)
![Score Bands](reports/03_score_bands.png)
*Observed default falls monotonically across all 7 populated CIBIL-style bands from 49.0% (`500–550`) to 6.0% (`800–900`) — an 8.1x risk spread.*

### 2. Monthly Predicted PD vs. Observed Default — All Cohorts (`2007-10` to `2018-12`)
![Monthly Calibration](reports/06_monthly_calibration.png)
*Calibrated PD tracks observed default closely in `2016–2017`, is `4–10 pp` too high from `2012` to early `2016` (reflecting Validation's higher base rate vs. Train), and cannot be judged in late `2018` because only finished loans are included.*

### 3. Policy Savings by Assumed Margin — 2017 Mature OOT (`2017-02` to `2017-12`, `N = 145,993`)
![Savings by Margin](reports/05_savings_by_margin.png)
*Assumes LGD = 60% and lifetime margin 10%–35%. At 20% margin on 2017 Mature OOT, `Balanced` (`$62.3M`) and `XGB-Cutoff` (`$62.1M`) show insufficient evidence of a difference in backtested savings at the 5% level, and `Balanced` breaks even at 34.5% backtested margin.*

### 4. Global TreeSHAP Feature Importance — Stratified Sample of `5,000` Full OOT Loans (`2,500` defaults, `2,500` repaid)
![SHAP Importance](reports/07_shap_bar.png)
*`fico_n`, `loan_to_revenue`, and `dti_n` are the top-3 risk drivers under both XGBoost TreeSHAP and linear WOE IV.*

---

## How It Works

1. **Leakage Audit & OOT Split (`01`):** Drops ID/text fields (`id`, `zip_code`, `title`, `desc`), excludes `experience_c` (near-constant) and `addr_state` (removed on fair-lending grounds after an earlier pre-removal model audit found it in the top-3 drivers for `13.8%` of adverse cases, at a `~0.008` 2017 OOT KS cost), imputes `38` sentinel `dti_n == 999` values using the Train median (`17.60`), and splits `70/15/15` sorted by month (`issue_d`; boundary months `2016-04` and `2017-02` appear in two splits).
2. **Champion & Challenger (`02`–`04`):** Fits a Train-only WOE/IV Logistic Scorecard (300–900 PDO scale) alongside an 8-feature XGBoost Challenger (`scale_pos_weight = 1.0`, Isotonic calibration on Validation) with monotonic constraints (`fico_n -1, revenue -1, dti_n +1, loan_amnt +1, loan_to_revenue +1`) so improving any numeric risk factor never increases PD (cost: `-0.0005` Validation KS, `-0.0016` 2017 OOT KS; constraints apply to XGBoost only—the separate LR Scorecard's `loan_amnt` bins still have 4 reversals and do not make the decision).
3. **2D Underwriting Policy (`05`):** Applies the stricter of Validation-frozen PD and ECL cutoffs in one shared function (`src/expected_loss.py`) across `Growth`, `Balanced`, and `Conservative` tiers.
4. **Monitoring & Explainability (`06`–`07`):** Tracks PSI/CSI and 139 monthly cohorts (`243` alerts: `216` in Train, `0` in Validation/2017 OOT, `27` in immature 2018 OOT), and generates decision-aligned TreeSHAP + exposure-limit reason codes (`min_shap_log_odds = 0.05`, no hidden features, `[]` for `APPROVE`).
5. **Serving & Scope Guardrails (`api/`, `app/`):** FastAPI `/score` microservice and 6-tab Streamlit dashboard share model-scope checks (HTTP `422 "outside model scope"` for `FICO < 660`, `income < $10,000`, `loan < $500` or `> $40,000`, or unknown categories; `loan > 0.6 × income` escalates `APPROVE → REVIEW` with trigger `SCOPE`) plus PD/LGD scenario analysis.

```text
retail-credit-risk-engine/
├── config.yaml              # Single source of truth for features, policy tiers & assumptions
├── src/                     # Shared pipeline, WOE binning, scorecard, ECL policy & SHAP modules
├── scripts/                 # 7 core stage scripts (01–07), ablation.py, exposure_analysis.py & make_readme_charts.py
├── notebooks/               # 7 executed Jupyter notebooks (01–07) with saved outputs
├── api/ & app/              # FastAPI /score microservice & 6-tab Streamlit dashboard
├── models/ & reports/       # Frozen artifacts, CSV audit tables & charts
├── docs/METHODOLOGY.md      # Full ablation, maturity, margin/LGD & monitoring audit tables
└── tests/                   # 18 unit & FastAPI integration tests
```

---

## How to Run

1. **Clone and install Python dependencies:**
   ```bash
   git clone https://github.com/kanishkachahar/retail-credit-risk-engine.git
   cd retail-credit-risk-engine
   python3.11 -m venv .venv && source .venv/bin/activate
   pip install -r requirements.txt
   ```
2. **macOS (Apple Silicon) only — install the OpenMP runtime required by XGBoost before running tests:**
   ```bash
   brew install libomp
   ```
3. **Run tests, API, and dashboard (uses committed `models/` and `reports/`):**
   ```bash
   pytest -v                              # Run 18 unit & FastAPI integration tests
   uvicorn api.main:app --reload          # Real-time /score API (http://localhost:8000/docs)
   streamlit run app/app.py               # 6-tab dashboard (http://localhost:8501)
   ```
4. **Optional — re-download raw data (167 MB) and re-run 7 core stages + 2 reporting/chart scripts (~70s):**
   ```bash
   python scripts/download_data.py
   python run_pipeline.py                 # Runs 7 core stages (01–07) + exposure_analysis.py + make_readme_charts.py
   ```

> *Reproducibility note:* Pre-trained artifacts in `models/` and `reports/` reproduce all API, dashboard, and test outputs directly. Retraining XGBoost on another computer or CPU architecture can change metrics and borderline probabilities slightly.

---

## Limitations

- **Finished Loans Only & Point-in-Time Caveat:** The dataset contains only closed loans (`Fully Paid` or `Charged Off`), causing severe right-censoring in 2018 (observed default falls near `1%`) and possible partial immaturity in 2017 and Validation; true live-portfolio calibration cannot be confirmed. In addition, training uses final loan outcomes that were not all known at the `2016-04` training cutoff date, so this is not a true point-in-time backtest.
- **Assumed LGD (60%) & Lifetime Margin (20%):** The extract lacks recoveries, interest rates, and loan terms, so LGD and net margin are explicit assumptions (break-even sensitivity is reported in [docs/METHODOLOGY.md](docs/METHODOLOGY.md)).
- **No Modelled Benefit for `REVIEW`:** `review_recovery_eff = 0.0`, so manual review incurs a `$50` operational cost without crediting unverified loss reduction.
- **No Reject Inference:** Models are trained only on approved historical Lending Club loans without parceling or augmentation for rejected applicants.
- **Validation Reuse & Scope Checks:** Validation is used for early stopping, calibration, thresholds, and policy selection; live API/dashboard model-scope checks (`FICO >= 660`, `income >= $10,000`, `loan $500–$40,000`, `loan > 0.6 × income → REVIEW`) are not included in the historical backtests.
- **Model Disagreement on Extreme Profiles:** On 2017 Mature OOT, calibrated XGBoost and LR Scorecard PDs differ by `> 15 pp` on `1,105` loans (`0.76%`, actual default rate `45.3%`); in `1,104` cases where XGBoost was higher, XGBoost (`44%`) was much closer to actual default (`45%`) than the scorecard (`25%`), while only `1` loan had the scorecard `> 15 pp` higher.

---

## Dataset Citation

Ariza-Garzón, M. J., Sanz-Guerrero, M., Arroyo Gallardo, J., & Lending Club (2024). *Lending Club loan dataset for granting models*. Zenodo. https://doi.org/10.5281/zenodo.11295916 (see [docs/METHODOLOGY.md](docs/METHODOLOGY.md) for associated papers).
