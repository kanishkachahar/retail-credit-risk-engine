# Retail Credit Risk & Underwriting Dashboard

Interactive 6-tab Streamlit dashboard for consumer credit underwriting, policy simulation, drift monitoring, and Basel-style macroeconomic stress testing.

## Launch Locally

```bash
# From the repository root:
.venv/bin/streamlit run app/app.py
```

Opens at `http://localhost:8501`.

## Tabs Included
1. **Executive Overview** — OOT chronological split summary, headline OOT KPIs, and EDA overview.
2. **Scorecard & Challenger** — LR vs XGBoost discrimination & calibration tables, WOE/IV feature ranking, CIBIL 300–900 score bands, swap-set analysis, and auditable bin-level points table.
3. **Live Applicant Scorer** — Interactive real-time applicant simulator computing CIBIL score, calibrated LR & XGBoost PD, Expected Credit Loss (`PD × EAD × LGD`), policy decision across `Growth` / `Balanced` / `Conservative` tiers, linear WOE reason codes, and an ECL loan-amount sensitivity curve.
4. **Underwriting Policies** — 7-policy comparison table (`Approve-All`, `LR-Cutoff`, `XGB-Cutoff`, `Unconstrained`, `Growth`, `Balanced`, `Conservative`), savings & bad-rate visuals, and PD risk band exposure breakdown.
5. **Monitoring & Explainability** — PSI/CSI traffic lights, monthly AUC/KS/calibration/decision-mix tracking, filterable alert log, TreeSHAP global & dependence plots, and sample case walkthroughs.
6. **Macro Stress Testing** — Basel-style recession simulator applying live PD multipliers (`1.0×–2.0×`) and LGD shocks (`50%–85%`) under frozen policy cutoffs to quantify approval tightening and portfolio loss expansion.
