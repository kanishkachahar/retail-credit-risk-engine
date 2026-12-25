# Retail Credit Risk & Underwriting Dashboard

Interactive 6-tab Streamlit dashboard for consumer credit underwriting, policy simulation, drift monitoring, and PD/LGD scenario analysis.

## Launch Locally

```bash
# From the repository root:
.venv/bin/streamlit run app/app.py
```

Opens at `http://localhost:8501`.

## Tabs Included
1. **Executive Overview** — OOT chronological split summary, headline OOT KPIs, and EDA overview.
2. **Scorecard & Challenger** — LR vs XGBoost discrimination & calibration tables, WOE/IV feature ranking, CIBIL 300–900 score bands, swap-set analysis, and scorecard-only bin points table.
3. **Live Applicant Scorer** — Interactive real-time applicant simulator computing CIBIL score, calibrated LR & XGBoost PD, Expected Credit Loss (`PD × EAD × LGD`), 2D policy decision across `Growth` / `Balanced` / `Conservative` tiers, decision-aligned TreeSHAP + exposure-limit reason codes, and loan-amount sensitivity curve.
4. **Underwriting Policies** — Mature OOT vs. Full OOT 7-policy comparison, margin sensitivity & break-even table, LGD sensitivity table, and PD risk band breakdown.
5. **Monitoring & Explainability** — Mature vs. Full OOT comparison, PSI/CSI traffic lights, monthly AUC/KS/calibration/decision-mix tracking, alert breakdown, TreeSHAP plots, and sample case walkthroughs.
6. **Scenario Analysis** — Deterministic scenario simulator varying PD multipliers (`1.0×–2.0×`) and LGD (`50%–85%`) under frozen policy cutoffs to inspect decision mix and portfolio ECL sensitivity.
