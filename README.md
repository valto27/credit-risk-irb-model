# Credit Risk IRB Model

## Objective

This project implements a full credit risk model designed to meet the regulatory requirements of Basel III/IV and the EBA guidelines for internal IRB (Internal Ratings-Based) models. The model estimates the Probability of Default (PD) at individual client level, produces a calibrated scorecard in the 300-850 range, and includes IFRS 9 stress testing and model monitoring via PSI (Population Stability Index).


## Dataset

- **Source**: [UCI Machine Learning Repository — Statlog German Credit Data](https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data)
- **Size**: 1,000 observations, 21 variables
- **Target**: Default (1) / Non-Default (0) — 30/70 class distribution
- **Features**: socio-demographic, financial and behavioural

---

## Model Results

| Model               | AUC    | Gini   | KS     |
|---------------------|--------|--------|--------|
| Logistic Regression | 0.7917 | 0.5833 | 0.5095 |
| XGBoost             | 0.7931 | 0.5862 | 0.5167 |

The Gini coefficient comfortably exceeds the minimum threshold of 30-40% required by EBA guidelines for internal IRB models.

---

## SHAP & Explainability

Top features by model impact:

| Feature | IV | Predictive Power |
|---|---|---|
| Credit_amount | 28.03 | Strong |
| Duration_in_month | 0.956 | Strong |
| Status_of_existing_checking_account | 0.666 | Strong |
| Age_in_years | 0.308 | Strong |
| Credit_history | 0.293 | Medium |

SHAP values satisfy the EBA explainability requirement for internal IRB models (EBA/GL/2021/05).

---

## IFRS 9 Stress Testing

| Scenario | Mean PD | Variation % |
|----------|---------|-------------|
| Baseline (GDP +1.5%) | 0.2984 | -0.75% |
| Adverse (GDP -1.5%) | 0.3029 | +0.75% |
| Severe (GDP -3.0%) | 0.3052 | +1.50% |

Approach compliant with the EBA/GL/2020/06 framework for forward-looking ECL scenarios.

---

## Model Monitoring — PSI

| Feature | PSI | Status |
|---|---|---|
| Credit_amount | 0.0511 | Stable |
| Age_in_years | 0.0308 | Stable |
| Duration_in_month | 0.0304 | Stable |
| Housing | 0.0263 | Stable |
| Purpose | 0.0228 | Stable |
| property | 0.0225 | Stable |
| Savings_account/bonds | 0.0225 | Stable |
| Personal_status_and_sex | 0.0103 | Stable |
| Installment_rate_in_percentage_of_disposable_income | 0.0041 | Stable |
| Present_employment_since | 0.0022 | Stable |
| Status_of_existing_checking_account | 0.0009 | Stable |
| Credit_history | 0.0006 | Stable |
| Other_installment_plans | 0.0000 | Stable |
| Foreign_worker | 0.0000 | Stable |
| Other_debtors_/_guarantors | 0.0000 | Stable |

All features are stable (PSI < 0.1). Recommended monitoring frequency: monthly for the score, quarterly for full recalibration.

---

## Regulatory References

- [EBA/GL/2021/05](https://www.eba.europa.eu) — Guidelines on Internal Governance
- [EBA/GL/2020/06](https://www.eba.europa.eu) — Guidelines on Credit Risk Management (IFRS 9)
- [Basel III Framework](https://www.bis.org/bcbs/basel3.htm) — BIS, Bank for International Settlements

---

## How to Reproduce

```bash
# 1. Clone the repository
git clone https://github.com/valto27/Project-portfolio.git
cd credit-risk-irb-model

# 2. Create and activate virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1

# 3. Install dependencies
pip install -r requirements.txt

# 4. Download the dataset
# Go to https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data
# Save german.data into data/raw/

# 5. Run the pipeline
python main.py
```

---
