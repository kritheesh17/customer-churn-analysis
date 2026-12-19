# Telecom Customer Churn Analysis

A reproducible, end-to-end exploratory data analysis (EDA) project investigating subscriber attrition in the telecommunications industry using Python, Pandas, Matplotlib, and Seaborn.

---

## Overview

This project analyzes the **IBM Telco Customer Churn** dataset (`7,043` customers, `21` variables) to quantify overall customer attrition, identify the strongest observable churn segments across contract types, tenure cohorts, payment methods, and monthly charges, and translate empirical findings into practical, measurable retention recommendations.

All calculations, summary tables, high-resolution charts, and notebook outputs are generated programmatically from the raw dataset and validated by an automated `pytest` test suite.

---

## Business Problem

Acquiring new telecommunications subscribers is substantially more expensive than retaining existing ones. Broad, untargeted retention promotions waste budget on low-risk customers while missing the cohorts most likely to cancel.

To help retention teams focus outreach effectively, this analysis answers seven core operational questions:

1. What percentage of customers leave?
2. Which contract types experience the highest churn?
3. How does customer tenure affect churn?
4. Which payment methods are associated with higher churn?
5. How do monthly charges relate to churn?
6. What are the three strongest observed churn factors?
7. What practical retention strategies can the company implement?

---

## Dataset Source & Dimensions

- **Primary Reference (Kaggle):** [Telco Customer Churn (`blastchar/telco-customer-churn`)](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- **Direct Programmatic CSV Source (IBM Sample Repository, Apache-2.0):** `https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv`
- **Local File Path:** `data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv`
- **Dataset Dimensions:** `7,043` customer records × `21` columns (`0` duplicate rows, `0` duplicate `customerID` values)

### Data Cleaning Summary
- Converted `TotalCharges` to numeric using `pd.to_numeric(..., errors="coerce")`, uncovering **`11` whitespace (`" "`) records**.
- Investigation confirmed that **all `11` blank `TotalCharges` rows have `tenure == 0`** (newly activated customers on 1-year or 2-year plans who had not yet completed a billing cycle; all `11` have valid `MonthlyCharges` and `Churn == "No"`).
- **Zero records were silently dropped:** all `7,043` customers were retained across cleaning and downstream analysis, and `TenureGroup` and `MonthlyChargesBand` cover `100%` of records (`0` missing assignments).

---

## Technologies Used

- **Python 3.13**
- **Pandas** & **NumPy** — data cleaning, validation, and group-level aggregation
- **Matplotlib** & **Seaborn** — publication-ready statistical charts (`300 DPI`)
- **JupyterLab / nbconvert / nbclient** — interactive, reproducible notebook execution
- **Requests** — programmatic dataset retrieval
- **Pytest** — automated reconciliation, boundary, artifact, and notebook tests

---

## Project Structure

```text
customer-churn-analysis/
│
├── data/
│   └── raw/
│       └── .gitkeep                      # Holds downloaded raw CSV (gitignored)
│
├── notebooks/
│   └── customer_churn_analysis.ipynb     # Fully executed end-to-end analysis notebook
│
├── reports/
│   ├── charts/
│   │   ├── churn_by_contract_type.png
│   │   ├── churn_by_tenure_group.png
│   │   ├── churn_by_payment_method.png
│   │   └── monthly_charges_vs_churn.png
│   ├── contract_churn.csv
│   ├── tenure_churn.csv
│   ├── payment_method_churn.csv
│   ├── monthly_charges_churn.csv
│   └── analysis_summary.json
│
├── src/
│   ├── __init__.py
│   └── analysis.py                       # Programmatic download, cleaning, EDA & plotting
│
├── tests/
│   └── test_analysis.py                  # Automated validation & reconciliation tests
│
├── requirements.txt
├── README.md
└── .gitignore
```

---

## Key Findings

### Overall Churn Baseline
- **Total Customers:** `7,043`
- **Churned Customers:** `1,869`
- **Retained Customers:** `5,174`
- **Overall Churn Rate:** **`26.54%`** (`1,869 / 7,043 × 100`)

### 1. Churn by Contract Type
| Contract Type | Customers | Churned | Retained | Churn Rate (%) |
|---|---:|---:|---:|---:|
| **Month-to-month** | 3,875 | 1,655 | 2,220 | **42.71%** |
| One year | 1,473 | 166 | 1,307 | 11.27% |
| Two year | 1,695 | 48 | 1,647 | 2.83% |

Month-to-month accounts make up `55.02%` of subscribers (`3,875 / 7,043`) yet generate `88.55%` of all churn (`1,655 / 1,869`), with a **`39.88` percentage-point** spread above Two-year contracts.

### 2. Churn by Tenure Group
| Tenure Group | Customers | Churned | Retained | Churn Rate (%) |
|---|---:|---:|---:|---:|
| **0–12 months** | 2,186 | 1,037 | 1,149 | **47.44%** |
| 13–24 months | 1,024 | 294 | 730 | 28.71% |
| 25–48 months | 1,594 | 325 | 1,269 | 20.39% |
| 49–72 months | 2,239 | 213 | 2,026 | 9.51% |

Customer attrition is heavily front-loaded: nearly half (`47.44%`) of customers in their first `0–12 months` leave, declining steadily to `9.51%` among `49–72 months` subscribers (**`37.93` percentage-point** spread).

### 3. Churn by Payment Method
| Payment Method | Customers | Churned | Retained | Churn Rate (%) |
|---|---:|---:|---:|---:|
| **Electronic check** | 2,365 | 1,071 | 1,294 | **45.29%** |
| Mailed check | 1,612 | 308 | 1,304 | 19.11% |
| Bank transfer (automatic) | 1,544 | 258 | 1,286 | 16.71% |
| Credit card (automatic) | 1,522 | 232 | 1,290 | 15.24% |

Electronic check users churn at roughly **three times** the rate of automatic credit card (`15.24%`) and bank transfer (`16.71%`) payers (**`30.04` percentage-point** spread vs. Credit card automatic).

### 4. Monthly Charges vs. Churn
| Monthly Charges Band | Customers | Churned | Retained | Churn Rate (%) |
|---|---:|---:|---:|---:|
| Under $35 | 1,731 | 188 | 1,543 | 10.86% |
| $35–$55 | 889 | 246 | 643 | 27.67% |
| $55–$75 | 1,295 | 351 | 944 | 27.10% |
| **$75–$95** | 1,820 | 662 | 1,158 | **36.37%** |
| $95 and above | 1,308 | 422 | 886 | 32.26% |

- **Retained customers (`n = 5,174`):** Median monthly charge = **`$64.43`**, Mean = `$61.27` (IQR `$25.10`–`$88.40`)
- **Churned customers (`n = 1,869`):** Median monthly charge = **`$79.65`**, Mean = `$74.44` (IQR `$56.15`–`$94.20`)
- Churn is lowest for plans `Under $35` (`10.86%`) and peaks in the `$75–$95` band (`36.37%`, **`25.51` percentage-point** spread).

### Three Strongest Observed Churn Factors
Ranked by observed percentage-point difference across the primary evaluated dimensions (all subgroup sample sizes `n >= 889`):

| Rank | Factor | Highest-Risk Category | Highest-Risk Churn | Highest-Risk Count | Comparison Category | Comparison Churn | Absolute Spread |
|---:|---|---|---:|---:|---|---:|---:|
| **1** | **Contract Type** | Month-to-month | **42.71%** | 3,875 | Two year | 2.83% | **39.88 pp** |
| **2** | **Tenure Group** | 0–12 months | **47.44%** | 2,186 | 49–72 months | 9.51% | **37.93 pp** |
| **3** | **Payment Method** | Electronic check | **45.29%** | 2,365 | Credit card (automatic) | 15.24% | **30.04 pp** |

*(Secondary context: across service add-on columns, `InternetService` (`Fiber optic` `41.89%`, `n = 3,096` vs. `No` internet `7.40%` / `DSL` `18.96%`), `OnlineSecurity` (`No` `41.77%` vs. `No internet service` `7.40%`), and `TechSupport` (`No` `41.64%` vs. `No internet service` `7.40%`) also show strong observational differences linked closely to higher monthly charges and internet plan tiers.)*

---

## Visual Insights

### 1. Customer Churn by Contract Type
![Customer Churn Rate by Contract Type](reports/charts/churn_by_contract_type.png)

### 2. Customer Churn by Tenure Group
![Customer Churn Rate by Tenure Group](reports/charts/churn_by_tenure_group.png)

### 3. Customer Churn by Payment Method
![Customer Churn Rate by Payment Method](reports/charts/churn_by_payment_method.png)

### 4. Monthly Charges vs. Churn
![Monthly Charges vs. Customer Churn](reports/charts/monthly_charges_vs_churn.png)

---

## Retention Recommendations

### 1. Incentivize Month-to-Month Subscribers to Move to Annual or Two-Year Plans
- **Problem Identified:** Month-to-month subscribers represent more than half of the customer base (`3,875` of `7,043`) and account for `1,655` of `1,869` total churned customers.
- **Supporting Numerical Evidence:** Month-to-month contracts experience a `42.71%` churn rate compared with `11.27%` for One-year and `2.83%` for Two-year contracts (`39.88` percentage-point spread).
- **Proposed Action:** Offer targeted contract-upgrade incentives (such as modest multi-month bill credits, price-lock guarantees, or complimentary add-on trials like Online Security or Tech Support) to eligible month-to-month accounts after initial billing cycles.
- **Expected Benefit:** Moves flexible, high-turnover subscribers into commitment tiers associated with lower historical attrition and steadier recurring revenue.
- **Success Metrics:** Month-to-month to annual/2-year conversion rate; randomized A/B holdout churn comparison; cohort retention rate.

### 2. Implement Milestone-Based First-Year Onboarding and Proactive Check-Ins
- **Problem Identified:** Churn peaks sharply during the first 12 months of service at more than 20 percentage points above the overall `26.54%` baseline.
- **Supporting Numerical Evidence:** Customers in the `0–12 months` tenure band show a `47.44%` churn rate (`1,037` of `2,186`), declining to `28.71%` (`13–24 months`), `20.39%` (`25–48 months`), and `9.51%` (`49–72 months`) — a `37.93` percentage-point difference.
- **Proposed Action:** Deploy structured onboarding touchpoints across the first year (activation and first-bill verification, proactive service quality check-ins around months 3 and 6, and priority routing for early-tenure support tickets).
- **Expected Benefit:** Reduces billing confusion and early technical friction before customers decide to cancel during their highest-risk window.
- **Success Metrics:** 90-day, 180-day, and 12-month cohort survival rates; early-tenure ticket resolution times; onboarding CSAT/NPS and 30-day repeat-contact rate.

### 3. Optimize Electronic Check Billing and Promote Autopay Enrollment
- **Problem Identified:** Electronic check payers churn at nearly triple the rate of automatic payment customers.
- **Supporting Numerical Evidence:** Electronic check accounts have a `45.29%` churn rate (`1,071` of `2,365`), versus `15.24%` for Credit card (automatic) (`232` of `1,522`) and `16.71%` for Bank transfer (automatic) (`258` of `1,544`) — a `30.04` percentage-point difference.
- **Proposed Action:** Audit the electronic check workflow for payment failures or checkout friction, improve due-date reminders, and introduce a small one-time statement credit for switching to automatic credit card or bank transfer billing.
- **Expected Benefit:** Cuts manual payment friction and involuntary missed-payment churn while guiding customers toward lower-churn billing channels.
- **Success Metrics:** Electronic check-to-autopay migration rate; failed/late payment incidence by payment method; comparative cohort churn rate between autopay-migrated and control accounts.

---

## Setup & Usage

### 1. Install Dependencies
```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Download the Dataset & Run the Full Analysis Pipeline
The raw dataset CSV is intentionally excluded from Git (`data/raw/*.csv` in `.gitignore`) so repository users retrieve it directly from the upstream source:

```bash
python -m src.analysis
```

This command programmatically downloads `data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv` from IBM's repository if absent, cleans and validates the data, exports all CSVs and `analysis_summary.json` into `reports/`, and generates the four high-resolution charts in `reports/charts/`.

### 3. Execute the Jupyter Notebook
```bash
jupyter lab notebooks/customer_churn_analysis.ipynb
```

Or execute it non-interactively from the command line:
```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/customer_churn_analysis.ipynb
```

### 4. Run Automated Validation Tests
```bash
pytest -v
```

---

## Limitations & Disclaimer

- **Observational Data (No Causal Proof):** All reported differences represent **observational associations**, not proof that any single attribute causes churn. Controlled experiments (A/B tests) are required before projecting causal lift from retention interventions.
- **Feature Overlap / Confounding:** Key attributes are interrelated — for instance, `91.22%` of `0–12 months` customers (`1,994` of `2,186`) are also on `Month-to-month` contracts, and `Fiber optic` plans drive much of the higher monthly charges (`mean = $91.50`).
- **Missing Cost & Margin Data:** Because the dataset omits subscriber acquisition costs, gross margins, discount expenses, and customer service logs, financial ROI and retention percentage gains are intentionally not fabricated.
- **Dataset Disclaimer:** The data originates from IBM's public Telco Customer Churn benchmark dataset (`WA_Fn-UseC_-Telco-Customer-Churn.csv`); results reflect this benchmark sample and should be re-calibrated on live operator telemetry before production decisions.
