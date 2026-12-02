# AI-Based Loan Default Prediction & CIBIL Credit Risk Analytics System (India)

A **Credit Risk Analyst** portfolio project trained on **25,000 Indian Personal Loan & CIBIL Profiles** from Kaggle. It combines **portfolio risk segmentation**, **leakage-free Probability of Default (PD) modeling**, **borrower-level risk factor explainability**, an **interactive lending policy simulator**, and a **standalone executive HTML report**.

---

## Dataset Source (Public Kaggle Link)
* **Dataset:** Personal Loan Default Risk & Credit Score (CIBIL) — 25,000 Indian Profiles
* **Kaggle URL:** https://www.kaggle.com/datasets/mansiaggarwal88/india-personal-loan-default-risk-cibil-2026
* **Local File:** `data/india_personal_loan_default_risk_2026.csv` (25,000 rows × 22 columns, **6.14%** default rate, **₹396.14 Crore** total exposure)

### Credit Risk Governance Highlights
1. **Zero Data Leakage:** Dropped `default_risk_score` prior to modeling because it is a derived risk score not available prior to underwriting.
2. **Fair-Lending Compliance:** Excluded `gender` from predictive scoring features.
3. **Real Missing-Value Handling:** Imputed real missing values (`bank_account_vintage_years`: 375, `existing_emi_monthly_inr`: 500, `num_credit_inquiries_last_6m`: 250) inside `scikit-learn` `Pipeline` transformers.
4. **Indian Banking Affordability Engineering:** Engineered reducing-balance EMI, Existing DTI, **Total FOIR (Fixed Obligation to Income Ratio)**, and Loan-to-Annual-Income ratio.

---

## Project Structure
```text
Default Project/
├── step1_download_data.py        # Step 1: Download & verify 25,000-row Kaggle CSV into data/
├── step2_risk_analysis.py        # Step 2: Portfolio KPIs & risk segmentation (CIBIL, FOIR, Late Payments, Utilization)
├── step3_train_models.py         # Step 3: Train & compare LR, Random Forest, LightGBM + Lending Policy Cutoff Table
├── step4_generate_report.py      # Step 4: Generate standalone HTML Executive Risk Report
├── risk_utils.py                 # Shared FOIR feature engineering, risk tier rules & plain-English explainability
├── app.py                        # 3-Tab Interactive Streamlit Credit Risk Dashboard
├── analysis_walkthrough.ipynb    # Step-by-step Jupyter Notebook for GitHub / interactive learning
├── data/                         # india_personal_loan_default_risk_2026.csv (25,000 rows)
├── models/                       # Saved production pipeline (best_model.joblib)
├── outputs/                      # Analyst reports, policy cutoff table & executive_risk_report.html
└── requirements.txt
```

---

## How to Run (Step by Step)
```bash
# 1. Install dependencies (if needed)
pip install -r requirements.txt

# 2. Download & verify the Kaggle dataset
python3 step1_download_data.py

# 3. Run Portfolio Risk Analysis (EDA & Segmentation)
python3 step2_risk_analysis.py

# 4. Train & Evaluate Models + Policy Cutoff Analysis
python3 step3_train_models.py

# 5. Generate Standalone Executive HTML Report
python3 step4_generate_report.py

# 6. Launch Interactive 3-Tab Streamlit Dashboard
python3 -m streamlit run app.py
```

---

## Key Results (Out-of-Sample Test Set: 5,000 Indian Loan Applicants)

### Model Comparison (Leakage-Free)
| Model | ROC-AUC | PR-AUC | Gini | KS Stat | Brier Score | Recall @12% |
|---|---:|---:|---:|---:|---:|---:|
| **Logistic Regression (Selected)** | **0.8725** | **0.3910** | **0.7450** | **0.5934** | **0.0457** | **65.5%** |
| LightGBM | 0.8721 | 0.3712 | 0.7441 | 0.5938 | 0.0466 | 62.2% |
| Random Forest | 0.8703 | 0.3721 | 0.7405 | 0.5976 | 0.0474 | 64.2% |

### Portfolio Risk Segmentation Findings (25,000 Profiles)
* **CIBIL Score (`<550` Subprime):** **23.77%** default rate vs **0.77%** for Prime (`650–749`) — **~31x risk separation** (`0.00%` for Super-Prime `750+`).
* **Late Payments (`3+` in last 12m):** **16.37%** default rate vs **1.48%** for `0` late payments (**~11x jump**).
* **Credit Utilization (`>70%`):** **17.61%** default rate vs **1.98%** below 30% (**~9x jump**).
* **Total FOIR / DTI (`>55%`):** **11.92%** default rate vs **2.14%** below 25% (**~5.6x jump**).
* **Collateral:** Collateralized loans default at **3.59%** vs **6.85%** for unsecured loans.

### Lending Policy Business Impact (at `>= 12%` PD Cutoff)
* **Approval Rate:** **86.2%** of applications approved automatically
* **Defaulters Caught:** **65.5%** of defaulting borrowers intercepted pre-disbursement
* **Approved Portfolio Default Rate:** Reduced from **6.14%** baseline down to **2.46%**
* **Estimated Expected Loss Prevented (Collateral-Adjusted LGD):** **₹2.41 Crore** (**71.2%** loss reduction on the 5,000-loan test cohort)
