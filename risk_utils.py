"""
Shared Helper Functions for Feature Engineering, Risk Tiering & Explainability
------------------------------------------------------------------------------
Dataset: Personal Loan Default Risk & Credit Score (CIBIL) — 25,000 Indian Profiles
Source : https://www.kaggle.com/datasets/mansiaggarwal88/india-personal-loan-default-risk-cibil-2026

Key Credit Risk Governance Decisions:
  1. Dropped `default_risk_score` to prevent target/data leakage.
  2. Excluded `gender` from predictive scoring for fair-lending compliance.
  3. Engineered Indian banking affordability ratios including FOIR
     (Fixed Obligation to Income Ratio).
"""

import numpy as np
import pandas as pd

# Raw numeric input features used in modeling (excludes leakage & ID columns)
RAW_NUM_FEATURES = [
    "age",
    "bank_account_vintage_years",
    "monthly_income_inr",
    "existing_loans_count",
    "existing_emi_monthly_inr",
    "credit_utilization_ratio_pct",
    "num_credit_inquiries_last_6m",
    "late_payments_last_12m",
    "loan_amount_requested_inr",
    "loan_tenure_months",
    "cibil_score",
    "interest_rate_offered_pct",
]

# Raw categorical features (excludes `gender` for fair-lending governance)
RAW_CAT_FEATURES = [
    "marital_status",
    "city_tier",
    "state",
    "employment_type",
    "loan_purpose",
    "collateral_provided",
]

ENGINEERED_FEATURES = [
    "estimated_new_emi_inr",
    "existing_dti_ratio",
    "total_foir_ratio",
    "loan_to_annual_income",
]

ALL_NUM_FEATURES = RAW_NUM_FEATURES + ENGINEERED_FEATURES
ALL_CAT_FEATURES = RAW_CAT_FEATURES

# Assumed Loss Given Default (LGD) for personal loans: 60% unsecured, 35% collateralized
UNSECURED_LGD = 0.60
SECURED_LGD = 0.35


def calculate_monthly_emi(principal: pd.Series, annual_rate_pct: pd.Series, tenure_months: pd.Series) -> pd.Series:
    """Standard reducing-balance EMI calculation used by Indian banks/NBFCs."""
    r = (annual_rate_pct.fillna(18.0) / 100.0) / 12.0
    n = tenure_months.clip(lower=1)
    factor = np.power(1.0 + r, n)
    emi = np.where(r > 0, principal * r * factor / np.maximum(factor - 1.0, 1e-9), principal / n)
    return pd.Series(np.round(emi, 2), index=principal.index)


def add_risk_features(df: pd.DataFrame) -> pd.DataFrame:
    """Engineer Indian banking credit risk & affordability ratios (FOIR, DTI, Leverage)."""
    data = df.copy()
    safe_income = data["monthly_income_inr"].clip(lower=1)
    safe_existing_emi = data["existing_emi_monthly_inr"].fillna(0.0).clip(lower=0.0)

    # 1. Estimated monthly EMI on the requested loan
    data["estimated_new_emi_inr"] = calculate_monthly_emi(
        data["loan_amount_requested_inr"],
        data["interest_rate_offered_pct"],
        data["loan_tenure_months"],
    )

    # 2. Existing Debt-to-Income Ratio (existing EMIs / monthly income)
    data["existing_dti_ratio"] = np.clip(safe_existing_emi / safe_income, 0.0, 2.0).round(4)

    # 3. Total FOIR (Fixed Obligation to Income Ratio = existing EMIs + new EMI / income)
    data["total_foir_ratio"] = np.clip(
        (safe_existing_emi + data["estimated_new_emi_inr"]) / safe_income, 0.0, 2.5
    ).round(4)

    # 4. Loan-to-Annual-Income Leverage Ratio
    data["loan_to_annual_income"] = (data["loan_amount_requested_inr"] / (safe_income * 12.0)).round(4)

    return data


def get_lgd_series(df: pd.DataFrame) -> np.ndarray:
    """Return collateral-adjusted Loss Given Default (35% if collateral provided, 60% unsecured)."""
    return np.where(df["collateral_provided"].astype(str).str.lower() == "yes", SECURED_LGD, UNSECURED_LGD)


def classify_risk_tier(default_prob: float, loan_amount: float, collateral_provided: str = "No") -> dict:
    """
    Map calibrated Probability of Default (PD) to Risk Tier, Expected Loss, and Action.
    Thresholds calibrated for a ~6.1% portfolio baseline default rate:
      - Low Risk    : PD < 6%  (below portfolio average)
      - Medium Risk : 6% <= PD < 18% (1x to 3x portfolio average)
      - High Risk   : PD >= 18% (3x+ portfolio average)
    """
    lgd = SECURED_LGD if str(collateral_provided).lower() == "yes" else UNSECURED_LGD
    expected_loss = round(default_prob * loan_amount * lgd, 2)

    if default_prob >= 0.18:
        tier = "High Predicted Risk"
        badge_color = "#DC2626"
        action = (
            "Conduct additional affordability assessment, verify existing EMI obligations "
            "and CIBIL bureau report, or decline / require collateral before lending."
        )
    elif default_prob >= 0.06:
        tier = "Medium Predicted Risk"
        badge_color = "#D97706"
        action = (
            "Refer to credit underwriter for manual verification; consider reducing "
            "sanctioned loan amount, adjusting tenure, or pricing risk-based interest."
        )
    else:
        tier = "Low Predicted Risk"
        badge_color = "#16A34A"
        action = (
            "Approve loan under standard personal loan terms following routine KYC "
            "and income statement verification."
        )

    return {
        "risk_tier": tier,
        "badge_color": badge_color,
        "lgd_used": lgd,
        "expected_loss": expected_loss,
        "suggested_action": action,
    }


def _feature_to_plain_english(feature_name: str, row: pd.Series) -> str:
    """Translate raw feature names into borrower-specific plain-English credit risk drivers."""
    if feature_name == "cibil_score":
        score = int(row["cibil_score"])
        return f"Weak CIBIL credit score ({score} — below prime 700+ benchmark)"
    if feature_name == "late_payments_last_12m":
        cnt = int(row["late_payments_last_12m"])
        return f"Recent payment delinquencies ({cnt} late payment{'s' if cnt != 1 else ''} in last 12 months)"
    if feature_name == "credit_utilization_ratio_pct":
        pct = float(row["credit_utilization_ratio_pct"])
        return f"High credit utilization ({pct:.1f}% of available credit limit)"
    if feature_name == "existing_loans_count":
        cnt = int(row["existing_loans_count"])
        return f"Multiple existing loans ({cnt} active loans)"
    if feature_name == "total_foir_ratio":
        pct = float(row["total_foir_ratio"]) * 100
        return f"High total debt-to-income / FOIR ({pct:.0f}% of monthly income)"
    if feature_name == "existing_dti_ratio":
        pct = float(row["existing_dti_ratio"]) * 100
        return f"Heavy existing EMI burden ({pct:.0f}% of monthly income)"
    if feature_name == "existing_emi_monthly_inr":
        emi = int(round(float(row["existing_emi_monthly_inr"]))) if pd.notna(row["existing_emi_monthly_inr"]) else 0
        return f"High existing monthly EMI obligations (₹{emi:,}/month)"
    if feature_name == "num_credit_inquiries_last_6m":
        cnt = int(round(float(row["num_credit_inquiries_last_6m"]))) if pd.notna(row["num_credit_inquiries_last_6m"]) else 0
        return f"Frequent recent credit inquiries ({cnt} inquiries in last 6 months)"
    if feature_name == "interest_rate_offered_pct":
        rate = float(row["interest_rate_offered_pct"])
        return f"Elevated risk-priced interest rate ({rate:.1f}% p.a.)"
    if feature_name == "loan_to_annual_income":
        ratio = float(row["loan_to_annual_income"])
        return f"High requested loan relative to annual income ({ratio:.0%})"
    if feature_name == "loan_amount_requested_inr":
        amt = int(row["loan_amount_requested_inr"])
        return f"Large requested loan exposure (₹{amt:,})"
    if feature_name == "estimated_new_emi_inr":
        emi = int(round(float(row["estimated_new_emi_inr"])))
        return f"High projected monthly EMI (₹{emi:,}/month)"
    if feature_name == "bank_account_vintage_years":
        yrs = float(row["bank_account_vintage_years"]) if pd.notna(row["bank_account_vintage_years"]) else 0.0
        return f"Short banking history ({yrs:.1f} years account vintage)"
    if feature_name == "collateral_provided":
        return f"Unsecured loan exposure (Collateral: {row['collateral_provided']})"
    if feature_name == "employment_type":
        return f"Employment segment risk profile ({row['employment_type']})"
    if feature_name == "loan_purpose":
        return f"Higher historical default rate for loan purpose ({row['loan_purpose']})"
    if feature_name == "city_tier":
        return f"Geographic risk segment ({row['city_tier']})"
    if feature_name == "monthly_income_inr":
        inc = int(row["monthly_income_inr"])
        return f"Constrained monthly income (₹{inc:,})"
    if feature_name == "loan_tenure_months":
        return f"Extended repayment tenure ({int(row['loan_tenure_months'])} months)"
    if feature_name == "age":
        return f"Borrower age risk band ({int(row['age'])} years)"
    return feature_name.replace("_", " ").title()


def explain_borrower_risk(pipeline, borrower_df: pd.DataFrame, top_n: int = 4) -> list[dict]:
    """
    Compute per-borrower feature risk contributions using exact TreeSHAP (LightGBM)
    or exact standardized log-odds contributions (Logistic Regression), grouped back
    to business-readable parent features.
    """
    enriched = add_risk_features(borrower_df)
    row = enriched.iloc[0]

    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]

    X_transformed = preprocessor.transform(enriched[ALL_NUM_FEATURES + ALL_CAT_FEATURES])
    X_dense = X_transformed.toarray() if hasattr(X_transformed, "toarray") else np.asarray(X_transformed)

    num_names = list(ALL_NUM_FEATURES)
    ohe = preprocessor.named_transformers_["cat"].named_steps["encoder"]
    cat_ohe_names = list(ohe.get_feature_names_out(ALL_CAT_FEATURES))
    transformed_names = num_names + cat_ohe_names

    if hasattr(classifier, "booster_"):
        contribs = classifier.predict(X_dense, pred_contrib=True)[0][:-1]
    elif hasattr(classifier, "coef_"):
        contribs = classifier.coef_[0] * X_dense[0]
    else:
        contribs = getattr(classifier, "feature_importances_", np.ones(len(transformed_names)))

    grouped = {}
    for feat_name, val in zip(transformed_names, contribs):
        parent = feat_name
        for cat in ALL_CAT_FEATURES:
            if feat_name.startswith(f"{cat}_"):
                parent = cat
                break
        grouped[parent] = grouped.get(parent, 0.0) + float(val)

    sorted_factors = sorted(grouped.items(), key=lambda x: x[1], reverse=True)

    top_risk_factors = []
    for feat, score in sorted_factors:
        if score > 0.12:
            top_risk_factors.append(
                {
                    "feature": feat,
                    "impact_score": round(score, 3),
                    "reason": _feature_to_plain_english(feat, row),
                }
            )
        if len(top_risk_factors) >= top_n:
            break

    if not top_risk_factors:
        top_risk_factors.append(
            {
                "feature": "profile",
                "impact_score": 0.0,
                "reason": "No major risk triggers detected — strong CIBIL score, clean payment history, and healthy FOIR",
            }
        )

    return top_risk_factors
