"""
Step 2: Risk Analyst EDA & Portfolio Segmentation (25,000 Indian Loan Profiles)
-------------------------------------------------------------------------------
Dataset: Personal Loan Default Risk & Credit Score (CIBIL) — Kaggle
Source : https://www.kaggle.com/datasets/mansiaggarwal88/india-personal-loan-default-risk-cibil-2026

Computes:
  - Data quality & missing-value audit
  - Portfolio baseline KPIs & collateral-adjusted Expected Loss
  - Risk segmentation across CIBIL bands, FOIR (DTI), Late Payments,
    Credit Utilization, Existing Loans, Employment Type, and Collateral
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd

from risk_utils import add_risk_features, get_lgd_series


def run_risk_analysis():
    data_path = Path("data/india_personal_loan_default_risk_2026.csv")
    if not data_path.exists():
        raise FileNotFoundError("Run step1_download_data.py first to download the Kaggle dataset.")

    outputs_dir = Path("outputs")
    outputs_dir.mkdir(exist_ok=True)

    df = pd.read_csv(data_path)
    df = add_risk_features(df)
    df["lgd"] = get_lgd_series(df)

    # 1. Data quality audit
    missing_by_col = {k: int(v) for k, v in df.isna().sum().items() if v > 0}
    duplicates = int(df["applicant_id"].duplicated().sum())

    # 2. Portfolio baseline KPIs
    total_borrowers = int(len(df))
    total_defaults = int(df["default_flag"].sum())
    default_rate = float(df["default_flag"].mean())
    total_exposure = int(df["loan_amount_requested_inr"].sum())
    defaulted_exposure = int(df.loc[df["default_flag"] == 1, "loan_amount_requested_inr"].sum())
    estimated_portfolio_loss = round(
        float((df.loc[df["default_flag"] == 1, "loan_amount_requested_inr"] * df.loc[df["default_flag"] == 1, "lgd"]).sum()),
        2,
    )

    summary = {
        "dataset_name": "Personal Loan Default Risk & Credit Score (CIBIL) — 2026",
        "dataset_url": "https://www.kaggle.com/datasets/mansiaggarwal88/india-personal-loan-default-risk-cibil-2026",
        "total_borrowers": total_borrowers,
        "total_defaults": total_defaults,
        "overall_default_rate": round(default_rate, 4),
        "total_loan_exposure_inr": total_exposure,
        "defaulted_loan_exposure_inr": defaulted_exposure,
        "estimated_portfolio_loss_inr": estimated_portfolio_loss,
        "avg_cibil_score": round(float(df["cibil_score"].mean()), 1),
        "missing_values_by_column": missing_by_col,
        "duplicate_applicant_ids": duplicates,
    }

    # 3. Risk Analyst segmentation buckets
    df["cibil_band"] = pd.cut(
        df["cibil_score"],
        bins=[0, 549, 649, 749, 900],
        labels=["Subprime (<550)", "Near-Prime (550-649)", "Prime (650-749)", "Super-Prime (750+)"],
    )
    df["foir_band"] = pd.cut(
        df["total_foir_ratio"],
        bins=[-0.01, 0.25, 0.40, 0.55, 10.0],
        labels=["Low (<25%)", "Moderate (25-40%)", "Elevated (40-55%)", "Critical (>55%)"],
    )
    df["late_payments_band"] = pd.cut(
        df["late_payments_last_12m"],
        bins=[-1, 0, 1, 2, 20],
        labels=["0 Late", "1 Late", "2 Late", "3+ Late"],
    )
    df["utilization_band"] = pd.cut(
        df["credit_utilization_ratio_pct"],
        bins=[-1, 30, 50, 70, 101],
        labels=["Low (<=30%)", "Moderate (30-50%)", "High (50-70%)", "Severe (>70%)"],
    )
    df["existing_loans_band"] = pd.cut(
        df["existing_loans_count"],
        bins=[-1, 0, 1, 2, 10],
        labels=["0 Loans", "1 Loan", "2 Loans", "3+ Loans"],
    )

    segment_columns = {
        "CIBIL Score Band": "cibil_band",
        "Total FOIR (DTI) Band": "foir_band",
        "Late Payments (Last 12m)": "late_payments_band",
        "Credit Utilization Band": "utilization_band",
        "Existing Active Loans": "existing_loans_band",
        "Employment Type": "employment_type",
        "City Tier": "city_tier",
        "Collateral Provided": "collateral_provided",
    }

    segment_frames = []
    print("=" * 78)
    print("INDIAN PERSONAL LOAN PORTFOLIO CREDIT RISK SUMMARY (25,000 PROFILES)")
    print("=" * 78)
    print(f"Total Applicants         : {total_borrowers:,}")
    print(f"Total Defaults           : {total_defaults:,} ({default_rate:.2%})")
    print(f"Total Loan Exposure      : INR {total_exposure:,} (INR {total_exposure / 1e7:.2f} Cr)")
    print(f"Defaulted Loan Exposure  : INR {defaulted_exposure:,} (INR {defaulted_exposure / 1e7:.2f} Cr)")
    print(f"Est. Credit Loss (LGD)   : INR {estimated_portfolio_loss:,.0f} (INR {estimated_portfolio_loss / 1e7:.2f} Cr)")
    print(f"Average CIBIL Score      : {summary['avg_cibil_score']}")
    print(f"Missing Values Found     : {missing_by_col}")
    print("=" * 78)

    for label, col in segment_columns.items():
        grp = (
            df.groupby(col, observed=False)
            .agg(
                borrowers=("applicant_id", "count"),
                defaults=("default_flag", "sum"),
                default_rate=("default_flag", "mean"),
                avg_cibil=("cibil_score", "mean"),
                avg_loan_inr=("loan_amount_requested_inr", "mean"),
                total_exposure_inr=("loan_amount_requested_inr", "sum"),
            )
            .reset_index()
        )
        grp.rename(columns={col: "segment_value"}, inplace=True)
        grp.insert(0, "segment_type", label)
        grp["segment_value"] = grp["segment_value"].astype(str)
        grp["default_rate"] = grp["default_rate"].round(4)
        grp["avg_cibil"] = grp["avg_cibil"].round(0).astype(int)
        grp["avg_loan_inr"] = grp["avg_loan_inr"].round(0).astype(int)
        segment_frames.append(grp)

        print(f"\n--- Default Rate by {label} ---")
        display_df = grp[["segment_value", "borrowers", "defaults", "default_rate", "avg_cibil", "avg_loan_inr"]].copy()
        display_df["default_rate"] = (display_df["default_rate"] * 100).round(2).astype(str) + "%"
        print(display_df.to_string(index=False))

    all_segments = pd.concat(segment_frames, ignore_index=True)
    all_segments.to_csv(outputs_dir / "segment_analysis.csv", index=False)

    with open(outputs_dir / "risk_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\nSaved analyst reports to outputs/risk_summary.json and outputs/segment_analysis.csv")


if __name__ == "__main__":
    run_risk_analysis()
