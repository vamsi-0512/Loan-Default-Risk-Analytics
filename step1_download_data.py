"""
Step 1: Download & Verify the Kaggle Indian Personal Loan Default Risk Dataset
------------------------------------------------------------------------------
Dataset: Personal Loan Default Risk & Credit Score (CIBIL) — 25,000 Indian profiles
Source : https://www.kaggle.com/datasets/mansiaggarwal88/india-personal-loan-default-risk-cibil-2026
File   : data/india_personal_loan_default_risk_2026.csv
"""

from pathlib import Path
import urllib.request
import zipfile
import pandas as pd

KAGGLE_PAGE_URL = "https://www.kaggle.com/datasets/mansiaggarwal88/india-personal-loan-default-risk-cibil-2026"
KAGGLE_API_ZIP_URL = "https://www.kaggle.com/api/v1/datasets/download/mansiaggarwal88/india-personal-loan-default-risk-cibil-2026"
DATA_DIR = Path("data")
CSV_PATH = DATA_DIR / "india_personal_loan_default_risk_2026.csv"


def ensure_dataset() -> Path:
    DATA_DIR.mkdir(exist_ok=True)
    if not CSV_PATH.exists():
        zip_path = DATA_DIR / "kaggle_india_loans.zip"
        print(f"Downloading dataset from Kaggle:\n  {KAGGLE_PAGE_URL}")
        urllib.request.urlretrieve(KAGGLE_API_ZIP_URL, zip_path)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(DATA_DIR)
        zip_path.unlink(missing_ok=True)

    df = pd.read_csv(CSV_PATH)
    print("=" * 72)
    print("DATASET VERIFIED — INDIA PERSONAL LOAN DEFAULT RISK & CIBIL (2026)")
    print("=" * 72)
    print(f"Source URL         : {KAGGLE_PAGE_URL}")
    print(f"Local File         : {CSV_PATH}")
    print(f"Shape              : {df.shape[0]:,} rows x {df.shape[1]} columns")
    print(f"Default Rate       : {df['default_flag'].mean():.2%} ({int(df['default_flag'].sum()):,} defaults)")
    print(f"Total Loan Request : INR {df['loan_amount_requested_inr'].sum():,}")
    missing = df.isna().sum()
    missing = missing[missing > 0]
    print("Missing Values     :")
    for col, cnt in missing.items():
        print(f"  - {col}: {cnt:,} ({cnt / len(df):.2%})")
    print("=" * 72)
    return CSV_PATH


if __name__ == "__main__":
    ensure_dataset()
