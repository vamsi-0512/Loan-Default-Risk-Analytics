"""
Step 3: Train, Compare & Evaluate Credit Risk Models on 25,000 Indian Loan Profiles
-----------------------------------------------------------------------------------
Dataset: Personal Loan Default Risk & Credit Score (CIBIL) — Kaggle
Source : https://www.kaggle.com/datasets/mansiaggarwal88/india-personal-loan-default-risk-cibil-2026

Governance & Leakage Prevention:
  - Dropped `default_risk_score` (target leakage)
  - Excluded `gender` (fair-lending compliance)
  - Handled missing values inside sklearn Pipelines (zero data leakage)

Compares 3 Credit Risk Models on a Stratified 80/20 Split (20,000 train / 5,000 test):
  1. Logistic Regression
  2. Random Forest
  3. LightGBM (with exact native TreeSHAP explainability)

Outputs:
  - models/best_model.joblib
  - outputs/model_comparison.csv
  - outputs/policy_cutoffs.csv
  - outputs/test_predictions.csv
"""

from pathlib import Path
import warnings
import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from risk_utils import (
    ALL_CAT_FEATURES,
    ALL_NUM_FEATURES,
    add_risk_features,
    classify_risk_tier,
    explain_borrower_risk,
    get_lgd_series,
)

warnings.filterwarnings("ignore", message="X does not have valid feature names")


def compute_ks_statistic(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Kolmogorov-Smirnov statistic: max separation between TPR and FPR."""
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    return float(np.max(tpr - fpr))


def build_preprocessor() -> ColumnTransformer:
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, ALL_NUM_FEATURES),
            ("cat", categorical_transformer, ALL_CAT_FEATURES),
        ]
    )


def build_policy_cutoff_table(test_df: pd.DataFrame, y_true: np.ndarray, y_prob: np.ndarray) -> pd.DataFrame:
    """
    Risk Analyst Policy Cutoff Table (Test Cohort: 5,000 Applicants):
    Simulates holding/declining loans with Predicted PD >= cutoff to quantify
    Approval Rate, Defaulters Caught, Approved Portfolio Default Rate, and
    Collateral-Adjusted Expected Loss Prevented (INR).
    """
    rows = []
    total_defaults = int(y_true.sum())
    loan_amounts = test_df["loan_amount_requested_inr"].values
    lgds = get_lgd_series(test_df)
    baseline_loss = float((loan_amounts[y_true == 1] * lgds[y_true == 1]).sum())

    for cutoff in [0.05, 0.08, 0.12, 0.18, 0.25, 0.35]:
        flagged = y_prob >= cutoff
        approved = ~flagged

        approval_rate = float(approved.mean())
        defaulters_caught = int((flagged & (y_true == 1)).sum())
        recall_defaulters = defaulters_caught / max(total_defaults, 1)

        approved_defaults = int((approved & (y_true == 1)).sum())
        approved_count = int(approved.sum())
        post_cutoff_default_rate = approved_defaults / max(approved_count, 1)

        loss_prevented = float((loan_amounts[flagged & (y_true == 1)] * lgds[flagged & (y_true == 1)]).sum())
        loss_reduction_pct = loss_prevented / max(baseline_loss, 1.0)

        rows.append(
            {
                "pd_cutoff": cutoff,
                "pd_cutoff_label": f">= {int(cutoff * 100)}%",
                "approval_rate": round(approval_rate, 4),
                "flagged_for_review_pct": round(1.0 - approval_rate, 4),
                "defaulters_caught_pct": round(recall_defaulters, 4),
                "approved_portfolio_default_rate": round(post_cutoff_default_rate, 4),
                "expected_loss_prevented_inr": round(loss_prevented, 0),
                "loss_reduction_pct": round(loss_reduction_pct, 4),
            }
        )

    return pd.DataFrame(rows)


def train_and_evaluate():
    data_path = Path("data/india_personal_loan_default_risk_2026.csv")
    if not data_path.exists():
        raise FileNotFoundError("Run step1_download_data.py first.")

    models_dir = Path("models")
    outputs_dir = Path("outputs")
    models_dir.mkdir(exist_ok=True)
    outputs_dir.mkdir(exist_ok=True)

    df = pd.read_csv(data_path)
    df_enriched = add_risk_features(df)

    X = df_enriched[ALL_NUM_FEATURES + ALL_CAT_FEATURES]
    y = df_enriched["default_flag"].values

    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X,
        y,
        df.index.values,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    candidate_models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, C=1.0, random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=250,
            max_depth=10,
            min_samples_leaf=20,
            random_state=42,
            n_jobs=-1,
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=250,
            learning_rate=0.04,
            max_depth=5,
            num_leaves=23,
            min_child_samples=40,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=42,
            verbose=-1,
        ),
    }

    # Operational risk evaluation cutoff = 12% PD (~2x the 6.14% portfolio default rate)
    eval_threshold = 0.12
    comparison_rows = []
    trained_pipelines = {}
    test_probs = {}

    for name, clf in candidate_models.items():
        pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", clf),
            ]
        )
        pipe.fit(X_train, y_train)
        y_prob = pipe.predict_proba(X_test)[:, 1]
        y_pred = (y_prob >= eval_threshold).astype(int)

        auc = roc_auc_score(y_test, y_prob)
        pr_auc = average_precision_score(y_test, y_prob)
        gini = 2.0 * auc - 1.0
        ks = compute_ks_statistic(y_test, y_prob)
        brier = brier_score_loss(y_test, y_prob)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

        comparison_rows.append(
            {
                "model": name,
                "roc_auc": round(auc, 4),
                "pr_auc": round(pr_auc, 4),
                "gini": round(gini, 4),
                "ks_statistic": round(ks, 4),
                "brier_score": round(brier, 4),
                "precision_at_12pct": round(prec, 4),
                "recall_at_12pct": round(rec, 4),
                "f1_at_12pct": round(f1, 4),
                "tp": int(tp),
                "fp": int(fp),
                "tn": int(tn),
                "fn": int(fn),
            }
        )
        trained_pipelines[name] = pipe
        test_probs[name] = y_prob

    comparison_df = pd.DataFrame(comparison_rows).sort_values("roc_auc", ascending=False)
    comparison_df.to_csv(outputs_dir / "model_comparison.csv", index=False)

    print("=" * 94)
    print("MODEL COMPARISON REPORT (Out-of-Sample Test Set: 5,000 Indian Loan Applicants | Cutoff = 12%)")
    print("=" * 94)
    print(
        comparison_df[
            [
                "model",
                "roc_auc",
                "pr_auc",
                "gini",
                "ks_statistic",
                "brier_score",
                "precision_at_12pct",
                "recall_at_12pct",
                "f1_at_12pct",
            ]
        ].to_string(index=False)
    )

    selected_name = str(comparison_df.iloc[0]["model"])
    best_pipeline = trained_pipelines[selected_name]
    best_probs = test_probs[selected_name]

    model_bundle = {
        "pipeline": best_pipeline,
        "model_name": selected_name,
        "features": ALL_NUM_FEATURES + ALL_CAT_FEATURES,
        "metrics": comparison_df.iloc[0].to_dict(),
    }
    joblib.dump(model_bundle, models_dir / "best_model.joblib")
    print(f"\nSelected Production Model: {selected_name} -> saved to models/best_model.joblib")

    # Save test predictions for interactive policy simulator
    test_df = df.loc[idx_test].copy()
    test_df["predicted_pd"] = np.round(best_probs, 4)
    test_df.to_csv(outputs_dir / "test_predictions.csv", index=False)

    # Lending Policy Cutoff Table
    policy_df = build_policy_cutoff_table(test_df, y_test, best_probs)
    policy_df.to_csv(outputs_dir / "policy_cutoffs.csv", index=False)

    print("\n" + "=" * 94)
    print("LENDING POLICY CUTOFF ANALYSIS (5,000-Applicant Test Cohort | Collateral-Adjusted LGD)")
    print("=" * 94)
    display_policy = policy_df.copy()
    for col in ["approval_rate", "defaulters_caught_pct", "approved_portfolio_default_rate", "loss_reduction_pct"]:
        display_policy[col] = (display_policy[col] * 100).round(2).astype(str) + "%"
    print(
        display_policy[
            [
                "pd_cutoff_label",
                "approval_rate",
                "defaulters_caught_pct",
                "approved_portfolio_default_rate",
                "expected_loss_prevented_inr",
                "loss_reduction_pct",
            ]
        ].to_string(index=False)
    )

    # Live verification on a real high-risk applicant from the Kaggle dataset (APP112402)
    sample_id = "APP112402"
    brw = df[df["applicant_id"] == sample_id].copy()
    brw_features = add_risk_features(brw)[ALL_NUM_FEATURES + ALL_CAT_FEATURES]
    brw_pd = float(best_pipeline.predict_proba(brw_features)[0, 1])
    decision = classify_risk_tier(
        brw_pd,
        float(brw["loan_amount_requested_inr"].iloc[0]),
        str(brw["collateral_provided"].iloc[0]),
    )
    reasons = explain_borrower_risk(best_pipeline, brw, top_n=4)

    print("\n" + "=" * 94)
    print(f"LIVE BORROWER RISK ASSESSMENT ({sample_id} — Real Kaggle Profile)")
    print("=" * 94)
    print(f"Applicant ID                  : {sample_id}")
    print(f"Loan Requested                : INR {int(brw['loan_amount_requested_inr'].iloc[0]):,}")
    print(f"CIBIL Score                   : {int(brw['cibil_score'].iloc[0])}")
    print(f"Predicted Default Probability : {brw_pd:.1%}")
    print(f"Risk Tier                     : {decision['risk_tier']}")
    print(f"Estimated Expected Loss       : INR {decision['expected_loss']:,.0f} (LGD={int(decision['lgd_used']*100)}%)")
    print("Important Risk Factors:")
    for r in reasons:
        print(f"  - {r['reason']}")
    print(f"Suggested Action              : {decision['suggested_action']}")


if __name__ == "__main__":
    train_and_evaluate()
