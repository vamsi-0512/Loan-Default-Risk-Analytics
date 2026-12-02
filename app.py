"""
Interactive AI-Based Loan Default Prediction & Credit Risk Analytics Dashboard
------------------------------------------------------------------------------
Dataset: Personal Loan Default Risk & Credit Score (CIBIL) — 25,000 Indian Profiles
Source : https://www.kaggle.com/datasets/mansiaggarwal88/india-personal-loan-default-risk-cibil-2026

3-Tab Credit Risk Analyst Application:
  1. Borrower Risk Assessment (Enter applicant details directly — no ID required)
  2. Portfolio Risk Analysis (25,000-profile EDA & segmentation diagnostics)
  3. Model Performance & Lending Policy Simulator (Cutoff trade-off slider)

Run with:
    python3 -m streamlit run app.py
"""

import json
from pathlib import Path
import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from risk_utils import (
    ALL_CAT_FEATURES,
    ALL_NUM_FEATURES,
    add_risk_features,
    classify_risk_tier,
    explain_borrower_risk,
    get_lgd_series,
)

KAGGLE_URL = "https://www.kaggle.com/datasets/mansiaggarwal88/india-personal-loan-default-risk-cibil-2026"

st.set_page_config(
    page_title="India Loan Default & CIBIL Risk Analytics",
    page_icon="📊",
    layout="wide",
)


@st.cache_resource
def load_model_bundle():
    model_path = Path("models/best_model.joblib")
    if not model_path.exists():
        return None
    return joblib.load(model_path)


@st.cache_data
def load_outputs():
    summary_path = Path("outputs/risk_summary.json")
    segments_path = Path("outputs/segment_analysis.csv")
    models_path = Path("outputs/model_comparison.csv")
    policy_path = Path("outputs/policy_cutoffs.csv")
    test_pred_path = Path("outputs/test_predictions.csv")
    raw_data_path = Path("data/india_personal_loan_default_risk_2026.csv")

    if not all(
        p.exists()
        for p in [summary_path, segments_path, models_path, policy_path, test_pred_path, raw_data_path]
    ):
        return None

    with open(summary_path) as f:
        summary = json.load(f)

    states = sorted(pd.read_csv(raw_data_path, usecols=["state"])["state"].dropna().unique().tolist())

    return {
        "summary": summary,
        "segments": pd.read_csv(segments_path),
        "model_comparison": pd.read_csv(models_path),
        "policy_cutoffs": pd.read_csv(policy_path),
        "test_predictions": pd.read_csv(test_pred_path),
        "states": states,
    }


def make_pd_gauge(pd_pct: float, tier_color: str) -> go.Figure:
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=pd_pct,
            number={"suffix": "%", "font": {"size": 40, "color": tier_color}},
            title={"text": "Predicted Default Probability (PD)", "font": {"size": 15}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1},
                "bar": {"color": tier_color, "thickness": 0.30},
                "steps": [
                    {"range": [0, 6], "color": "#DCFCE7"},
                    {"range": [6, 18], "color": "#FEF3C7"},
                    {"range": [18, 100], "color": "#FEE2E2"},
                ],
                "threshold": {
                    "line": {"color": "#111827", "width": 3},
                    "thickness": 0.75,
                    "value": pd_pct,
                },
            },
        )
    )
    fig.update_layout(height=240, margin=dict(l=20, r=20, t=40, b=10))
    return fig


DEFAULT_INPUTS = {
    "age": 35,
    "marital_status": "Married",
    "city_tier": "Tier 2",
    "state": "Telangana",
    "employment_type": "Salaried - Private",
    "bank_account_vintage_years": 2.5,
    "monthly_income_inr": 35000,
    "existing_loans_count": 2,
    "existing_emi_monthly_inr": 8000,
    "credit_utilization_ratio_pct": 55.0,
    "num_credit_inquiries_last_6m": 2,
    "late_payments_last_12m": 3,
    "loan_amount_requested_inr": 120000,
    "loan_tenure_months": 48,
    "loan_purpose": "Personal Expense",
    "collateral_provided": "No",
    "cibil_score": 520,
    "interest_rate_offered_pct": 20.0,
}


def init_borrower_state():
    for k, v in DEFAULT_INPUTS.items():
        if k not in st.session_state:
            st.session_state[k] = v


def main():
    st.title("AI-Based Loan Default Prediction & Credit Risk System (India)")
    st.caption(
        "Trained on 25,000 Indian Personal Loan & CIBIL Profiles (Kaggle Dataset) | "
        "Zero Data Leakage (`default_risk_score` excluded) & Fair-Lending Compliant (`gender` excluded)"
    )

    bundle = load_model_bundle()
    outputs = load_outputs()

    if bundle is None or outputs is None:
        st.error(
            "Model or analysis outputs not found. Please run:\n\n"
            "`python3 step1_download_data.py && python3 step2_risk_analysis.py && python3 step3_train_models.py`"
        )
        st.stop()

    init_borrower_state()
    pipeline = bundle["pipeline"]
    test_df = outputs["test_predictions"]

    tab1, tab2, tab3 = st.tabs(
        [
            "1. Borrower Risk Assessment",
            "2. Portfolio Risk Analysis (25K Profiles)",
            "3. Model & Policy Simulator",
        ]
    )

    # ------------------------------------------------------------------
    # TAB 1: BORROWER RISK ASSESSMENT (ENTER NEW APPLICANT — NO ID NEEDED)
    # ------------------------------------------------------------------
    with tab1:
        st.subheader("Live Underwriting & CIBIL Risk Assessment")
        st.caption("Enter new applicant details below (no ID required) — default risk and recommendations update automatically.")

        left_col, right_col = st.columns([1.1, 1.2], gap="large")

        with left_col:
            st.markdown("#### Applicant Profile & Credit Bureau Inputs")
            c1, c2 = st.columns(2)
            with c1:
                age = st.number_input("Age (years)", min_value=21, max_value=70, step=1, key="age")
                cibil_score = st.slider("CIBIL Credit Score", min_value=350, max_value=900, step=1, key="cibil_score")
                monthly_income_inr = st.number_input(
                    "Monthly Income (INR)", min_value=8000, max_value=800000, step=1000, key="monthly_income_inr"
                )
                existing_loans_count = st.number_input(
                    "Existing Active Loans", min_value=0, max_value=10, step=1, key="existing_loans_count"
                )
                existing_emi_monthly_inr = st.number_input(
                    "Existing Monthly EMI (INR)", min_value=0, max_value=250000, step=500, key="existing_emi_monthly_inr"
                )
                credit_utilization_ratio_pct = st.slider(
                    "Credit Utilization Ratio (%)", min_value=0.0, max_value=100.0, step=0.5, key="credit_utilization_ratio_pct"
                )
                late_payments_last_12m = st.number_input(
                    "Late Payments (Last 12m)", min_value=0, max_value=12, step=1, key="late_payments_last_12m"
                )
                num_credit_inquiries_last_6m = st.number_input(
                    "Credit Inquiries (Last 6m)", min_value=0, max_value=12, step=1, key="num_credit_inquiries_last_6m"
                )
            with c2:
                loan_amount_requested_inr = st.number_input(
                    "Loan Amount Requested (INR)", min_value=10000, max_value=2000000, step=5000, key="loan_amount_requested_inr"
                )
                loan_tenure_months = st.selectbox(
                    "Loan Tenure (months)", [12, 18, 24, 36, 48, 60, 72, 84], key="loan_tenure_months"
                )
                interest_rate_offered_pct = st.slider(
                    "Interest Rate Offered (% p.a.)", min_value=10.0, max_value=28.0, step=0.25, key="interest_rate_offered_pct"
                )
                bank_account_vintage_years = st.number_input(
                    "Bank Account Vintage (years)", min_value=0.0, max_value=30.0, step=0.5, key="bank_account_vintage_years"
                )
                employment_type = st.selectbox(
                    "Employment Type",
                    [
                        "Salaried - Private",
                        "Salaried - Government",
                        "Salaried - PSU",
                        "Self-Employed Professional",
                        "Business Owner",
                    ],
                    key="employment_type",
                )
                loan_purpose = st.selectbox(
                    "Loan Purpose",
                    [
                        "Personal Expense",
                        "Wedding",
                        "Home Renovation",
                        "Medical Emergency",
                        "Vehicle Purchase",
                        "Debt Consolidation",
                        "Education",
                        "Business Expansion",
                    ],
                    key="loan_purpose",
                )
                collateral_provided = st.selectbox("Collateral Provided", ["No", "Yes"], key="collateral_provided")
                city_tier = st.selectbox("City Tier", ["Tier 1", "Tier 2", "Tier 3"], key="city_tier")
                state = st.selectbox("State", outputs["states"], key="state")
                marital_status = st.selectbox("Marital Status", ["Married", "Single", "Divorced", "Widowed"], key="marital_status")

        input_df = pd.DataFrame(
            [
                {
                    "age": age,
                    "marital_status": marital_status,
                    "city_tier": city_tier,
                    "state": state,
                    "employment_type": employment_type,
                    "bank_account_vintage_years": bank_account_vintage_years,
                    "monthly_income_inr": monthly_income_inr,
                    "existing_loans_count": existing_loans_count,
                    "existing_emi_monthly_inr": existing_emi_monthly_inr,
                    "credit_utilization_ratio_pct": credit_utilization_ratio_pct,
                    "num_credit_inquiries_last_6m": num_credit_inquiries_last_6m,
                    "late_payments_last_12m": late_payments_last_12m,
                    "loan_amount_requested_inr": loan_amount_requested_inr,
                    "loan_tenure_months": loan_tenure_months,
                    "loan_purpose": loan_purpose,
                    "collateral_provided": collateral_provided,
                    "cibil_score": cibil_score,
                    "interest_rate_offered_pct": interest_rate_offered_pct,
                }
            ]
        )

        enriched_input = add_risk_features(input_df)
        pd_prob = float(pipeline.predict_proba(enriched_input[ALL_NUM_FEATURES + ALL_CAT_FEATURES])[0, 1])
        decision = classify_risk_tier(pd_prob, float(loan_amount_requested_inr), collateral_provided)
        risk_factors = explain_borrower_risk(pipeline, input_df, top_n=4)

        with right_col:
            st.markdown("#### Borrower Risk Assessment Card")

            st.markdown(
                f"""
                <div style="display:grid; grid-template-columns: repeat(3, 1fr); gap:10px; margin-bottom:12px;">
                  <div style="padding:10px 12px; border-radius:8px; border:1px solid rgba(128,128,128,0.25);">
                    <div style="font-size:12px; opacity:0.75;">Loan Requested</div>
                    <div style="font-size:19px; font-weight:700; margin-top:2px;">₹{int(loan_amount_requested_inr):,}</div>
                  </div>
                  <div style="padding:10px 12px; border-radius:8px; border:1px solid rgba(128,128,128,0.25);">
                    <div style="font-size:12px; opacity:0.75;">CIBIL Score</div>
                    <div style="font-size:19px; font-weight:700; margin-top:2px;">{int(cibil_score)}</div>
                  </div>
                  <div style="padding:10px 12px; border-radius:8px; border:1px solid rgba(128,128,128,0.25);">
                    <div style="font-size:12px; opacity:0.75;">Est. Expected Loss</div>
                    <div style="font-size:19px; font-weight:700; margin-top:2px;">₹{decision['expected_loss']:,.0f}</div>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown(
                f"""
                <div style="padding:10px 16px; border-radius:8px; background-color:{decision['badge_color']}18;
                            border-left:5px solid {decision['badge_color']}; margin: 6px 0 12px 0;">
                    <span style="font-weight:700; font-size:17px; color:{decision['badge_color']};">
                        {decision['risk_tier']} ({pd_prob:.1%} Default Probability)
                    </span>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.plotly_chart(
                make_pd_gauge(round(pd_prob * 100, 1), decision["badge_color"]),
                use_container_width=True,
            )

            st.markdown("**Important Risk Factors:**")
            for rf in risk_factors:
                st.markdown(f"- {rf['reason']}")

            st.info(f"**Suggested Action:** {decision['suggested_action']}")

            est_emi = float(enriched_input["estimated_new_emi_inr"].iloc[0])
            foir = float(enriched_input["total_foir_ratio"].iloc[0])
            lti = float(enriched_input["loan_to_annual_income"].iloc[0])
            st.caption(
                f"Affordability Check — Projected New EMI: ₹{est_emi:,.0f}/mo | "
                f"Total FOIR (DTI): {foir:.0%} | Loan-to-Annual-Income: {lti:.0%} | "
                f"LGD: {int(decision['lgd_used']*100)}% | Active Model: {bundle['model_name']}"
            )
            st.caption(f"Dataset Source: [Kaggle — India Personal Loan Default Risk & CIBIL (25,000 profiles)]({KAGGLE_URL})")

    # ------------------------------------------------------------------
    # TAB 2: PORTFOLIO RISK ANALYSIS (25,000 INDIAN PROFILES)
    # ------------------------------------------------------------------
    with tab2:
        st.subheader("Portfolio Credit Risk Segmentation (25,000 Indian Loan Profiles)")
        summary = outputs["summary"]
        segments = outputs["segments"]

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Total Applicants", f"{summary['total_borrowers']:,}")
        k2.metric("Overall Default Rate", f"{summary['overall_default_rate']:.2%}")
        k3.metric("Total Loan Exposure", f"₹{summary['total_loan_exposure_inr'] / 1e7:.2f} Cr")
        k4.metric("Baseline Expected Loss", f"₹{summary['estimated_portfolio_loss_inr'] / 1e7:.2f} Cr")

        st.markdown("---")
        chart_col1, chart_col2 = st.columns(2)

        with chart_col1:
            cibil_seg = segments[segments["segment_type"] == "CIBIL Score Band"].copy()
            cibil_seg["default_rate_pct"] = (cibil_seg["default_rate"] * 100).round(2)
            fig_cibil = px.bar(
                cibil_seg,
                x="segment_value",
                y="default_rate_pct",
                text=cibil_seg["default_rate_pct"].astype(str) + "%",
                title="Default Rate (%) by CIBIL Score Band",
                labels={"segment_value": "CIBIL Band", "default_rate_pct": "Default Rate (%)"},
                color="default_rate_pct",
                color_continuous_scale="Reds",
            )
            fig_cibil.update_layout(coloraxis_showscale=False, height=340)
            st.plotly_chart(fig_cibil, use_container_width=True)

        with chart_col2:
            late_seg = segments[segments["segment_type"] == "Late Payments (Last 12m)"].copy()
            late_seg["default_rate_pct"] = (late_seg["default_rate"] * 100).round(2)
            fig_late = px.bar(
                late_seg,
                x="segment_value",
                y="default_rate_pct",
                text=late_seg["default_rate_pct"].astype(str) + "%",
                title="Default Rate (%) by Late Payments in Last 12 Months",
                labels={"segment_value": "Late Payments (12m)", "default_rate_pct": "Default Rate (%)"},
                color="default_rate_pct",
                color_continuous_scale="Oranges",
            )
            fig_late.update_layout(coloraxis_showscale=False, height=340)
            st.plotly_chart(fig_late, use_container_width=True)

        chart_col3, chart_col4 = st.columns(2)

        with chart_col3:
            foir_seg = segments[segments["segment_type"] == "Total FOIR (DTI) Band"].copy()
            foir_seg["default_rate_pct"] = (foir_seg["default_rate"] * 100).round(2)
            fig_foir = px.bar(
                foir_seg,
                x="segment_value",
                y="default_rate_pct",
                text=foir_seg["default_rate_pct"].astype(str) + "%",
                title="Default Rate (%) by Total FOIR (Debt-to-Income) Band",
                labels={"segment_value": "FOIR Band", "default_rate_pct": "Default Rate (%)"},
                color="default_rate_pct",
                color_continuous_scale="YlOrRd",
            )
            fig_foir.update_layout(coloraxis_showscale=False, height=340)
            st.plotly_chart(fig_foir, use_container_width=True)

        with chart_col4:
            util_seg = segments[segments["segment_type"] == "Credit Utilization Band"].copy()
            util_seg["default_rate_pct"] = (util_seg["default_rate"] * 100).round(2)
            fig_util = px.bar(
                util_seg,
                x="segment_value",
                y="default_rate_pct",
                text=util_seg["default_rate_pct"].astype(str) + "%",
                title="Default Rate (%) by Credit Utilization Band",
                labels={"segment_value": "Credit Utilization", "default_rate_pct": "Default Rate (%)"},
                color="default_rate_pct",
                color_continuous_scale="Blues",
            )
            fig_util.update_layout(coloraxis_showscale=False, height=340)
            st.plotly_chart(fig_util, use_container_width=True)

        st.success(
            "**Key Credit Risk Analyst Findings (25,000 Indian Loan Profiles):**\n"
            "1. **CIBIL Score is the strongest risk separator:** Subprime applicants (`<550`) default at **23.77%** vs Prime (`650–749`) at **0.77%** (~31x risk separation) and Super-Prime (`750+`) at **0.00%**.\n"
            "2. **Recent delinquency predicts repeat default:** Borrowers with **3+ late payments** in the last 12 months default at **16.37%** vs **1.48%** for 0 late payments (~11x jump).\n"
            "3. **Credit stress & FOIR compound risk:** Severe credit utilization (`>70%`) drives **17.61%** defaults (vs **1.98%** below 30%), and Critical FOIR (`>55%`) drives **11.92%** defaults (vs **2.14%** below 25%).\n"
            "4. **Collateral nearly halves default frequency:** Secured loans default at **3.59%** vs **6.85%** for unsecured loans."
        )

    # ------------------------------------------------------------------
    # TAB 3: MODEL PERFORMANCE & LENDING POLICY SIMULATOR
    # ------------------------------------------------------------------
    with tab3:
        st.subheader("Model Evaluation & Lending Policy Cutoff Simulator")

        comp_df = outputs["model_comparison"].copy()
        st.markdown("#### Model Comparison (Out-of-Sample Test Set: 5,000 Indian Applicants)")
        st.dataframe(
            comp_df[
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
            ].rename(
                columns={
                    "model": "Model",
                    "roc_auc": "ROC-AUC",
                    "pr_auc": "PR-AUC",
                    "gini": "Gini",
                    "ks_statistic": "KS Stat",
                    "brier_score": "Brier Score (lower=better)",
                    "precision_at_12pct": "Precision @12%",
                    "recall_at_12pct": "Recall @12%",
                    "f1_at_12pct": "F1 @12%",
                }
            ),
            width="stretch",
            hide_index=True,
        )
        st.caption(
            f"Selected Production Model: **{bundle['model_name']}** — achieved top ROC-AUC (0.8725), top PR-AUC (0.3910), "
            "lowest Brier calibration error (0.0457), and full regulatory transparency."
        )

        st.markdown("---")
        st.markdown("#### Interactive Lending Policy Cutoff Simulator")
        st.write(
            "Slide the **Probability of Default (PD) Cutoff** below to simulate holding or declining high-risk applications "
            "and quantify the exact trade-off between **Approval Volume** and **Expected Credit Losses Prevented**."
        )

        cutoff_pct = st.slider(
            "Flag / Hold Applications for Underwriter Review if Predicted PD >=",
            min_value=4,
            max_value=40,
            value=12,
            step=1,
            format="%d%%",
        )
        cutoff = cutoff_pct / 100.0

        y_true = test_df["default_flag"].values
        y_prob = test_df["predicted_pd"].values
        loan_amts = test_df["loan_amount_requested_inr"].values
        lgds = get_lgd_series(test_df)

        flagged = y_prob >= cutoff
        approved = ~flagged
        baseline_loss = float((loan_amts[y_true == 1] * lgds[y_true == 1]).sum())
        loss_prevented = float((loan_amts[flagged & (y_true == 1)] * lgds[flagged & (y_true == 1)]).sum())
        approval_rate = float(approved.mean())
        defaulters_caught = float((flagged & (y_true == 1)).sum() / max(int(y_true.sum()), 1))
        approved_default_rate = float((approved & (y_true == 1)).sum() / max(int(approved.sum()), 1))

        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Loan Approval Rate", f"{approval_rate:.1%}")
        s2.metric("Defaulters Caught", f"{defaulters_caught:.1%}")
        s3.metric(
            "Approved Default Rate",
            f"{approved_default_rate:.2%}",
            delta=f"{(approved_default_rate - y_true.mean()) * 100:.2f} pp vs baseline",
            delta_color="inverse",
        )
        s4.metric(
            "Expected Loss Prevented",
            f"₹{loss_prevented / 1e7:.2f} Cr",
            delta=f"{loss_prevented / max(baseline_loss, 1):.1%} loss reduction",
        )

        policy_df = outputs["policy_cutoffs"].copy()
        fig_tradeoff = go.Figure()
        fig_tradeoff.add_trace(
            go.Scatter(
                x=policy_df["pd_cutoff"] * 100,
                y=policy_df["approval_rate"] * 100,
                mode="lines+markers",
                name="Loan Approval Rate (%)",
                line=dict(color="#2563EB", width=3),
            )
        )
        fig_tradeoff.add_trace(
            go.Scatter(
                x=policy_df["pd_cutoff"] * 100,
                y=policy_df["loss_reduction_pct"] * 100,
                mode="lines+markers",
                name="Expected Loss Prevented (%)",
                line=dict(color="#DC2626", width=3),
            )
        )
        fig_tradeoff.add_vline(x=cutoff_pct, line_dash="dash", line_color="#111827")
        fig_tradeoff.update_layout(
            title="Policy Trade-off Curve: Approval Rate vs. Expected Loss Reduction (5,000-Loan Test Cohort)",
            xaxis_title="PD Cutoff Threshold (%)",
            yaxis_title="Percentage (%)",
            height=360,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig_tradeoff, use_container_width=True)


if __name__ == "__main__":
    main()
