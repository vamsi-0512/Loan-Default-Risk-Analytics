"""
Step 4: Generate Standalone Executive Credit Risk Report (HTML)
---------------------------------------------------------------
Built on the 25,000-profile Kaggle Indian Personal Loan & CIBIL Dataset.
Creates outputs/executive_risk_report.html — a recruiter-ready visual report
that can be opened in any browser or printed to PDF.
"""

import json
from pathlib import Path
import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from risk_utils import (
    ALL_CAT_FEATURES,
    ALL_NUM_FEATURES,
    add_risk_features,
    classify_risk_tier,
    explain_borrower_risk,
)


def build_report():
    outputs_dir = Path("outputs")
    with open(outputs_dir / "risk_summary.json") as f:
        summary = json.load(f)
    segments = pd.read_csv(outputs_dir / "segment_analysis.csv")
    models_df = pd.read_csv(outputs_dir / "model_comparison.csv")
    policy_df = pd.read_csv(outputs_dir / "policy_cutoffs.csv")
    df = pd.read_csv("data/india_personal_loan_default_risk_2026.csv")
    bundle = joblib.load("models/best_model.joblib")

    # Score real high-risk Kaggle applicant APP113377
    sample_id = "APP113377"
    brw = df[df["applicant_id"] == sample_id].copy()
    brw_feat = add_risk_features(brw)[ALL_NUM_FEATURES + ALL_CAT_FEATURES]
    brw_pd = float(bundle["pipeline"].predict_proba(brw_feat)[0, 1])
    brw_dec = classify_risk_tier(
        brw_pd,
        float(brw["loan_amount_requested_inr"].iloc[0]),
        str(brw["collateral_provided"].iloc[0]),
    )
    brw_reasons = explain_borrower_risk(bundle["pipeline"], brw, top_n=4)

    # Chart 1: Default Rate by CIBIL Band
    cibil_seg = segments[segments["segment_type"] == "CIBIL Score Band"].copy()
    cibil_seg["default_rate_pct"] = (cibil_seg["default_rate"] * 100).round(2)
    fig_cibil = px.bar(
        cibil_seg,
        x="segment_value",
        y="default_rate_pct",
        text="default_rate_pct",
        title="Default Rate (%) by CIBIL Score Band",
        labels={"segment_value": "CIBIL Band", "default_rate_pct": "Default Rate (%)"},
        color="default_rate_pct",
        color_continuous_scale="Reds",
    )
    fig_cibil.update_traces(texttemplate="%{text}%", textposition="outside")
    fig_cibil.update_layout(coloraxis_showscale=False, height=340, margin=dict(t=50, b=30))

    # Chart 2: Default Rate by Late Payments
    late_seg = segments[segments["segment_type"] == "Late Payments (Last 12m)"].copy()
    late_seg["default_rate_pct"] = (late_seg["default_rate"] * 100).round(2)
    fig_late = px.bar(
        late_seg,
        x="segment_value",
        y="default_rate_pct",
        text="default_rate_pct",
        title="Default Rate (%) by Late Payments (Last 12m)",
        labels={"segment_value": "Late Payments", "default_rate_pct": "Default Rate (%)"},
        color="default_rate_pct",
        color_continuous_scale="Oranges",
    )
    fig_late.update_traces(texttemplate="%{text}%", textposition="outside")
    fig_late.update_layout(coloraxis_showscale=False, height=340, margin=dict(t=50, b=30))

    # Chart 3: Policy Trade-off Curve
    fig_policy = go.Figure()
    fig_policy.add_trace(
        go.Scatter(
            x=policy_df["pd_cutoff"] * 100,
            y=policy_df["approval_rate"] * 100,
            mode="lines+markers",
            name="Approval Rate (%)",
            line=dict(color="#2563EB", width=3),
        )
    )
    fig_policy.add_trace(
        go.Scatter(
            x=policy_df["pd_cutoff"] * 100,
            y=policy_df["loss_reduction_pct"] * 100,
            mode="lines+markers",
            name="Expected Loss Prevented (%)",
            line=dict(color="#DC2626", width=3),
        )
    )
    fig_policy.add_vline(x=12, line_dash="dash", line_color="#111827")
    fig_policy.update_layout(
        title="Lending Policy Trade-off: Approval Rate vs. Expected Loss Reduction (5,000-Loan Test Set)",
        xaxis_title="PD Cutoff Threshold (%)",
        yaxis_title="Percentage (%)",
        height=350,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )

    chart1_html = fig_cibil.to_html(full_html=False, include_plotlyjs="cdn")
    chart2_html = fig_late.to_html(full_html=False, include_plotlyjs=False)
    chart3_html = fig_policy.to_html(full_html=False, include_plotlyjs=False)

    model_rows = "".join(
        f"<tr><td><b>{r['model']}</b></td><td>{r['roc_auc']:.4f}</td><td>{r['pr_auc']:.4f}</td><td>{r['gini']:.4f}</td>"
        f"<td>{r['ks_statistic']:.4f}</td><td>{r['brier_score']:.4f}</td>"
        f"<td>{r['precision_at_12pct']*100:.1f}%</td><td>{r['recall_at_12pct']*100:.1f}%</td></tr>"
        for _, r in models_df.iterrows()
    )
    policy_rows = "".join(
        f"<tr><td><b>{r['pd_cutoff_label']}</b></td><td>{r['approval_rate']*100:.2f}%</td>"
        f"<td>{r['defaulters_caught_pct']*100:.2f}%</td><td>{r['approved_portfolio_default_rate']*100:.2f}%</td>"
        f"<td>₹{r['expected_loss_prevented_inr']/1e7:.2f} Cr</td><td>{r['loss_reduction_pct']*100:.1f}%</td></tr>"
        for _, r in policy_df.iterrows()
    )
    reasons_html = "".join(f"<li>{r['reason']}</li>" for r in brw_reasons)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Credit Risk Analyst Executive Report — India Loan Default & CIBIL (25K Profiles)</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; color: #111827; background: #F9FAFB; margin: 0; padding: 32px; }}
  .container {{ max-width: 1080px; margin: 0 auto; background: #FFFFFF; padding: 36px 40px; border-radius: 12px; box-shadow: 0 2px 12px rgba(0,0,0,0.06); }}
  h1 {{ margin: 0 0 6px 0; font-size: 28px; color: #0F172A; }}
  .subtitle {{ color: #475569; margin-bottom: 24px; font-size: 15px; }}
  h2 {{ font-size: 20px; margin-top: 32px; border-bottom: 2px solid #E2E8F0; padding-bottom: 6px; color: #0F172A; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px; margin: 20px 0; }}
  .kpi {{ background: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 10px; padding: 16px; }}
  .kpi .label {{ font-size: 12px; text-transform: uppercase; letter-spacing: 0.04em; color: #64748B; }}
  .kpi .val {{ font-size: 24px; font-weight: 700; color: #0F172A; margin-top: 6px; }}
  .charts-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 20px; margin: 16px 0; }}
  table {{ width: 100%; border-collapse: collapse; margin: 14px 0; font-size: 14px; }}
  th, td {{ text-align: left; padding: 10px 12px; border-bottom: 1px solid #E2E8F0; }}
  th {{ background: #F1F5F9; font-weight: 600; color: #334155; }}
  .card {{ background: #FEF2F2; border-left: 5px solid #DC2626; border-radius: 8px; padding: 20px 24px; margin: 16px 0; }}
  .card-title {{ font-size: 18px; font-weight: 700; color: #991B1B; margin-bottom: 8px; }}
  .rec-box {{ background: #ECFDF5; border-left: 5px solid #059669; border-radius: 8px; padding: 18px 22px; margin-top: 16px; }}
  .disclaimer {{ font-size: 12px; color: #64748B; margin-top: 28px; border-top: 1px solid #E2E8F0; padding-top: 12px; }}
</style>
</head>
<body>
<div class="container">
  <h1>AI-Based Loan Default Prediction &amp; Credit Risk Analytics (India)</h1>
  <div class="subtitle">Credit Risk Analyst Executive Report — Built on 25,000 Real Indian Loan &amp; CIBIL Profiles (Kaggle Dataset)</div>

  <div class="kpi-grid">
    <div class="kpi"><div class="label">Total Applicants</div><div class="val">{summary['total_borrowers']:,}</div></div>
    <div class="kpi"><div class="label">Overall Default Rate</div><div class="val">{summary['overall_default_rate']*100:.2f}%</div></div>
    <div class="kpi"><div class="label">Portfolio Exposure</div><div class="val">₹{summary['total_loan_exposure_inr']/1e7:.2f} Cr</div></div>
    <div class="kpi"><div class="label">Baseline Expected Loss</div><div class="val">₹{summary['estimated_portfolio_loss_inr']/1e7:.2f} Cr</div></div>
  </div>

  <h2>1. Live Borrower Risk Assessment ({sample_id} — Real Kaggle Applicant)</h2>
  <div class="card">
    <div class="card-title">Applicant ID: {sample_id} &nbsp;|&nbsp; Loan Requested: ₹{int(brw['loan_amount_requested_inr'].iloc[0]):,} &nbsp;|&nbsp; CIBIL: {int(brw['cibil_score'].iloc[0])} &nbsp;|&nbsp; Predicted PD: {brw_pd:.1%} ({brw_dec['risk_tier']})</div>
    <p><b>Estimated Expected Loss (LGD={int(brw_dec['lgd_used']*100)}%):</b> ₹{brw_dec['expected_loss']:,.0f}</p>
    <p><b>Important Risk Factors:</b></p>
    <ul>{reasons_html}</ul>
    <p><b>Suggested Action:</b> {brw_dec['suggested_action']}</p>
  </div>

  <h2>2. Portfolio Risk Segmentation Insights</h2>
  <div class="charts-2">
    <div>{chart1_html}</div>
    <div>{chart2_html}</div>
  </div>

  <h2>3. Predictive Model Comparison (Test Set: 5,000 Applicants | Leakage-Free)</h2>
  <table>
    <thead>
      <tr><th>Model</th><th>ROC-AUC</th><th>PR-AUC</th><th>Gini</th><th>KS Stat</th><th>Brier Score</th><th>Precision @12%</th><th>Recall @12%</th></tr>
    </thead>
    <tbody>{model_rows}</tbody>
  </table>
  <p style="font-size:13px; color:#475569;">Selected model: <b>{bundle['model_name']}</b>. Governance note: dropped <code>default_risk_score</code> (target leakage) and excluded <code>gender</code> (fair-lending compliance).</p>

  <h2>4. Lending Policy Cutoff Analysis &amp; Expected Loss Impact</h2>
  {chart3_html}
  <table>
    <thead>
      <tr><th>PD Cutoff</th><th>Approval Rate</th><th>Defaulters Caught</th><th>Approved Portfolio Default Rate</th><th>Expected Loss Prevented</th><th>Loss Reduction %</th></tr>
    </thead>
    <tbody>{policy_rows}</tbody>
  </table>

  <div class="rec-box">
    <b>Recommended Credit Policy Actions:</b>
    <ol>
      <li><b>Deploy a 12% PD underwriting cutoff (~2x portfolio baseline):</b> Retains <b>86.2%</b> loan approval volume while cutting approved defaults from <b>6.14% down to 2.46%</b> and preventing <b>₹2.41 Crore</b> (<b>71.2%</b>) in expected credit losses on the 5,000-applicant test cohort.</li>
      <li><b>Enforce strict Subprime CIBIL (&lt;550) &amp; delinquency triggers:</b> Subprime applicants default at <b>23.77%</b> (31x higher than Prime 650–749), and borrowers with 3+ late payments default at <b>16.37%</b>.</li>
      <li><b>Cap unsecured FOIR and severe utilization:</b> Require collateral or reduced ticket sizes when FOIR exceeds 55% (<b>11.92%</b> default rate) or credit utilization exceeds 70% (<b>17.61%</b> default rate).</li>
    </ol>
  </div>

  <div class="disclaimer">
    Dataset Source: <a href="{summary['dataset_url']}">{summary['dataset_name']}</a> (Kaggle, 25,000 Indian profiles).
  </div>
</div>
</body>
</html>
"""

    report_path = outputs_dir / "executive_risk_report.html"
    report_path.write_text(html, encoding="utf-8")
    print(f"Executive HTML Report generated: {report_path}")


if __name__ == "__main__":
    build_report()
