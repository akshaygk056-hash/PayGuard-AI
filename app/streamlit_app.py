
import streamlit as st
import pandas as pd
import numpy as np
import sys
import os
import shap
import matplotlib.pyplot as plt

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.risk_engine import predict_transaction

st.set_page_config(
    page_title="PayGuard AI | Risk Intelligence",
    page_icon="🛡️",
    layout="wide"
)

# ---------------- DESIGN ----------------

st.markdown("""
<style>
.stApp {
    background-color: #f7f9fc;
    color: #172b4d;
}
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1450px;
}
h1, h2, h3 {
    color: #142d4e !important;
}
p, label, span {
    color: #334155;
}
[data-testid="stMetric"] {
    background: white;
    border: 1px solid #e2e8f0;
    padding: 20px;
    border-radius: 12px;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
}
[data-testid="stMetricLabel"] {
    color: #64748b !important;
}
[data-testid="stMetricValue"] {
    color: #142d4e !important;
}
section[data-testid="stSidebar"] {
    background: #ffffff;
    border-right: 1px solid #e2e8f0;
}
div.stButton > button {
    background: #174ea6;
    color: white;
    border-radius: 8px;
    border: none;
    padding: 0.6rem 1rem;
}
div.stButton > button:hover {
    background: #123d82;
    color: white;
}
div[data-testid="stFileUploader"] {
    background: white;
    border: 1px dashed #94a3b8;
    border-radius: 12px;
    padding: 15px;
}
</style>
""", unsafe_allow_html=True)

# ---------------- HEADER ----------------

st.markdown("""
# 🛡️ PayGuard AI
### Intelligent Payment Fraud & Risk Detection
""")

st.caption(
    "AI-powered transaction screening | Explainable predictions | Risk analytics"
)

st.info(
    "Research prototype using an anonymised European credit card dataset. "
    "Not connected to live Razorpay payment systems."
)

# ---------------- SIDEBAR ----------------

with st.sidebar:
    st.markdown("## 🛡️ PayGuard AI")
    st.caption("Risk Intelligence Platform")
    st.divider()

    page = st.radio(
        "NAVIGATION",
        ["Overview", "Transaction Analysis", "About the Project"]
    )

    st.divider()
    st.caption("Model: Random Forest")
    st.caption("Explainability: SHAP")
    st.caption("Environment: Research Prototype")

# ---------------- OVERVIEW ----------------

if page == "Overview":

    st.subheader("Risk Management Overview")

    st.write(
        "Upload a transaction CSV to analyse payment risk, "
        "identify suspicious transactions and understand model decisions."
    )

    st.markdown("### Model Performance")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Precision", "85.42%")
    col2.metric("Recall", "82.83%")
    col3.metric("F1 Score", "84.10%")
    col4.metric("PR-AUC", "85.56%")

    st.caption(
        "Metrics from the held-out test split. "
        "Performance may differ on new or real-world payment data."
    )

    st.divider()

    st.markdown("### Getting Started")
    st.write("1. Open Transaction Analysis.")
    st.write("2. Upload a CSV containing the transaction features.")
    st.write("3. Review predicted fraud probabilities and risk levels.")
    st.write("4. Inspect SHAP explanations for individual transactions.")

# ---------------- TRANSACTION ANALYSIS ----------------

elif page == "Transaction Analysis":

    st.subheader("Transaction Risk Analysis")

    uploaded_file = st.file_uploader(
        "Upload transaction CSV",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:
            df = pd.read_csv(uploaded_file)

            # Remove actual labels if present
            df = df.drop(columns=["Class"], errors="ignore")

            st.success(f"Successfully loaded {len(df):,} transactions.")

            st.markdown("### Uploaded Data Preview")
            st.dataframe(df.head(), use_container_width=True)

            if st.button("Analyse Transactions", type="primary"):

                results = []
                probabilities = []

                progress = st.progress(0)
                status = st.empty()

                for i, (_, row) in enumerate(df.iterrows()):

                    result = predict_transaction(row.to_dict())

                    results.append(result)
                    probabilities.append(result["fraud_probability"])

                    if (i + 1) % 100 == 0 or i + 1 == len(df):
                        progress.progress((i + 1) / len(df))
                        status.text(
                            f"Analysing transaction {i + 1:,} of {len(df):,}"
                        )

                result_df = pd.DataFrame(results)

                output_df = df.reset_index(drop=True).copy()
                output_df["Fraud Probability"] = probabilities
                output_df["Prediction"] = result_df["prediction"]
                output_df["Risk Level"] = result_df["risk_level"]

                progress.empty()
                status.empty()

                fraud_count = int((output_df["Prediction"] == 1).sum())
                legitimate_count = len(output_df) - fraud_count

                low_count = int((output_df["Risk Level"] == "LOW").sum())
                medium_count = int((output_df["Risk Level"] == "MEDIUM").sum())
                high_count = int((output_df["Risk Level"] == "HIGH").sum())

                average_probability = np.mean(probabilities)

                st.success("Transaction analysis completed!")

                st.divider()
                st.markdown("### Analysis Summary")

                c1, c2, c3 = st.columns(3)

                c1.metric("Transactions Analysed", f"{len(output_df):,}")
                c2.metric("Potential Fraud Predictions", f"{fraud_count:,}")
                c3.metric("Average Fraud Probability", f"{average_probability:.2f}%")

                st.divider()
                st.markdown("### Risk Analytics")

                chart1, chart2 = st.columns(2)

                with chart1:
                    st.markdown("#### Risk Level Distribution")

                    risk_chart = pd.DataFrame({
                        "Risk Level": ["LOW", "MEDIUM", "HIGH"],
                        "Transactions": [low_count, medium_count, high_count]
                    })

                    st.bar_chart(
                        risk_chart,
                        x="Risk Level",
                        y="Transactions"
                    )

                with chart2:
                    st.markdown("#### Prediction Distribution")

                    prediction_chart = pd.DataFrame({
                        "Prediction": [
                            "Legitimate Prediction",
                            "Potential Fraud Prediction"
                        ],
                        "Transactions": [
                            legitimate_count,
                            fraud_count
                        ]
                    })

                    st.bar_chart(
                        prediction_chart,
                        x="Prediction",
                        y="Transactions"
                    )

                st.divider()
                st.markdown("### Prediction Results")

                st.dataframe(
                    output_df,
                    use_container_width=True,
                    height=350
                )

                csv_data = output_df.to_csv(index=False).encode("utf-8")

                st.download_button(
                    "Download Analysis Report",
                    data=csv_data,
                    file_name="payguard_analysis_report.csv",
                    mime="text/csv"
                )

                st.divider()
                st.markdown("### High-Risk Transactions")

                high_risk = output_df[
                    output_df["Risk Level"] == "HIGH"
                ]

                if not high_risk.empty:
                    st.dataframe(
                        high_risk,
                        use_container_width=True
                    )
                else:
                    st.success("No HIGH-risk transactions detected.")

                st.divider()
                st.markdown("### Transaction Investigation")

                selected_index = st.selectbox(
                    "Select transaction to investigate",
                    output_df.index,
                    format_func=lambda x: f"Transaction {x + 1}"
                )

                selected = output_df.iloc[selected_index]

                st.markdown("#### Selected Transaction")

                a, b, c = st.columns(3)

                a.metric(
                    "Fraud Probability",
                    f"{selected['Fraud Probability']:.2f}%"
                )

                b.metric(
                    "Prediction",
                    "Potential Fraud" if selected["Prediction"] == 1
                    else "Not Flagged"
                )

                c.metric(
                    "Risk Level",
                    selected["Risk Level"]
                )

                # SHAP explanation
                st.markdown("#### Explainable AI — SHAP")

                try:
                    model = predict_transaction.__globals__.get("model")

                    if model is None:
                        import joblib
                        model = joblib.load(
                            os.path.join(
                                os.path.dirname(__file__),
                                "..",
                                "models",
                                "payguard_random_forest.pkl"
                            )
                        )

                    feature_row = df.iloc[[selected_index]]

                    explainer = shap.TreeExplainer(model)
                    shap_values = explainer(feature_row)

                    explanation = shap_values[0]

                    if len(explanation.values.shape) > 1:
                        explanation = explanation[:, 1]

                    fig, ax = plt.subplots(figsize=(10, 5))

                    shap.plots.waterfall(
                        explanation,
                        max_display=10,
                        show=False
                    )

                    st.pyplot(plt.gcf())
                    plt.close()

                    contribution_df = pd.DataFrame({
                        "Feature": feature_row.columns,
                        "SHAP Contribution": explanation.values
                    })

                    contribution_df["Absolute Contribution"] = (
                        contribution_df["SHAP Contribution"].abs()
                    )

                    contribution_df = contribution_df.sort_values(
                        "Absolute Contribution",
                        ascending=False
                    )

                    st.markdown("#### Top Influencing Features")

                    st.dataframe(
                        contribution_df[
                            ["Feature", "SHAP Contribution"]
                        ].head(10),
                        use_container_width=True
                    )

                    st.caption(
                        "SHAP values explain how features influence the "
                        "model output. Positive and negative contributions "
                        "depend on the explained model output."
                    )

                except Exception as e:
                    st.warning(
                        f"SHAP explanation could not be generated: {e}"
                    )

                st.caption(
                    "LOW, MEDIUM and HIGH are provisional probability bands, "
                    "not calibrated business policy."
                )

        except Exception as e:
            st.error(f"Unable to analyse this file: {e}")

# ---------------- ABOUT ----------------

elif page == "About the Project":

    st.subheader("About PayGuard AI")

    st.write("""
    PayGuard AI is an explainable machine-learning research prototype
    designed to identify potentially fraudulent payment transactions.

    **Core technologies**
    - Python
    - Scikit-learn Random Forest
    - XGBoost and Logistic Regression for model comparison
    - SHAP explainability
    - Streamlit dashboard

    **Dataset**

    The project uses the anonymised European Credit Card Fraud Detection
    dataset. It does not use actual Razorpay customer or transaction data.

    **Objective**

    Demonstrate how machine learning and explainable AI can support
    transaction risk screening and fraud investigation.
    """)

    st.markdown("### Important Limitations")

    st.warning("""
    This is an academic research prototype. It has not been integrated
    with a payment gateway, and its predictions should not be used to
    block real customer payments.
    """)

# ---------------- FOOTER ----------------

st.divider()

st.caption(
    "PayGuard AI | Explainable AI-Powered Payment Risk Detection | Research Prototype"
)



       