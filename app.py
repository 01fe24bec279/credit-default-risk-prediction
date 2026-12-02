
from datetime import datetime

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Credit Risk Intelligence",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)


# --------------------------------------------------
# LOAD MACHINE LEARNING MODEL
# --------------------------------------------------

@st.cache_resource
def load_model():
    return joblib.load("credit_default_model.pkl")


model = load_model()


# --------------------------------------------------
# SESSION HISTORY
# --------------------------------------------------

if "assessment_history" not in st.session_state:
    st.session_state.assessment_history = []


# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>

.stApp {
    background-color: #0B1120;
    color: #E5E7EB;
}

[data-testid="stSidebar"] {
    background-color: #111827;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

h1, h2, h3 {
    color: #F8FAFC;
}

.metric-card {
    background: linear-gradient(135deg, #182337, #202E46);
    padding: 22px;
    border-radius: 15px;
    border: 1px solid #2D3B52;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.title("🏦 Credit Risk Intelligence")

st.markdown(
    "### AI-Powered Credit Default Risk Assessment"
)

st.caption(
    "Machine learning-based analysis of customer credit behaviour "
    "and repayment patterns."
)

st.divider()


# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------

st.sidebar.title("Credit Risk Intelligence")
st.sidebar.markdown("---")

st.sidebar.info(
    "Predict customer default risk using financial "
    "information and historical repayment behaviour."
)

st.sidebar.markdown("### Navigation")

selected_page = st.sidebar.radio(
    "Go to",
    [
        "📊 Dashboard",
        "📄 Credit Assessment",
        "📈 Model Insights"
    ],
    label_visibility="collapsed"
)


# ==================================================
# PAGE 1: DASHBOARD
# ==================================================

if selected_page == "📊 Dashboard":

    st.subheader("Credit Risk Overview")

    st.markdown("### Model Performance")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Model", "LightGBM")

    with col2:
        st.metric("Accuracy", "75.96%")

    with col3:
        st.metric("ROC-AUC", "0.772")

    with col4:
        st.metric("F1-Score", "0.530")

    st.divider()

    st.markdown("### Classification Performance")

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Recall", "61.30%")

    with col2:
        st.metric("Precision", "46.70%")

    st.markdown("### Model Metrics Comparison")

    metrics_df = pd.DataFrame({
        "Metric": [
            "Accuracy",
            "Precision",
            "Recall",
            "F1-Score"
        ],
        "Score": [
            75.96,
            46.70,
            61.30,
            53.01
        ]
    })

    fig = go.Figure(
        data=[
            go.Bar(
                x=metrics_df["Metric"],
                y=metrics_df["Score"],
                text=metrics_df["Score"].astype(str) + "%",
                textposition="auto"
            )
        ]
    )

    fig.update_layout(
        title="Validation Performance Metrics",
        yaxis_title="Score (%)",
        yaxis_range=[0, 100],
        template="plotly_dark",
        height=400
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.info(
        "These performance metrics are based on the previously "
        "recorded LightGBM validation results."
    )

    st.divider()

    st.subheader("About the Prediction System")

    st.markdown("""
    This platform uses a trained **LightGBM classification model**
    to assess the likelihood of credit card default.

    The model analyses multiple customer attributes, including:

    - Applicant characteristics
    - Credit limit
    - Repayment status
    - Bill amounts
    - Payment amounts

    The system generates a prediction to assist in identifying
    customers who may have a higher likelihood of default.
    """)

    st.info(
        "This tool is intended for educational and analytical purposes. "
        "Predictions should not be used as the sole basis for financial decisions."
    )


# ==================================================
# PAGE 2: CREDIT ASSESSMENT
# ==================================================

elif selected_page == "📄 Credit Assessment":

    st.divider()

    st.header("Customer Credit Assessment")

    st.markdown(
        "Enter the customer's financial details and repayment history "
        "to evaluate credit default risk."
    )


    # ----------------------------------------------
    # APPLICANT PROFILE
    # ----------------------------------------------

    st.subheader("👤 Applicant Profile")

    col1, col2, col3 = st.columns(3)

    with col1:
        limit_bal = st.number_input(
            "Credit Limit (NT$)",
            min_value=10000,
            max_value=1000000,
            value=100000,
            step=10000
        )

    with col2:
        age = st.number_input(
            "Age",
            min_value=18,
            max_value=100,
            value=30
        )

    with col3:
        sex = st.selectbox(
            "Gender",
            options=[1, 2],
            format_func=lambda x: "Male" if x == 1 else "Female"
        )

    col1, col2 = st.columns(2)

    with col1:
        education = st.selectbox(
            "Education Level",
            options=[1, 2, 3, 4, 5, 6, 0],
            format_func=lambda x: {
                1: "Graduate School",
                2: "University",
                3: "High School",
                4: "Others",
                5: "Unknown",
                6: "Unknown",
                0: "Unknown"
            }[x]
        )

    with col2:
        marriage = st.selectbox(
            "Marital Status",
            options=[1, 2, 3, 0],
            format_func=lambda x: {
                1: "Married",
                2: "Single",
                3: "Others",
                0: "Unknown"
            }[x]
        )


    # ----------------------------------------------
    # REPAYMENT HISTORY
    # ----------------------------------------------

    st.subheader("📅 Repayment History")

    st.markdown(
        "Specify the repayment status for each of the previous six months."
    )

    repayment_options = {
        -2: "No consumption",
        -1: "Paid duly",
         0: "Revolving credit",
         1: "1 month delay",
         2: "2 months delay",
         3: "3 months delay",
         4: "4 months delay",
         5: "5 months delay",
         6: "6 months delay",
         7: "7 months delay",
         8: "8 months delay",
         9: "9+ months delay"
    }

    col1, col2, col3 = st.columns(3)

    with col1:
        pay_0 = st.selectbox(
            "Most Recent Month (PAY_0)",
            options=list(repayment_options.keys()),
            format_func=lambda x: repayment_options[x],
            index=2
        )

    with col2:
        pay_2 = st.selectbox(
            "Month - 2 (PAY_2)",
            options=list(repayment_options.keys()),
            format_func=lambda x: repayment_options[x],
            index=2
        )

    with col3:
        pay_3 = st.selectbox(
            "Month - 3 (PAY_3)",
            options=list(repayment_options.keys()),
            format_func=lambda x: repayment_options[x],
            index=2
        )

    col1, col2, col3 = st.columns(3)

    with col1:
        pay_4 = st.selectbox(
            "Month - 4 (PAY_4)",
            options=list(repayment_options.keys()),
            format_func=lambda x: repayment_options[x],
            index=2
        )

    with col2:
        pay_5 = st.selectbox(
            "Month - 5 (PAY_5)",
            options=list(repayment_options.keys()),
            format_func=lambda x: repayment_options[x],
            index=2
        )

    with col3:
        pay_6 = st.selectbox(
            "Month - 6 (PAY_6)",
            options=list(repayment_options.keys()),
            format_func=lambda x: repayment_options[x],
            index=2
        )


    # ----------------------------------------------
    # BILL AMOUNT HISTORY
    # ----------------------------------------------

    st.subheader("🧾 Bill Amount History")

    st.markdown(
        "Enter the customer's bill amount for each month."
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        bill_amt1 = st.number_input(
            "Most Recent Bill (BILL_AMT1)",
            value=0
        )

    with col2:
        bill_amt2 = st.number_input(
            "Bill Amount - Month 2 (BILL_AMT2)",
            value=0
        )

    with col3:
        bill_amt3 = st.number_input(
            "Bill Amount - Month 3 (BILL_AMT3)",
            value=0
        )

    col1, col2, col3 = st.columns(3)

    with col1:
        bill_amt4 = st.number_input(
            "Bill Amount - Month 4 (BILL_AMT4)",
            value=0
        )

    with col2:
        bill_amt5 = st.number_input(
            "Bill Amount - Month 5 (BILL_AMT5)",
            value=0
        )

    with col3:
        bill_amt6 = st.number_input(
            "Bill Amount - Month 6 (BILL_AMT6)",
            value=0
        )


    # ----------------------------------------------
    # PAYMENT AMOUNT HISTORY
    # ----------------------------------------------

    st.subheader("💰 Payment Amount History")

    st.markdown(
        "Enter the actual payment amount made by the customer for each month."
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        pay_amt1 = st.number_input(
            "Most Recent Payment (PAY_AMT1)",
            min_value=0,
            value=0
        )

    with col2:
        pay_amt2 = st.number_input(
            "Payment Amount - Month 2 (PAY_AMT2)",
            min_value=0,
            value=0
        )

    with col3:
        pay_amt3 = st.number_input(
            "Payment Amount - Month 3 (PAY_AMT3)",
            min_value=0,
            value=0
        )

    col1, col2, col3 = st.columns(3)

    with col1:
        pay_amt4 = st.number_input(
            "Payment Amount - Month 4 (PAY_AMT4)",
            min_value=0,
            value=0
        )

    with col2:
        pay_amt5 = st.number_input(
            "Payment Amount - Month 5 (PAY_AMT5)",
            min_value=0,
            value=0
        )

    with col3:
        pay_amt6 = st.number_input(
            "Payment Amount - Month 6 (PAY_AMT6)",
            min_value=0,
            value=0
        )


    # ----------------------------------------------
    # CREDIT DEFAULT PREDICTION
    # ----------------------------------------------

    st.divider()

    st.header("🎯 Credit Default Risk Prediction")

    st.markdown(
        "Click the button below to analyse the customer profile "
        "and generate a credit default prediction."
    )

    if st.button(
        "🔍 Predict Credit Default Risk",
        use_container_width=True
    ):

        # Arrange all 23 features in the correct model order
        customer_data = pd.DataFrame([{
            'LIMIT_BAL': limit_bal,
            'SEX': sex,
            'EDUCATION': education,
            'MARRIAGE': marriage,
            'AGE': age,

            'PAY_0': pay_0,
            'PAY_2': pay_2,
            'PAY_3': pay_3,
            'PAY_4': pay_4,
            'PAY_5': pay_5,
            'PAY_6': pay_6,

            'BILL_AMT1': bill_amt1,
            'BILL_AMT2': bill_amt2,
            'BILL_AMT3': bill_amt3,
            'BILL_AMT4': bill_amt4,
            'BILL_AMT5': bill_amt5,
            'BILL_AMT6': bill_amt6,

            'PAY_AMT1': pay_amt1,
            'PAY_AMT2': pay_amt2,
            'PAY_AMT3': pay_amt3,
            'PAY_AMT4': pay_amt4,
            'PAY_AMT5': pay_amt5,
            'PAY_AMT6': pay_amt6
        }])

        # Generate prediction
        prediction = model.predict(customer_data)[0]

        # Get prediction probabilities
        probabilities = model.predict_proba(customer_data)[0]

        non_default_probability = probabilities[0] * 100
        default_probability = probabilities[1] * 100

        # Capture assessment timestamp
        assessment_time = datetime.now().strftime(
            "%d-%m-%Y %I:%M:%S %p"
        )

        st.success("Customer assessment completed!")

        st.markdown("### Assessment Information")

        st.write(
            "Assessment Date & Time:",
            assessment_time
        )

        # Display prediction results
        st.subheader("Prediction Results")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Non-Default Probability",
                f"{non_default_probability:.2f}%"
            )

        with col2:
            st.metric(
                "Default Probability",
                f"{default_probability:.2f}%"
            )

        # Risk category
        if default_probability < 30:
            risk_category = "Low Risk"
            st.success(f"🟢 {risk_category}")

        elif default_probability < 60:
            risk_category = "Medium Risk"
            st.warning(f"🟡 {risk_category}")

        else:
            risk_category = "High Risk"
            st.error(f"🔴 {risk_category}")

        st.caption(
            "Risk category reflects probability ranges, while the "
            "prediction is based on a 50% classification threshold."
        )

        # Final prediction
        if prediction == 1:
            st.error("⚠️ Model Prediction: Likely to Default")
        else:
            st.success("✅ Model Prediction: Likely to Not Default")

        # Probability visualization
        st.subheader("Default Probability")

        probability_chart = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=default_probability,
                number={"suffix": "%"},
                title={"text": "Default Probability"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": "#EF4444"},
                    "steps": [
                        {"range": [0, 30], "color": "#D1FAE5"},
                        {"range": [30, 60], "color": "#FEF3C7"},
                        {"range": [60, 100], "color": "#FEE2E2"}
                    ]
                }
            )
        )

        probability_chart.update_layout(
            height=350,
            paper_bgcolor="#0B1120",
            font_color="white"
        )

        st.plotly_chart(
            probability_chart,
            use_container_width=True
        )

        # Display customer data
        with st.expander("View Customer Input Data"):
            st.dataframe(
                customer_data,
                use_container_width=True
            )

        st.caption(
            "This prediction is generated by a machine learning model "
            "and is intended for educational and analytical purposes only."
        )

        # Save assessment in session history
        st.session_state.assessment_history.append({
            "Date & Time": assessment_time,
            "Default Probability": round(default_probability, 2),
            "Prediction": (
                "Default" if prediction == 1 else "Non-Default"
            ),
            "Risk Category": risk_category
        })

    # Show history whenever the Credit Assessment page is opened
    st.divider()
    st.subheader("Recent Customer Assessments")

    if st.session_state.assessment_history:
        history_df = pd.DataFrame(
            st.session_state.assessment_history
        )

        st.dataframe(
            history_df,
            use_container_width=True
        )
    else:
        st.info("No customer assessments recorded yet.")


# ==================================================
# PAGE 3: MODEL INSIGHTS
# ==================================================

elif selected_page == "📈 Model Insights":

    st.header("📈 Model Insights")

    st.markdown("### Current Deployed Model: LightGBM")

    st.write(
        "This section presents model performance and explainability "
        "information for the credit default prediction system."
    )

    st.markdown("### Validation Performance")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Accuracy", "75.96%")

    with col2:
        st.metric("Recall", "61.30%")

    with col3:
        st.metric("F1-Score", "53.01%")

    st.divider()

    st.subheader("Model Explainability")

    st.info(
        "SHAP feature-importance visualisations can be added here "
        "using the actual results exported from your Colab notebook. "
        "No feature-importance values are fabricated in this section."
    )

    st.subheader("About Model Interpretation")

    st.write(
        "Model explainability helps identify which customer attributes "
        "and repayment patterns influence the model's predictions. "
        "These explanations describe model behaviour and do not establish "
        "causal relationships."
    )
