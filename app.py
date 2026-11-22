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
# CUSTOM CSS DESIGN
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
    "Machine learning-based analysis of customer credit behaviour and repayment patterns."
)

st.divider()

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.title("Credit Risk Intelligence")
st.sidebar.markdown("---")

st.sidebar.info(
    "Predict customer default risk using financial "
    "information and historical repayment behaviour."
)

st.sidebar.markdown("### Navigation")
st.sidebar.markdown("📊 Dashboard")
st.sidebar.markdown("🧾 Credit Assessment")
st.sidebar.markdown("📈 Model Insights")

# --------------------------------------------------
# DASHBOARD OVERVIEW
# --------------------------------------------------

st.subheader("Credit Risk Overview")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Model", "LightGBM")

with col2:
    st.metric("Model Accuracy", "75.96%")

with col3:
    st.metric("ROC-AUC Score", "0.772")

st.divider()

# --------------------------------------------------
# MODEL INFORMATION
# --------------------------------------------------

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
