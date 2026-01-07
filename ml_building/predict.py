# streamlit_app.py
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

st.set_page_config(
    page_title="Integrated Credit Scoring",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Sidebar: Mode Selection ---
st.sidebar.title("⚙️ Settings")
mode = st.sidebar.radio("Run mode", ("Local (load models)", "API (call FastAPI)"))
api_url = st.sidebar.text_input("FastAPI URL", "http://127.0.0.1:8000/predict")

# Load local models if selected
classifier = regressor = expected_features = None
metrics_data = {}

if mode == "Local (load models)":
    try:
        # CLASSIFIERS
        classifiers = {
            "logistic_regression": joblib.load("saved_models/logistic_regression_classifier.pkl"),
            "random_forest": joblib.load("saved_models/random_forest_classifier.pkl"),
            "xgboost": joblib.load("saved_models/xgboost_classifier.pkl"),
            "lightgbm": joblib.load("saved_models/lightgbm_classifier.pkl")
        }
        # REGRESSORS
        regressors = {
            "random_forest": joblib.load("saved_models/random_forest_regressor.pkl"),
            "xgboost": joblib.load("saved_models/xgboost_regressor.pkl"),
            "lightgbm": joblib.load("saved_models/lightgbm_regressor.pkl")
        }
        expected_features = joblib.load("saved_models/expected_features.pkl")

        # Load metrics if saved
        metrics_data = joblib.load("saved_models/metrics_data.pkl")
    except Exception as e:
        st.sidebar.error(f"Failed to load models: {e}")
        st.stop()

# --- UI theme ---
st.markdown("""
<style>
.stApp { background-color: #0e0f12; color: #d6d6d6; }
.card { padding: 18px; border-radius: 10px; background-color: #111216; box-shadow: 0 2px 8px rgba(0,0,0,0.6); }
.muted { color: #9aa0a6; }
.big-num { font-size:32px; font-weight:700; color:#00e676; }
</style>
""", unsafe_allow_html=True)

st.title("🌓 Integrated Credit Scoring Dashboard (Dark Mode)")
st.write("Enter customer data, then hit Predict. Choose local or API mode on the left.")

# --- Input Form ---
with st.form("input_form", clear_on_submit=False):
    st.subheader("Customer Input")
    c1, c2, c3 = st.columns(3)
    with c1:
        credit_limit = st.number_input("Credit Limit", value=5000.0, min_value=0.0, step=100.0)
        current_balance = st.number_input("Current Balance", value=2000.0, min_value=0.0, step=100.0)
        annual_income = st.number_input("Annual Income", value=50000.0, min_value=0.0, step=1000.0)
    with c2:
        bureau_score_at_opening = st.number_input("Bureau Score at Opening", value=650.0, min_value=300.0, max_value=900.0)
        months_since_last_delinquency = st.number_input("Months Since Last Delinquency", value=12, min_value=0, step=1)
        education_level = st.selectbox("Education Level", ["High School (0)", "Bachelor's (1)", "Master's (2)", "PhD (3)"])
        education_level_map = {"High School (0)":0,"Bachelor's (1)":1,"Master's (2)":2,"PhD (3)":3}
        education_level = education_level_map[education_level]
    with c3:
        emp = st.selectbox("Employment Status", ["Employed", "Unemployed"])
        marital = st.selectbox("Marital Status", ["Single", "Married"])
        acc_type = st.selectbox("Account Type", ["CreditCard", "Loan", "Other"])
    submitted = st.form_submit_button("🔮 Predict")

if submitted:
    payload = {
        "credit_limit": float(credit_limit),
        "current_balance": float(current_balance),
        "annual_income": float(annual_income),
        "bureau_score_at_opening": float(bureau_score_at_opening),
        "months_since_last_delinquency": float(months_since_last_delinquency),
        "employment_status_Employed": 1 if emp=="Employed" else 0,
        "employment_status_Unemployed": 1 if emp=="Unemployed" else 0,
        "marital_status_Married": 1 if marital=="Married" else 0,
        "account_type_CreditCard": 1 if acc_type=="CreditCard" else 0,
        "account_type_Loan": 1 if acc_type=="Loan" else 0,
        "education_level": int(education_level),
    }

    if mode == "API (call FastAPI)":
        import requests
        try:
            resp = requests.post(api_url, json=payload, timeout=10)
            resp.raise_for_status()
            res = resp.json()
        except Exception as e:
            st.error(f"API error: {e}")
            st.stop()
        is_defaulted = res["is_defaulted"]
        default_prob = float(res["default_probability"])
        on_time_rate = float(res["on_time_payment_rate"])
        integrated_score = float(res["integrated_credit_score"])
    else:
        df = pd.DataFrame([payload])
        for col in expected_features:
            if col not in df.columns:
                df[col] = 0
        df = df[expected_features]

        # Choose best models
        clf = classifiers['lightgbm']
        reg = regressors['random_forest']

        is_defaulted = int(clf.predict(df)[0])
        default_prob = float(clf.predict_proba(df)[0][1])
        on_time_rate = float(reg.predict(df)[0])
        integrated_score = 900 - (default_prob*400) + (on_time_rate*200)
        integrated_score = max(300, min(900, integrated_score))
        if is_defaulted == 1:
            integrated_score = min(integrated_score, 650)

    # Risk Band
    if default_prob >= 0.7:
        risk_band = ("HIGH", "#ff5252")
    elif default_prob >= 0.4:
        risk_band = ("MEDIUM", "#ffb74d")
    else:
        risk_band = ("LOW", "#69f0ae")

    # --- Output Layout ---
    left, center, right = st.columns([1.2, 1, 1])
    with left:
        st.markdown("<div class='card'>", unsafe_allow_html=True)
        st.markdown(f"<h3 style='color:#fff'>🔥 Default Risk</h3>", unsafe_allow_html=True)
        st.markdown(f"<p class='muted'>Probability of Default</p>", unsafe_allow_html=True)
        st.markdown(f"<div class='big-num' style='color:{risk_band[1]};'>{default_prob:.2f}</div>", unsafe_allow_html=True)
        st.markdown(f"<p class='muted'>Predicted Default: <b>{'Yes' if is_defaulted==1 else 'No'}</b></p>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with center:
        st.markdown("<div class='card'>", unsafe_allow_html=True)
        st.markdown("<h3 style='color:#fff'>📈 On-Time Payment Rate</h3>", unsafe_allow_html=True)
        st.markdown(f"<p class='muted'>Predicted on-time payment rate (0–1)</p>", unsafe_allow_html=True)
        st.markdown(f"<div class='big-num'>{on_time_rate:.2f}</div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with right:
        st.markdown("<div class='card'>", unsafe_allow_html=True)
        st.markdown("<h3 style='color:#fff'>🧮 Integrated Credit Score</h3>", unsafe_allow_html=True)
        st.markdown(f"<p class='muted'>Score scaled 300–900</p>", unsafe_allow_html=True)
        st.markdown(f"<div style='font-size:28px; font-weight:700; color:#00e676'>{int(integrated_score)}</div>", unsafe_allow_html=True)
        st.progress((integrated_score-300)/600)
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("**Next action suggestion:**")
    if risk_band[0]=="HIGH":
        st.warning("High default risk — recommend Decline / Manual Review. Consider requiring collateral.")
    elif risk_band[0]=="MEDIUM":
        st.info("Moderate risk — consider manual review or higher interest.")
    else:
        st.success("Low risk — can consider auto-approve based on business rules.")

    # --- Display Test Metrics ---
    if metrics_data:
        st.markdown("---")
        st.subheader("📊 Model Evaluation Metrics (Test Set)")
        for model_name, metrics in metrics_data.items():
            st.markdown(f"**{model_name}**")
            for metric, value in metrics.items():
                st.write(f"{metric}: {value}")
