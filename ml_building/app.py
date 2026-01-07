# fastapi_app.py
from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd

app = FastAPI(title="Integrated Credit Scoring API")

# --- Load models and expected features ---
classifiers = {
    "logistic_regression": joblib.load("saved_models/logistic_regression_classifier.pkl"),
    "random_forest": joblib.load("saved_models/random_forest_classifier.pkl"),
    "xgboost": joblib.load("saved_models/xgboost_classifier.pkl"),
    "lightgbm": joblib.load("saved_models/lightgbm_classifier.pkl")
}

regressors = {
    "random_forest": joblib.load("saved_models/random_forest_regressor.pkl"),
    "xgboost": joblib.load("saved_models/xgboost_regressor.pkl"),
    "lightgbm": joblib.load("saved_models/lightgbm_regressor.pkl")
}

expected_features = joblib.load("saved_models/expected_features.pkl")

# --- Input Schema ---
class CustomerInput(BaseModel):
    credit_limit: float
    current_balance: float
    annual_income: float
    bureau_score_at_opening: float
    months_since_last_delinquency: float
    employment_status_Employed: int = 0
    employment_status_Unemployed: int = 0
    marital_status_Married: int = 0
    account_type_CreditCard: int = 0
    account_type_Loan: int = 0
    education_level: int = 0

# --- API Route ---
@app.post("/predict")
def predict(input_data: CustomerInput):
    # Convert input to DataFrame
    data_dict = input_data.dict()
    df = pd.DataFrame([data_dict])

    # Ensure expected features exist
    for col in expected_features:
        if col not in df.columns:
            df[col] = 0
    df = df[expected_features]

    # --- Use best models ---
    clf = classifiers['lightgbm']
    reg = regressors['random_forest']

    # Classification
    is_defaulted = int(clf.predict(df)[0])
    default_prob = float(clf.predict_proba(df)[0][1])

    # Regression
    on_time_rate = float(reg.predict(df)[0])

    # Integrated Credit Score (custom formula)
    integrated_score = 900 - (default_prob * 400) + (on_time_rate * 200)
    integrated_score = max(300, min(900, integrated_score))
    if is_defaulted == 1:
        integrated_score = min(integrated_score, 650)

    return {
        "is_defaulted": is_defaulted,
        "default_probability": round(default_prob, 2),
        "on_time_payment_rate": round(on_time_rate, 2),
        "integrated_credit_score": int(integrated_score)
    }

