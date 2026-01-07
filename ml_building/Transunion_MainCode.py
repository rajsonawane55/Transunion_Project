# %% IMPORTS
import matplotlib
matplotlib.use('Agg')  # Non-GUI backend
import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
import joblib
import xgboost as xgb
import lightgbm as lgb
from datetime import timedelta

# %% LOAD AND CLEAN DATA
def load_and_clean_data(file_path):
    try:
        print("Loading data from CSV file...")
        df = pd.read_csv(file_path)
        print("Data loaded successfully.")
        df['date_opened'] = pd.to_datetime(df['date_opened'], errors='coerce')
        df['date_closed'] = pd.to_datetime(df['date_closed'], errors='coerce')
        df['date_of_birth'] = pd.to_datetime(df['date_of_birth'], errors='coerce')
        print("Missing values after load:")
        print(df.isnull().sum()[df.isnull().sum() > 0])
        return df
    except FileNotFoundError as e:
        print(f"Error: The file was not found. Details: {e}")
        return pd.DataFrame()

# %% HANDLE MISSING VALUES
def handle_missing_values(df):
    initial_shape = df.shape[0]
    df.dropna(subset=['is_defaulted'], inplace=True)
    print(f"Dropped {initial_shape - df.shape[0]} rows with missing 'is_defaulted'.")
    numerical_cols = ['credit_limit', 'current_balance', 'annual_income', 'total_payments_made',
                      'bureau_score_at_opening', 'months_since_last_delinquency']
    for col in numerical_cols:
        if col in df.columns and df[col].isnull().any():
            df[col].fillna(df[col].mean(), inplace=True)
    categorical_cols = ['employment_status', 'marital_status', 'education_level', 'account_type',
                        'payment_history_status']
    for col in categorical_cols:
        if col in df.columns and df[col].isnull().any():
            df[col].fillna(df[col].mode()[0], inplace=True)
    print("Final missing values check:")
    missing_values = df.isnull().sum()
    print(missing_values[missing_values > 0])
    return df

# %% FEATURE ENGINEERING
def feature_engineer(df):
    print("\n--- Feature Engineering ---")
    df['is_late'] = ~df['payment_history_status'].isin(['On Time'])
    df['on_time_payment_rate'] = 1 - df.groupby('customer_id')['is_late'].transform('mean')
    df['utilization_ratio'] = df['current_balance'] / (df['credit_limit'] + 1e-6)
    df['avg_credit_utilization'] = df.groupby('customer_id')['utilization_ratio'].transform('mean')
    df['max_credit_utilization'] = df.groupby('customer_id')['utilization_ratio'].transform('max')
    df['is_high_utilization'] = df['utilization_ratio'] > 0.8
    df['num_high_utilization_accounts'] = df.groupby('customer_id')['is_high_utilization'].transform('sum')
    df['num_delinquencies_30'] = df.groupby('customer_id')['payment_history_status'].transform(
        lambda x: (x == '30-60 Days Late').sum())
    df['num_delinquencies_60'] = df.groupby('customer_id')['payment_history_status'].transform(
        lambda x: (x == '60-90 Days Late').sum())
    df['num_delinquencies_90+'] = df.groupby('customer_id')['payment_history_status'].transform(
        lambda x: (x.str.contains('Defaulted')).sum())
    today = pd.to_datetime('today')
    df['oldest_account_date'] = df.groupby('customer_id')['date_opened'].transform('min')
    df['youngest_account_date'] = df.groupby('customer_id')['date_opened'].transform('max')
    df['age_years'] = (today - df['date_of_birth']).dt.days / 365.25
    df['length_of_credit_history_years'] = (today - df['oldest_account_date']).dt.days / 365.25
    df['age_of_youngest_account_days'] = (today - df['youngest_account_date']).dt.days
    df['num_new_accounts_6m'] = df.groupby('customer_id')['date_opened'].transform(
        lambda x: ((today - x) < timedelta(days=180)).sum())
    df['num_new_accounts_1y'] = df.groupby('customer_id')['date_opened'].transform(
        lambda x: ((today - x) < timedelta(days=365)).sum())
    df['total_monthly_debt'] = df.groupby('customer_id')['current_balance'].transform('sum')
    df['DTI'] = df['total_monthly_debt'] * 12 / df['annual_income']
    df['is_active'] = df['date_closed'].isnull().astype(int)
    df['account_diversity_score'] = df.groupby('customer_id')['account_type'].transform('nunique')
    prob_default = 1 / (1 + np.exp(
        0.5 * df['on_time_payment_rate']
        - 0.1 * df['DTI']
        + 0.2 * df['length_of_credit_history_years']
        + 0.1 * df['age_years']
        + 0.000001 * df['annual_income']
    ))
    prob_default += np.random.normal(0, 0.05, len(df))
    prob_default = np.clip(prob_default, 0, 1)
    df['credit_score'] = 300 + (850 - 300) * (1 - prob_default)
    df.loc[df['is_defaulted'] == 1, 'credit_score'] -= np.random.uniform(50, 150, df['is_defaulted'].sum())
    df.loc[df['is_defaulted'] == 0, 'credit_score'] += np.random.uniform(10, 50, (df['is_defaulted'] == 0).sum())
    df['credit_score'] = np.clip(df['credit_score'], 300, 850)
    return df

# %% HANDLE OUTLIERS
def handle_outliers(df):
    print("\n--- Handling Outliers ---")
    outlier_cols = ['annual_income', 'credit_limit', 'total_monthly_debt', 'DTI']
    for col in outlier_cols:
        if col in df.columns:
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower = Q1 - 1.5 * IQR
            upper = Q3 + 1.5 * IQR
            df[col] = np.clip(df[col], lower, upper)
    return df

# %% ENCODE FEATURES
def encode_features(df):
    print("\n--- Encoding Features ---")
    df.drop(columns=[
        'account_id', 'date_opened', 'date_closed', 'youngest_account_date',
        'oldest_account_date', 'is_late', 'is_high_utilization',
        'utilization_ratio', 'current_address', 'date_of_birth',
        'current_balance', 'total_payments_made', 'payment_history_status'
    ], inplace=True, errors='ignore')
    nominal_cols = ['employment_status', 'marital_status', 'account_type']
    df = pd.get_dummies(df, columns=nominal_cols, drop_first=True, dtype=int)
    education_level_mapping = {
        'High School': 0, "Bachelor's": 1, "Master's": 2, 'PhD': 3
    }
    df['education_level'] = df['education_level'].map(education_level_mapping).fillna(-1)
    df.drop(columns=['worst_delinquency_status'], inplace=True, errors='ignore')
    return df

# %% TRAIN & SAVE MODELS
def train_and_save_models(X_train_val, y_class_train_val, y_reg_train_val, X_columns):
    os.makedirs("saved_models", exist_ok=True)
    joblib.dump(list(X_columns), "saved_models/expected_features.pkl")
    print("✅ Saved expected feature list.")
    y_class_train_val = y_class_train_val.fillna(0).astype(int)
    smote = SMOTE(random_state=42)
    X_res, y_res = smote.fit_resample(X_train_val, y_class_train_val)
    classifiers = {
        "logistic_regression": LogisticRegression(max_iter=5000, random_state=42),
        "random_forest": RandomForestClassifier(random_state=42),
        "xgboost": xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42),
        "lightgbm": lgb.LGBMClassifier(random_state=42)
    }
    trained_classifiers = {}
    for name, clf in classifiers.items():
        clf.fit(X_res, y_res)
        joblib.dump(clf, f"saved_models/{name}_classifier.pkl")
        trained_classifiers[name] = clf
        print(f"✅ {name} classifier saved.")
    regressors = {
        "random_forest": RandomForestRegressor(random_state=42),
        "xgboost": xgb.XGBRegressor(random_state=42),
        "lightgbm": lgb.LGBMRegressor(random_state=42)
    }
    trained_regressors = {}
    for name, reg in regressors.items():
        reg.fit(X_train_val, y_reg_train_val)
        joblib.dump(reg, f"saved_models/{name}_regressor.pkl")
        trained_regressors[name] = reg
        print(f"✅ {name} regressor saved.")
    return trained_classifiers, trained_regressors

# %% EVALUATE CLASSIFIERS
def evaluate_classification_models(models, X_test, y_test):
    y_test = y_test.astype(int)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_test)
    for name, clf in models.items():
        if name == "logistic_regression":
            y_pred = clf.predict(X_scaled)
        else:
            y_pred = clf.predict(X_test)
        y_pred = np.round(y_pred).astype(int)
        print(f"\n--- {name} classifier evaluation ---")
        print("Accuracy:", accuracy_score(y_test, y_pred))
        print("F1 Score:", f1_score(y_test, y_pred))
        print("Classification Report:\n", classification_report(y_test, y_pred))
        print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

# %% EVALUATE REGRESSORS
def evaluate_regression_models(models, X_test, y_test):
    for name, reg in models.items():
        y_pred = reg.predict(X_test)
        print(f"\n--- {name} regressor evaluation ---")
        print("R² Score:", r2_score(y_test, y_pred))
        print("MSE:", mean_squared_error(y_test, y_pred))

# %% MAIN PIPELINE
def main():
    file_path = r"C:\Users\hp\Desktop\workopolis\Transunion_Project\ml_building\SDV\merged_credit_data.csv"
    df = load_and_clean_data(file_path)
    if df.empty:
        return
    df = handle_missing_values(df)
    df = feature_engineer(df)
    df = handle_outliers(df)
    df = encode_features(df)
    df.dropna(inplace=True)
    X = df.drop(columns=['is_defaulted', 'on_time_payment_rate'])
    y_class = df['is_defaulted']
    y_reg = df['on_time_payment_rate']
    X_train_val, X_test, y_class_train_val, y_class_test = train_test_split(
        X, y_class, test_size=0.2, random_state=42, stratify=y_class
    )
    y_reg_train_val = y_reg.loc[y_class_train_val.index]
    y_reg_test = y_reg.loc[y_class_test.index]
    classifiers, regressors = train_and_save_models(X_train_val, y_class_train_val, y_reg_train_val, X.columns)
    evaluate_classification_models(classifiers, X_test, y_class_test)
    evaluate_regression_models(regressors, X_test, y_reg_test)

# %% RUN
if __name__ == "__main__":
    main()
