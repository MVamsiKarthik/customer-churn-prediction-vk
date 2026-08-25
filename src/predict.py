"""Prediction and risk-labelling helpers used by the Streamlit application."""
from __future__ import annotations
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "best_churn_model.joblib"
THRESHOLD_PATH = PROJECT_ROOT / "models" / "threshold.pkl"

COLUMN_ALIASES = {
    "gender": "Gender",
    "age": "Age",
    "under30": "Under 30",
    "seniorcitizen": "Senior Citizen",
    "married": "Married",
    "dependents": "Dependents",
    "numberofdependents": "Number of Dependents",
    "country": "Country",
    "state": "State",
    "city": "City",
    "zipcode": "Zip Code",
    "latitude": "Latitude",
    "longitude": "Longitude",
    "population": "Population",
    "quarter": "Quarter",
    "referredafriend": "Referred a Friend",
    "numberofreferrals": "Number of Referrals",
    "tenure": "Tenure in Months",
    "tenureinmonths": "Tenure in Months",
    "offer": "Offer",
    "phoneservice": "Phone Service",
    "avgmonthlylongdistancecharges": "Avg Monthly Long Distance Charges",
    "multiplelines": "Multiple Lines",
    "internetservice": "Internet Service",
    "internettype": "Internet Type",
    "avgmonthlygbdownload": "Avg Monthly GB Download",
    "onlinesecurity": "Online Security",
    "onlinebackup": "Online Backup",
    "deviceprotectionplan": "Device Protection Plan",
    "premiumtechsupport": "Premium Tech Support",
    "streamingtv": "Streaming TV",
    "streamingmovies": "Streaming Movies",
    "streamingmusic": "Streaming Music",
    "unlimiteddata": "Unlimited Data",
    "contract": "Contract",
    "paperlessbilling": "Paperless Billing",
    "paymentmethod": "Payment Method",
    "monthlycharge": "Monthly Charge",
    "totalcharges": "Total Charges",
    "totalrefunds": "Total Refunds",
    "totalextradatacharges": "Total Extra Data Charges",
    "totallongdistancecharges": "Total Long Distance Charges",
    "totalrevenue": "Total Revenue",
    "cltv": "CLTV",
}


def _normalise_column_name(column_name: object) -> str:
    return "".join(ch.lower() for ch in str(column_name) if ch.isalnum())


def _align_to_model_columns(customers: pd.DataFrame, expected_columns: list[str]) -> pd.DataFrame:
    data = customers.copy()
    available = {_normalise_column_name(column): column for column in data.columns}
    for expected in expected_columns:
        if expected in data.columns:
            continue
        alias = COLUMN_ALIASES.get(_normalise_column_name(expected))
        if alias and alias in data.columns:
            data = data.rename(columns={alias: expected})
            continue
        if _normalise_column_name(expected) in available:
            data = data.rename(columns={available[_normalise_column_name(expected)]: expected})
            continue
        data[expected] = np.nan
    return data


def risk_label(probability: float) -> str:
    if probability >= 0.7:
        return "High"
    if probability >= 0.4:
        return "Medium"
    return "Low"


def decision_threshold() -> float:
    return float(joblib.load(THRESHOLD_PATH)) if THRESHOLD_PATH.exists() else 0.5


def predict_dataframe(customers: pd.DataFrame) -> pd.DataFrame:
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Model not found. Run python -m src.train first.")
    model = joblib.load(MODEL_PATH)
    expected = list(model.feature_names_in_)
    numeric_columns = list(model.named_steps["preprocessor"].transformers_[0][2])
    data = _align_to_model_columns(customers, expected)
    missing = [column for column in expected if column not in data.columns]
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))
    for column in expected:
        if column in numeric_columns:
            data[column] = pd.to_numeric(data[column].replace(r"^\s*$", np.nan, regex=True), errors="coerce")
        else:
            data[column] = data[column].astype("object").replace(r"^\s*$", "", regex=True)
            data[column] = data[column].where(data[column].notna(), "")
    probability = model.predict_proba(data[expected])[:, 1]
    result = customers.copy()
    result["Churn Probability"] = probability.round(4)
    result["Predicted Churn"] = (probability >= decision_threshold()).astype(int)
    result["Risk Level"] = [risk_label(value) for value in probability]
    return result


def predict_customer(customer: dict) -> dict:
    result = predict_dataframe(pd.DataFrame([customer])).iloc[0]
    return {"churn_probability": float(result["Churn Probability"]), "risk": result["Risk Level"]}
