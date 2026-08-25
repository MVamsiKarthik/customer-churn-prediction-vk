"""Data preparation for the Telco Customer Churn dataset in data/raw/telco.csv."""

from __future__ import annotations
from pathlib import Path
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = Path("data/raw/telco.csv")
TARGET_COLUMN = "Churn Label"
ID_COLUMN = "Customer ID"
LEAKAGE_COLUMNS = {
    "Customer Status", "Churn Score", "Churn Category", "Churn Reason",
    "Satisfaction Score",
}

def load_data(path: str | Path = DATA_PATH) -> pd.DataFrame:
    """Load the source CSV and normalise blank text values to missing values."""
    return pd.read_csv(path, na_values=["", " "])

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Return modelling data with a binary target and no post-churn leakage."""
    data = df.copy()
    if TARGET_COLUMN not in data:
        raise ValueError(f"Expected target column '{TARGET_COLUMN}' was not found.")
    data[TARGET_COLUMN] = data[TARGET_COLUMN].map({"Yes": 1, "No": 0})
    data = data.dropna(subset=[TARGET_COLUMN])
    data[TARGET_COLUMN] = data[TARGET_COLUMN].astype(int)
    return data.drop(columns=[ID_COLUMN, *LEAKAGE_COLUMNS], errors="ignore")

def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    data = clean_data(df)
    return data.drop(columns=TARGET_COLUMN), data[TARGET_COLUMN]

def create_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical = [column for column in X.columns if column not in numeric]
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("numeric", numeric_pipeline, numeric),
        ("categorical", categorical_pipeline, categorical),
    ])
