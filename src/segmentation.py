"""Customer segmentation using tenure, monthly charge, and lifetime revenue."""
from pathlib import Path
import joblib
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from src.preprocessing import DATA_PATH, clean_data, load_data

FEATURES = ["Tenure in Months", "Monthly Charge", "Total Revenue"]

def train_segmentation(df: pd.DataFrame | None = None) -> pd.DataFrame:
    data = clean_data(load_data(DATA_PATH) if df is None else df)
    values = data[FEATURES].fillna(data[FEATURES].median())
    scaler = StandardScaler()
    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
    data["Segment"] = kmeans.fit_predict(scaler.fit_transform(values))
    Path("models").mkdir(exist_ok=True)
    joblib.dump(scaler, "models/segment_scaler.joblib")
    joblib.dump(kmeans, "models/segment_model.joblib")
    joblib.dump(scaler, "models/scaler.pkl")
    joblib.dump(kmeans, "models/kmeans_model.pkl")
    return data

def describe_segments(df: pd.DataFrame) -> pd.DataFrame:
    return df.groupby("Segment")[FEATURES + ["Churn Label"]].mean().round(2)

if __name__ == "__main__":
    segmented = train_segmentation()
    print(describe_segments(segmented))
