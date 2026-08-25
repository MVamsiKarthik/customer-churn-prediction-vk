"""Evaluate all saved model pipelines on the deterministic holdout split."""
from __future__ import annotations
from pathlib import Path
import joblib
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from src.preprocessing import DATA_PATH, load_data, split_features_target

def evaluate_model(model_path: str | Path) -> dict:
    X, y = split_features_target(load_data(DATA_PATH))
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    model = joblib.load(model_path)
    probability = model.predict_proba(X_test)[:, 1]
    prediction = (probability >= 0.5).astype(int)
    print(f"ROC-AUC: {roc_auc_score(y_test, probability):.4f}")
    print("\nClassification report:\n", classification_report(y_test, prediction, zero_division=0))
    print("Confusion matrix:\n", confusion_matrix(y_test, prediction))
    return {"roc_auc": float(roc_auc_score(y_test, probability))}

if __name__ == "__main__":
    for name in ("logistic_regression", "random_forest", "extra_trees", "xgboost"):
        path = Path("models") / f"{name}.joblib"
        if path.exists():
            print(f"\n===== {name} =====")
            evaluate_model(path)
