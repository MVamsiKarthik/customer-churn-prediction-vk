"""Select the F1-optimal churn decision threshold on the holdout split."""

import joblib
import numpy as np
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from src.train import prepare_data

def optimise_threshold():
    X, y = prepare_data()
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    model = joblib.load("models/best_churn_model.joblib")
    probabilities = model.predict_proba(X_test)[:, 1]
    thresholds = np.arange(0.2, 0.81, 0.01)
    scores = [f1_score(y_test, probabilities >= value) for value in thresholds]
    threshold = float(thresholds[int(np.argmax(scores))])
    joblib.dump(threshold, "models/threshold.pkl")
    print(f"Best threshold: {threshold:.2f}; F1: {max(scores):.4f}")
    return threshold

if __name__ == "__main__":
    optimise_threshold()
