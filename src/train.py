"""Train comparable churn classifiers and save the best deployable pipeline."""

from __future__ import annotations
import json
from pathlib import Path
import joblib
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier
from src.preprocessing import DATA_PATH, create_preprocessor, load_data, split_features_target

MODEL_DIR = Path("models")
REPORT_PATH = Path("reports/model_metrics.json")
RANDOM_STATE = 42

def prepare_data():
    return split_features_target(load_data(DATA_PATH))

def _metrics(model, X_test, y_test) -> dict[str, float]:
    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)
    return {
        "roc_auc": round(float(roc_auc_score(y_test, probabilities)), 4),
        "pr_auc": round(float(average_precision_score(y_test, probabilities)), 4),
        "f1": round(float(f1_score(y_test, predictions)), 4),
        "precision": round(float(precision_score(y_test, predictions, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, predictions, zero_division=0)), 4),
    }

def train_models() -> tuple[dict, str]:
    X, y = prepare_data()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
    candidates = {
        "logistic_regression": LogisticRegression(max_iter=2500, class_weight="balanced"),
        "random_forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=3, class_weight="balanced", n_jobs=1, random_state=RANDOM_STATE),
        "extra_trees": ExtraTreesClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced", n_jobs=1, random_state=RANDOM_STATE),
        "xgboost": XGBClassifier(
            n_estimators=350, max_depth=3, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8, eval_metric="logloss", n_jobs=1,
            random_state=RANDOM_STATE,
        ),
    }
    MODEL_DIR.mkdir(exist_ok=True)
    REPORT_PATH.parent.mkdir(exist_ok=True)
    results, fitted = {}, {}
    for name, estimator in candidates.items():
        print(f"Training {name}...")
        pipeline = Pipeline([("preprocessor", create_preprocessor(X_train)), ("model", estimator)])
        pipeline.fit(X_train, y_train)
        joblib.dump(pipeline, MODEL_DIR / f"{name}.joblib")
        joblib.dump(pipeline, MODEL_DIR / f"{name}.pkl")
        fitted[name] = pipeline
        results[name] = _metrics(pipeline, X_test, y_test)
    best_name = max(results, key=lambda name: results[name]["roc_auc"])
    joblib.dump(fitted[best_name], MODEL_DIR / "best_churn_model.joblib")
    joblib.dump(fitted[best_name], MODEL_DIR / "best_churn_model.pkl")
    metadata = {"best_model": best_name, "metrics": results, "features": list(X.columns)}
    REPORT_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Best model: {best_name} (ROC-AUC {results[best_name]['roc_auc']:.4f})")
    return results, best_name

if __name__ == "__main__":
    train_models()
