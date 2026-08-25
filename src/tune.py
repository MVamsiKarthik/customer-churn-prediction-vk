"""Tune the XGBoost branch and save the best cross-validated estimator."""

from pathlib import Path
import joblib
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier
from src.preprocessing import create_preprocessor
from src.train import prepare_data

def tune_xgboost():
    X, y = prepare_data()
    X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    pipeline = Pipeline([
        ("preprocessor", create_preprocessor(X_train)),
        ("model", XGBClassifier(eval_metric="logloss", n_jobs=1, random_state=42)),
    ])
    search = RandomizedSearchCV(
        pipeline,
        {"model__n_estimators": [200, 300, 500], "model__max_depth": [2, 3, 4],
         "model__learning_rate": [0.02, 0.05, 0.1], "model__subsample": [0.7, 0.8, 1.0],
         "model__colsample_bytree": [0.7, 0.8, 1.0]},
        n_iter=4, scoring="roc_auc", cv=2, random_state=42, n_jobs=1,
    )
    search.fit(X_train, y_train)
    Path("models").mkdir(exist_ok=True)
    joblib.dump(search.best_estimator_, "models/tuned_xgboost_model.pkl")
    print("Best CV ROC-AUC:", round(search.best_score_, 4))
    print(search.best_params_)
    return search.best_estimator_

if __name__ == "__main__":
    tune_xgboost()
