"""Feature-importance utilities for the trained tree-based churn models."""
from __future__ import annotations
import joblib
import pandas as pd
import shap
from src.predict import MODEL_PATH

def global_feature_importance() -> pd.DataFrame:
    """Return ranked transformed feature importance when supported by the model."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Model not found. Run python -m src.train first.")
    pipeline = joblib.load(MODEL_PATH)
    estimator = pipeline.named_steps["model"]
    if hasattr(estimator, "feature_importances_"):
        values = estimator.feature_importances_
    elif hasattr(estimator, "coef_"):
        values = abs(estimator.coef_[0])
    else:
        raise ValueError("The selected model does not expose feature importance.")
    preprocessor = pipeline.named_steps["preprocessor"]
    return (pd.DataFrame({"Feature": preprocessor.get_feature_names_out(), "Importance": values})
            .sort_values("Importance", ascending=False).head(20).reset_index(drop=True))

def get_shap_explanation(customer: pd.DataFrame) -> pd.DataFrame:
    """Return the top SHAP factors for one customer prediction."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Model not found. Run python -m src.train first.")
    pipeline = joblib.load(MODEL_PATH)
    preprocessor = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["model"]
    transformed = preprocessor.transform(customer[pipeline.feature_names_in_])
    values = shap.TreeExplainer(model).shap_values(transformed)
    values = values[0] if getattr(values, "ndim", 1) > 1 else values
    result = pd.DataFrame({"Feature": preprocessor.get_feature_names_out(), "SHAP impact": values})
    result["Absolute impact"] = result["SHAP impact"].abs()
    return result.sort_values("Absolute impact", ascending=False).head(12).reset_index(drop=True)
