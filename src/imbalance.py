"""Class-imbalance utilities used by the churn training workflow."""

from collections import Counter
import numpy as np

def class_distribution(target):
    """Return class counts and inverse-frequency weights for reporting."""
    counts = Counter(target)
    total = sum(counts.values())
    weights = {label: total / (len(counts) * count) for label, count in counts.items()}
    return dict(counts), weights

def positive_scale_weight(target) -> float:
    """XGBoost's recommended negative-to-positive class ratio."""
    values = np.asarray(target)
    positives = (values == 1).sum()
    negatives = (values == 0).sum()
    return float(negatives / positives) if positives else 1.0
