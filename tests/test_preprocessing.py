from src.preprocessing import TARGET_COLUMN, split_features_target, load_data

def test_target_and_leakage_are_excluded():
    X, y = split_features_target(load_data())
    assert TARGET_COLUMN not in X
    assert "Churn Score" not in X
    assert len(X) == len(y)
