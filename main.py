from src.preprocessing import load_data, split_features_target

if __name__ == "__main__":
    raw = load_data()
    X, y = split_features_target(raw)
    print(f"Raw shape: {raw.shape}")
    print(f"Model features: {X.shape[1]}")
    print("Churn distribution:")
    print(y.value_counts().rename({0: "Retained", 1: "Churned"}))
