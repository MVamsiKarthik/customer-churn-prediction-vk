import unittest

from src.preprocessing import TARGET_COLUMN, clean_data, load_data, split_features_target
from src.recommendations import generate_recommendations


class ChurnPipelineTests(unittest.TestCase):
    def test_preprocessing_removes_target_leakage(self):
        features, target = split_features_target(load_data())
        self.assertEqual(len(features), len(target))
        self.assertNotIn(TARGET_COLUMN, features)
        self.assertNotIn("Churn Score", features)
        self.assertNotIn("Satisfaction Score", features)

    def test_high_risk_customer_has_retention_action(self):
        recommendations = generate_recommendations(
            {"Contract": "Month-to-Month", "Tenure in Months": 3, "Monthly Charge": 95},
            0.8,
        )
        self.assertGreaterEqual(len(recommendations), 2)


if __name__ == "__main__":
    unittest.main()
