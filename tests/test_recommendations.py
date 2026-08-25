from src.recommendations import generate_recommendations

def test_high_risk_customer_is_prioritised():
    result = generate_recommendations({"Contract": "Month-to-Month"}, 0.8)
    assert "Prioritise" in result[0]
