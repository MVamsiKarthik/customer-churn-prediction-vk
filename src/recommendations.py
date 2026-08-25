"""Transparent retention recommendations for the columns in telco.csv."""

def generate_recommendations(customer, churn_probability: float):
    recommendations = []
    if churn_probability >= 0.7:
        recommendations.append("Prioritise this customer for immediate retention outreach.")
    if customer.get("Contract") == "Month-to-Month":
        recommendations.append("Offer a discounted annual or two-year contract.")
    if customer.get("Premium Tech Support") == "No":
        recommendations.append("Offer a premium technical-support trial.")
    if customer.get("Online Security") == "No":
        recommendations.append("Bundle online security with a retention offer.")
    if float(customer.get("Tenure in Months", 99)) < 12:
        recommendations.append("Provide an early-tenure loyalty incentive and onboarding check-in.")
    if float(customer.get("Monthly Charge", 0)) > 80:
        recommendations.append("Review the plan and offer a personalised pricing option.")
    if customer.get("Payment Method") == "Bank Withdrawal":
        recommendations.append("Encourage automatic card payment with a small billing incentive.")
    return recommendations or ["Continue regular customer engagement."]
