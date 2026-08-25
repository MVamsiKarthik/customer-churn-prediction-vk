import pandas as pd

from src.predict import predict_dataframe, risk_label


def test_risk_levels():
    assert risk_label(0.8) == "High"
    assert risk_label(0.5) == "Medium"
    assert risk_label(0.1) == "Low"


def test_predict_dataframe_handles_missing_columns_with_defaults():
    sample = pd.DataFrame([
        {
            "Gender": "Female",
            "Age": 45,
            "Contract": "Month-to-Month",
            "Monthly Charge": 75.5,
            "Total Charges": 950,
            "Internet Service": "Fiber Optic",
            "Payment Method": "Bank Withdrawal",
            "Tenure in Months": 12,
        }
    ])

    result = predict_dataframe(sample)

    assert len(result) == 1
    assert {"Churn Probability", "Predicted Churn", "Risk Level"}.issubset(result.columns)
    assert result["Churn Probability"].between(0, 1).all()


def test_predict_dataframe_handles_blank_strings_in_numeric_columns():
    sample = pd.DataFrame([
        {
            "Gender": "Female",
            "Age": "45",
            "Under 30": "No",
            "Senior Citizen": "No",
            "Married": "Yes",
            "Dependents": "No",
            "Number of Dependents": "0",
            "Country": "United States",
            "State": "California",
            "City": "Los Angeles",
            "Zip Code": "90001",
            "Latitude": "34.05",
            "Longitude": "-118.25",
            "Population": "50000",
            "Quarter": "Q3",
            "Referred a Friend": "No",
            "Number of Referrals": "0",
            "Tenure in Months": "12",
            "Offer": "Offer A",
            "Phone Service": "Yes",
            "Avg Monthly Long Distance Charges": " ",
            "Multiple Lines": "No",
            "Internet Service": "Fiber Optic",
            "Internet Type": "Fiber",
            "Avg Monthly GB Download": "20",
            "Online Security": "No",
            "Online Backup": "Yes",
            "Device Protection Plan": "No",
            "Premium Tech Support": "No",
            "Streaming TV": "No",
            "Streaming Movies": "Yes",
            "Streaming Music": "No",
            "Unlimited Data": "Yes",
            "Contract": "Month-to-Month",
            "Paperless Billing": "Yes",
            "Payment Method": "Bank Withdrawal",
            "Monthly Charge": "79.99",
            "Total Charges": "950.00",
            "Total Refunds": "0",
            "Total Extra Data Charges": "0",
            "Total Long Distance Charges": "0",
            "Total Revenue": "950.00",
            "CLTV": "4500",
        }
    ])

    result = predict_dataframe(sample)

    assert len(result) == 1
    assert {"Churn Probability", "Predicted Churn", "Risk Level"}.issubset(result.columns)
