# AI-Powered Customer Churn Prediction

This project predicts churn for the supplied Telco Customer Churn dataset and provides
a Streamlit dashboard, individual and batch scoring, segmentation, feature importance,
and retention recommendations.

## Important data decision

The supplied CSV is a 50-column Telco dataset, not the 21-column IBM dataset described
in the original specification. The implementation uses its actual field names and
predicts Churn Label. It excludes Customer ID, Customer Status, Churn Score,
Satisfaction Score, Churn Category, and Churn Reason: those fields identify the
customer or reveal the outcome after churn, so using them would leak the answer into
the model.

## Run

1. py -3 -m venv .venv
2. Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
3. .\\.venv\\Scripts\\Activate.ps1
4. python -m pip install --upgrade pip
5. pip install -r requirements.txt
6. streamlit run app/streamlit_app.py

Training compares logistic regression, random forest, and extra trees on a stratified
80/20 split. The model with the highest holdout ROC-AUC is saved as
models/best_churn_model.joblib; metrics are written to reports/model_metrics.json.
