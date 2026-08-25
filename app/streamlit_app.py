"""Streamlit interface for the Telco Customer Churn project."""
from __future__ import annotations
import json
import sys
from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.explain import get_shap_explanation, global_feature_importance
from src.predict import predict_dataframe
from src.preprocessing import ID_COLUMN, TARGET_COLUMN, clean_data, load_data
from src.recommendations import generate_recommendations
from src.segmentation import describe_segments, train_segmentation

st.set_page_config(page_title="Customer Churn AI", page_icon="📊", layout="wide")

@st.cache_data
def get_raw_data():
    return load_data(ROOT / "data/raw/telco.csv")

@st.cache_data
def get_report():
    path = ROOT / "reports/model_metrics.json"
    return json.loads(path.read_text()) if path.exists() else None

@st.cache_data
def get_customer_predictions(customers: pd.DataFrame) -> pd.DataFrame:
    return predict_dataframe(customers)

def model_features():
    report = get_report()
    return report["features"] if report else list(clean_data(get_raw_data()).drop(columns=TARGET_COLUMN).columns)

def prediction_input(raw: pd.DataFrame) -> pd.DataFrame:
    return raw.reindex(columns=model_features())

st.title("📊 AI-Powered Customer Churn Prediction")
st.caption("Predict churn risk, understand key drivers, and plan retention action.")
page = st.sidebar.radio("Navigation", ["Dashboard", "Customer Prediction", "Explainability", "Segmentation", "Batch Prediction", "About"])
raw = get_raw_data()
clean = clean_data(raw)

if page == "Dashboard":
    st.header("Customer Churn Dashboard")
    total, churned = len(clean), int(clean[TARGET_COLUMN].sum())
    columns = st.columns(4)
    columns[0].metric("Total customers", f"{total:,}")
    columns[1].metric("Churned customers", f"{churned:,}")
    columns[2].metric("Retained customers", f"{total - churned:,}")
    columns[3].metric("Churn rate", f"{churned / total:.1%}")
    left, right = st.columns(2)
    with left:
        status = pd.DataFrame({"Status": ["Retained", "Churned"], "Customers": [total - churned, churned]})
        st.plotly_chart(px.pie(status, names="Status", values="Customers", hole=.45, title="Churn distribution"), use_container_width=True)
    with right:
        contract = clean.groupby("Contract")[TARGET_COLUMN].mean().mul(100).reset_index(name="Churn rate (%)")
        st.plotly_chart(px.bar(contract, x="Contract", y="Churn rate (%)", title="Churn rate by contract"), use_container_width=True)
    report = get_report()
    if report:
        st.subheader("Model comparison")
        st.dataframe(pd.DataFrame(report["metrics"]).T.reset_index(names="Model"), use_container_width=True, hide_index=True)
        st.success(f"Deployed model: {report['best_model']}")
    else:
        st.info("Train the model with python -m src.train to enable predictions.")

elif page == "Customer Prediction":
    st.header("Individual Customer Prediction")
    st.write("Select an existing customer record to score it without entering 45 fields manually.")
    try:
        scored_customers = get_customer_predictions(raw)
        risk_filter, low_count, medium_count, high_count = st.columns(4)
        with risk_filter:
            selected_risk = st.selectbox("Risk filter", ["All", "Low", "Medium", "High"])
        low_count.metric("Low", int((scored_customers["Risk Level"] == "Low").sum()))
        medium_count.metric("Medium", int((scored_customers["Risk Level"] == "Medium").sum()))
        high_count.metric("High", int((scored_customers["Risk Level"] == "High").sum()))
        filtered_customers = scored_customers if selected_risk == "All" else scored_customers[scored_customers["Risk Level"] == selected_risk]
        if filtered_customers.empty:
            st.warning(f"No {selected_risk.lower()}-risk customers found.")
            st.stop()
        customer_id = st.selectbox("Customer ID", filtered_customers[ID_COLUMN].astype(str))
        record = filtered_customers.loc[filtered_customers[ID_COLUMN].astype(str) == customer_id].iloc[0]
    except (FileNotFoundError, ValueError) as error:
        st.error(str(error))
        st.stop()
    st.dataframe(record.to_frame("Value"), use_container_width=True)
    if st.button("Predict churn", type="primary"):
        try:
            result = predict_dataframe(prediction_input(pd.DataFrame([record]))).iloc[0]
            probability, risk = float(result["Churn Probability"]), result["Risk Level"]
            a, b = st.columns(2)
            a.metric("Churn probability", f"{probability:.1%}")
            b.metric("Risk level", risk)
            {"High": st.error, "Medium": st.warning, "Low": st.success}[risk](f"{risk}-risk customer")
            st.subheader("Retention recommendations")
            for recommendation in generate_recommendations(record, probability):
                st.write(f"• {recommendation}")
        except (FileNotFoundError, ValueError) as error:
            st.error(str(error))

elif page == "Explainability":
    st.header("SHAP Explainability")
    st.write("SHAP values show which fields pushed an individual prediction toward or away from churn.")
    try:
        importance = global_feature_importance()
        st.plotly_chart(px.bar(importance.head(15).sort_values("Importance"), x="Importance", y="Feature", orientation="h", title="Top model drivers"), use_container_width=True)
        st.dataframe(importance, use_container_width=True, hide_index=True)
        customer_id = st.selectbox("Customer for SHAP explanation", raw[ID_COLUMN].astype(str), key="shap_customer")
        record = raw.loc[raw[ID_COLUMN].astype(str) == customer_id].iloc[0]
        if st.button("Show individual SHAP factors"):
            values = get_shap_explanation(prediction_input(pd.DataFrame([record])))
            st.plotly_chart(px.bar(values.sort_values("SHAP impact"), x="SHAP impact", y="Feature", orientation="h", title="Individual churn factors"), use_container_width=True)
            st.dataframe(values, use_container_width=True, hide_index=True)
    except (FileNotFoundError, ValueError) as error:
        st.info(str(error))

elif page == "Segmentation":
    st.header("Customer Segmentation")
    segmented = train_segmentation(raw)
    st.dataframe(describe_segments(segmented).reset_index(), use_container_width=True, hide_index=True)
    st.plotly_chart(px.scatter(segmented, x="Tenure in Months", y="Monthly Charge", color="Segment", size="Total Revenue", hover_data=["Contract", TARGET_COLUMN], title="Four customer segments"), use_container_width=True)

elif page == "Batch Prediction":
    st.header("Batch Prediction")
    st.write("Upload any file. Prediction supports customer data in CSV, Excel, JSON, or Parquet format; extra columns are kept in the download.")
    upload = st.file_uploader("Customer data file")
    if upload is not None:
        suffix = Path(upload.name).suffix.lower()
        st.caption(f"Uploaded: {upload.name} ({upload.size / 1024:.1f} KB)")
        try:
            if suffix == ".csv":
                customers = pd.read_csv(upload, na_values=["", " "], keep_default_na=True)
            elif suffix in {".xlsx", ".xls"}:
                customers = pd.read_excel(upload, na_values=["", " "])
            elif suffix == ".json":
                customers = pd.read_json(upload)
            elif suffix == ".parquet":
                customers = pd.read_parquet(upload)
            else:
                st.success("File uploaded successfully.")
                st.info(
                    "This is not a tabular customer-data file, so no churn prediction was run. "
                    "Use CSV, XLSX, XLS, JSON, or Parquet when you want batch predictions."
                )
                st.download_button("Download uploaded file", upload.getvalue(), upload.name)
                st.stop()
            st.session_state["uploaded_customer_data"] = customers
            st.session_state["uploaded_customer_filename"] = upload.name
            st.success(f"Loaded {len(customers):,} customer records from {upload.name}.")
            output = predict_dataframe(customers)
            st.dataframe(output.head(20), use_container_width=True)
            st.download_button("Download predictions", output.to_csv(index=False), "churn_predictions.csv", "text/csv")
        except (FileNotFoundError, ValueError, UnicodeDecodeError) as error:
            st.error(str(error))

else:
    st.header("About")
    uploaded_data = st.session_state.get("uploaded_customer_data")
    uploaded_filename = st.session_state.get("uploaded_customer_filename")
    if uploaded_data is not None:
        st.write(
            f"This application is currently using {len(uploaded_data):,} records "
            f"from the uploaded file: {uploaded_filename}."
        )
    else:
        st.write(
            f"This application is currently using {len(raw):,} records "
            "from the supplied Telco dataset."
        )
    st.write("It predicts the Churn Label for customer-data files that contain all required model fields.")
    st.write("It excludes IDs and post-outcome churn fields, preventing data leakage.")
    st.write('Run python -m src.train once, then "streamlit run app/streamlit_app.py" OR "python -m streamlit run streamlit_app.py"')
