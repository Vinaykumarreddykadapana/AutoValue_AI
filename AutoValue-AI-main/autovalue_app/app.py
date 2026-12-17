import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import io

from databricks.sdk import WorkspaceClient


# Page configuration
st.set_page_config(
    page_title="AutoValue AI",
    page_icon="🚗",
    layout="wide"
)


# Model storage location
MODEL_PATH = "/Volumes/autovalue/ml/model_exports"


# Load trained models and configuration
@st.cache_resource
def load_resources():

    client = WorkspaceClient()

    def download_file(filename):
        response = client.files.download(
            f"{MODEL_PATH}/{filename}"
        )
        return response.contents.read()

    reg_model = joblib.load(
        io.BytesIO(
            download_file("price_regression.joblib")
        )
    )

    cls_model = joblib.load(
        io.BytesIO(
            download_file("price_classification.joblib")
        )
    )

    config = json.loads(
        download_file("app_config.json")
    )

    return reg_model, cls_model, config


# Application header
st.title("AutoValue AI")

st.markdown(
    "Vehicle Price Prediction and Classification"
)

st.caption(
    "Machine learning powered vehicle valuation "
    "using Databricks and Scikit-learn."
)

st.divider()


# Load application resources
try:
    reg_model, cls_model, config = load_resources()

except Exception as e:
    st.error("Unable to load application resources.")
    st.exception(e)
    st.stop()


categories = config["categories"]
defaults = config["numeric_defaults"]


# Sidebar
with st.sidebar:

    st.header("About AutoValue AI")

    st.write(
        "AutoValue AI estimates vehicle selling prices "
        "and predicts vehicle price categories using "
        "trained supervised machine learning models."
    )

    st.subheader("Model status")

    st.success("Regression model loaded")
    st.success("Classification model loaded")

    st.subheader("Technology")

    st.write("Databricks")
    st.write("Scikit-learn")
    st.write("MLflow")
    st.write("Unity Catalog")
    st.write("Streamlit")


# Vehicle input form
st.header("Vehicle Information")

with st.form("vehicle_prediction_form"):

    col1, col2, col3 = st.columns(3)

    with col1:

        brand = st.selectbox(
            "Vehicle Brand",
            categories["brand"]
        )

        fuel = st.selectbox(
            "Fuel Type",
            categories["fuel"]
        )

        transmission = st.selectbox(
            "Transmission",
            categories["transmission"]
        )

        owner = st.selectbox(
            "Ownership",
            categories["owner"]
        )

    with col2:

        seller_type = st.selectbox(
            "Seller Type",
            categories["seller_type"]
        )

        vehicle_age = st.number_input(
            "Vehicle Age (Years)",
            min_value=0,
            max_value=100,
            value=int(defaults["vehicle_age"])
        )

        km_driven = st.number_input(
            "Kilometres Driven",
            min_value=0,
            value=int(defaults["km_driven"]),
            step=1000
        )

        seats = st.number_input(
            "Number of Seats",
            min_value=1,
            max_value=20,
            value=int(defaults["seats"])
        )

    with col3:

        mileage = st.number_input(
            "Mileage",
            min_value=0.0,
            value=float(defaults["mileage"]),
            step=0.1
        )

        engine = st.number_input(
            "Engine Capacity (cc)",
            min_value=1.0,
            value=float(defaults["engine"]),
            step=100.0
        )

        max_power = st.number_input(
            "Maximum Power (bhp)",
            min_value=0.0,
            value=float(defaults["max_power"]),
            step=1.0
        )

    submitted = st.form_submit_button(
        "Predict Vehicle Price",
        use_container_width=True,
        type="primary"
    )


# Prediction logic
if submitted:

    try:

        # Feature engineering
        km_per_year = km_driven / max(vehicle_age, 1)

        power_to_engine_ratio = max_power / engine

        # Create model input
        input_df = pd.DataFrame([{
            "km_driven": km_driven,
            "fuel": fuel,
            "seller_type": seller_type,
            "transmission": transmission,
            "owner": owner,
            "mileage": mileage,
            "engine": engine,
            "max_power": max_power,
            "seats": float(seats),
            "brand": brand,
            "vehicle_age": vehicle_age,
            "km_per_year": km_per_year,
            "power_to_engine_ratio": power_to_engine_ratio
        }])

        # Match training feature order
        reg_input = input_df[
            list(reg_model.feature_names_in_)
        ]

        cls_input = input_df[
            list(cls_model.feature_names_in_)
        ]

        # Generate predictions
        predicted_price = float(
            reg_model.predict(reg_input)[0]
        )

        predicted_category = str(
            cls_model.predict(cls_input)[0]
        )

        # Display prediction results
        st.divider()

        st.header("Prediction Results")

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "Estimated Selling Price",
                f"₹{predicted_price:,.2f}"
            )

        with col2:

            st.metric(
                "Predicted Price Category",
                predicted_category
            )

        st.success("Prediction completed successfully.")

        # Display engineered features
        st.subheader("Vehicle Insights")

        col3, col4 = st.columns(2)

        with col3:

            st.metric(
                "Kilometres Per Year",
                f"{km_per_year:,.2f}"
            )

        with col4:

            st.metric(
                "Power-to-Engine Ratio",
                f"{power_to_engine_ratio:.4f}"
            )

        # Input summary
        with st.expander("View Model Input Features"):

            st.dataframe(
                input_df,
                use_container_width=True
            )

        # Prediction response
        prediction_response = {
            "status": "success",
            "predicted_price": round(
                predicted_price, 2
            ),
            "predicted_category": predicted_category,
            "km_per_year": round(km_per_year, 2),
            "power_to_engine_ratio": round(
                power_to_engine_ratio, 6
            ),
            "model_name": "AutoValue AI"
        }

        with st.expander("View Prediction JSON"):

            st.json(prediction_response)

        # Download prediction
        st.download_button(
            label="Download Prediction Report",
            data=json.dumps(
                prediction_response,
                indent=4
            ),
            file_name="autovalue_prediction.json",
            mime="application/json"
        )

    except Exception as e:

        st.error("Prediction failed.")
        st.exception(e)


# Footer
st.divider()

st.caption(
    "AutoValue AI | End-to-End Machine Learning "
    "and MLOps Project | Built with Databricks"
)