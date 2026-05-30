import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
import joblib

# ---------------------------
# LOAD MODEL
# ---------------------------

model = tf.keras.models.load_model(
    "customer_churn_ann.h5"
)

scaler = joblib.load(
    "scaler.pkl"
)

# ---------------------------
# PAGE CONFIG
# ---------------------------

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📱",
    layout="wide"
)

# ---------------------------
# TITLE
# ---------------------------

st.title("📱 AI Customer Churn Prediction")

st.markdown(
"""
Predict whether a telecom customer
is likely to leave the company.
"""
)

st.divider()

# ---------------------------
# INPUTS
# ---------------------------

col1, col2 = st.columns(2)

with col1:

    gender = st.selectbox(
        "Gender",
        ["Female","Male"]
    )

    senior = st.selectbox(
        "Senior Citizen",
        [0,1]
    )

    partner = st.selectbox(
        "Partner",
        ["No","Yes"]
    )

    dependents = st.selectbox(
        "Dependents",
        ["No","Yes"]
    )

    tenure = st.slider(
        "Tenure (Months)",
        0,
        72,
        12
    )

    phone_service = st.selectbox(
        "Phone Service",
        ["No","Yes"]
    )

    multiple_lines = st.selectbox(
        "Multiple Lines",
        ["No","Yes"]
    )

with col2:

    internet_service = st.selectbox(
        "Internet Service",
        ["DSL","Fiber optic","No"]
    )

    contract = st.selectbox(
        "Contract",
        [
            "Month-to-month",
            "One year",
            "Two year"
        ]
    )

    paperless = st.selectbox(
        "Paperless Billing",
        ["No","Yes"]
    )

    payment_method = st.selectbox(
        "Payment Method",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)"
        ]
    )

    monthly_charges = st.number_input(
        "Monthly Charges",
        value=70.0
    )

    total_charges = st.number_input(
        "Total Charges",
        value=1000.0
    )

# ---------------------------
# SIMPLE ENCODING
# ---------------------------

gender = 1 if gender=="Male" else 0
partner = 1 if partner=="Yes" else 0
dependents = 1 if dependents=="Yes" else 0
phone_service = 1 if phone_service=="Yes" else 0
multiple_lines = 1 if multiple_lines=="Yes" else 0
paperless = 1 if paperless=="Yes" else 0

internet_map = {
    "DSL":0,
    "Fiber optic":1,
    "No":2
}

contract_map = {
    "Month-to-month":0,
    "One year":1,
    "Two year":2
}

payment_map = {
    "Electronic check":0,
    "Mailed check":1,
    "Bank transfer (automatic)":2,
    "Credit card (automatic)":3
}

internet_service = internet_map[internet_service]
contract = contract_map[contract]
payment_method = payment_map[payment_method]

# ---------------------------
# PREDICTION
# ---------------------------

if st.button("Predict Churn"):

    data = np.array([[
        gender,
        senior,
        partner,
        dependents,
        tenure,
        phone_service,
        multiple_lines,
        internet_service,
        contract,
        paperless,
        payment_method,
        monthly_charges,
        total_charges
    ]])

    try:

        data = scaler.transform(data)

        prediction = model.predict(data)

        probability = float(prediction[0][0])

        st.subheader("Prediction Result")

        if probability > 0.5:

            st.error(
                f"⚠ Customer likely to Churn\n\nProbability: {probability:.2%}"
            )

        else:

            st.success(
                f"✅ Customer likely to Stay\n\nProbability: {(1-probability):.2%}"
            )

    except Exception as e:

        st.error(
            f"Feature mismatch.\n\nError: {e}"
        )

# ---------------------------
# FOOTER
# ---------------------------

st.divider()

st.caption(
    "Deep Learning Assignment - ANN Customer Churn Prediction"
)
