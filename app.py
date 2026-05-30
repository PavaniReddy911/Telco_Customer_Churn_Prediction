import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📱",
    layout="centered"
)

# Load files
model = joblib.load("churn_model.pkl")
scaler = joblib.load("scaler.pkl")
features = joblib.load("features.pkl")

st.title("📱 AI Customer Churn Prediction")

st.write("Predict whether a telecom customer is likely to leave.")

st.subheader("Customer Information")

gender = st.selectbox("Gender", ["Female", "Male"])
senior = st.selectbox("Senior Citizen", [0, 1])
partner = st.selectbox("Partner", ["No", "Yes"])
dependents = st.selectbox("Dependents", ["No", "Yes"])

tenure = st.slider(
    "Tenure (Months)",
    0,
    72,
    12
)

monthly_charges = st.number_input(
    "Monthly Charges",
    min_value=0.0,
    value=70.0
)

total_charges = st.number_input(
    "Total Charges",
    min_value=0.0,
    value=1000.0
)

contract = st.selectbox(
    "Contract Type",
    [
        "Month-to-month",
        "One year",
        "Two year"
    ]
)

# Encoding
gender = 1 if gender == "Male" else 0
partner = 1 if partner == "Yes" else 0
dependents = 1 if dependents == "Yes" else 0

contract_map = {
    "Month-to-month": 0,
    "One year": 1,
    "Two year": 2
}

contract = contract_map[contract]

# Create feature vector
input_data = np.zeros(len(features))

feature_map = {
    "gender": gender,
    "SeniorCitizen": senior,
    "Partner": partner,
    "Dependents": dependents,
    "tenure": tenure,
    "MonthlyCharges": monthly_charges,
    "TotalCharges": total_charges,
    "Contract": contract
}

for i, col in enumerate(features):
    if col in feature_map:
        input_data[i] = feature_map[col]

if st.button("Predict Churn"):

    try:
        input_scaled = scaler.transform(
            input_data.reshape(1, -1)
        )

        prediction = model.predict(input_scaled)[0]

        probability = model.predict_proba(
            input_scaled
        )[0][1]

        st.subheader("Prediction Result")

        if prediction == 1:
            st.error(
                f"⚠ Customer likely to Churn\n\nProbability: {probability:.2%}"
            )
        else:
            st.success(
                f"✅ Customer likely to Stay\n\nProbability: {(1-probability):.2%}"
            )

    except Exception as e:
        st.error(f"Error: {e}")

st.markdown("---")
st.caption("Deep Learning Assignment 1 - Customer Churn Prediction")
