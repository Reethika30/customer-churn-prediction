"""Streamlit app for churn prediction."""
import streamlit as st
import pandas as pd
import numpy as np
import pickle

st.set_page_config(page_title="Churn Predictor", page_icon="🔄", layout="wide")
st.title("🔄 Customer Churn Prediction")
st.markdown("Enter customer details to predict churn probability.")

col1, col2, col3 = st.columns(3)
with col1:
    tenure = st.slider("Tenure (months)", 1, 72, 24)
    monthly_charges = st.slider("Monthly Charges ($)", 20, 120, 65)
    num_products = st.slider("Number of Products", 1, 4, 2)
with col2:
    contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
    payment = st.selectbox("Payment Method", ["Credit card", "Bank transfer", "Electronic check", "Mailed check"])
    support_tickets = st.slider("Support Tickets", 0, 10, 2)
with col3:
    has_internet = st.selectbox("Has Internet", [1, 0])
    has_phone = st.selectbox("Has Phone", [1, 0])
    is_senior = st.selectbox("Senior Citizen", [0, 1])

if st.button("Predict Churn", type="primary"):
    st.info("Load model from models/churn_model.pkl to make predictions.")
    # In production: model = pickle.load(open('models/churn_model.pkl', 'rb'))
    st.success(f"Prediction would appear here based on trained model.")
