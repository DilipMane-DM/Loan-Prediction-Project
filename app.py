
import streamlit as st
import pandas as pd
import pickle

# Load trained model
with open("loan_model.pkl", "rb") as f:
    model = pickle.load(f)

# Application title
st.title("Loan Approval Prediction")

st.write("Enter customer details")

# Customer information
gender = st.selectbox("Gender", ["Male", "Female"])

married = st.selectbox("Married", ["Yes", "No"])

dependents = st.selectbox(
    "Dependents", ["0", "1", "2", "3+"]
)

education = st.selectbox(
    "Education", ["Graduate", "Not Graduate"]
)

self_employed = st.selectbox(
    "Self Employed", ["Yes", "No"]
)

applicant_income = st.number_input(
    "Applicant Income", min_value=0, value=5000
)

coapplicant_income = st.number_input(
    "Coapplicant Income", min_value=0, value=2000
)

loan_amount = st.number_input(
    "Loan Amount", min_value=1, value=150
)

loan_term = st.selectbox(
    "Loan Term (Months)", [180, 240, 300, 360, 480]
)

credit_history = st.selectbox(
    "Credit History", [1, 0]
)

property_area = st.selectbox(
    "Property Area", ["Urban", "Semiurban", "Rural"]
)

# Prediction
if st.button("Predict Loan Status"):

    input_data = pd.DataFrame([{
        "Gender": gender,
        "Married": married,
        "Dependents": dependents,
        "Education": education,
        "Self_Employed": self_employed,
        "ApplicantIncome": applicant_income,
        "CoapplicantIncome": coapplicant_income,
        "LoanAmount": loan_amount,
        "Loan_Amount_Term": loan_term,
        "Credit_History": credit_history,
        "Property_Area": property_area
    }])

    prediction = model.predict(input_data)

    st.subheader("Prediction Result")

    if prediction[0] == "Approved":
        st.success("Predicted Status: Approved")
    else:
        st.error("Predicted Status: Rejected")

    st.info("This is an educational ML prediction, not an actual bank decision.")
