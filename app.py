# app.py
import streamlit as st
import pickle
import numpy as np

# Load model and scaler
with open('knn_model.pkl','rb') as f:
    model=pickle.load(f)

with open('scaler.pkl','rb') as f:
    scaler=pickle.load(f)

# Title and description
st.title(" 💰 Loan Approval Prediction")
st.markdown("Enter your financial details below to see if your loan will be approved.")


# Input fields in two columns for better layout
col1,col2=st.columns(2)

with col1:
    age=st.slider("Age",18,70,30)
    annual_income = st.slider("Annual Income (in $1,000s)", 20,200,60)
    credit_score = st.slider("Credit Score", 300 ,850 , 650)
    loan_amount =st.slider("Loan Amount (in $1,000s)",5 ,100, 30)


    with col2:
        employment_years=st.slider("Years of Employment",0,40,5)
        debt_to_income =st.slider("Debt-to-Income Ratio",0.0 ,1.0 , 0.3,step=0.01)
        dependents=st.slider("Number of Dependents",0,5,1) 
    

# Prediction Button
if st.button ("Predict Loan Approval",type="primary"):
    # prepare input as 2D array
    input_data=np.array([[age,annual_income,credit_score,loan_amount,
                          employment_years,debt_to_income,dependents]])


    # Scale the input 
    input_scaled = scaler.transform(input_data)

    # predict class and probabilities
    prediction =model.predict(input_scaled)[0]
    proba =model.predict_proba(input_scaled)[0]

    # Display result
    st.divider()
    if prediction ==1:
        st.success(f" Loan Approves! (Confidence: {proba[1]*100:.1f}%)")
    else:
        st.error(f" Loan Rejected. (Confidence :{proba[0]*100:.1f}%)")


#Additional info

st.sidebar.header("About")
st.sidebar.info(
    "This app uses a K-Nearest Neighbours model trained on synthetic data.\n\n"
    "**Features Used : Age,Annual Income, Credit Score , Loan Amount ,"
    "Employment Years, Debt-to-Income Ratio, Dependents.**"

)



