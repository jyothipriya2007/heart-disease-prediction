import streamlit as st
import numpy as np
import pickle

# Load trained model
model = pickle.load(open("heart_model.pkl", "rb"))

st.title("Heart Disease Prediction System")

# Inputs matching your dataset
age = st.number_input("Age", 1, 120)
sex = st.selectbox("Sex", ["M", "F"])
chest_pain = st.selectbox("Chest Pain Type", ["ATA", "NAP", "ASY", "TA"])
resting_bp = st.number_input("Resting Blood Pressure", 0, 300)
cholesterol = st.number_input("Cholesterol", 0, 600)
fasting_bs = st.selectbox("Fasting Blood Sugar (0 = No, 1 = Yes)", [0, 1])
rest_ecg = st.selectbox("Resting ECG", ["Normal", "ST", "LVH"])
max_hr = st.number_input("Max Heart Rate", 60, 250)
exercise_angina = st.selectbox("Exercise Angina", ["Y", "N"])
oldpeak = st.number_input("Oldpeak", 0.0, 10.0)
st_slope = st.selectbox("ST Slope", ["Up", "Flat", "Down"])

# Encoding (must match training encoding logic)
sex = 1 if sex == "M" else 0

chest_map = {"ATA":0, "NAP":1, "ASY":2, "TA":3}
ecg_map = {"Normal":0, "ST":1, "LVH":2}
angina_map = {"N":0, "Y":1}
slope_map = {"Up":2, "Flat":1, "Down":0}

if st.button("Predict"):

    input_data = np.array([[age,
                            sex,
                            chest_map[chest_pain],
                            resting_bp,
                            cholesterol,
                            fasting_bs,
                            ecg_map[rest_ecg],
                            max_hr,
                            angina_map[exercise_angina],
                            oldpeak,
                            slope_map[st_slope]]])

    prediction = model.predict(input_data)
    probability = model.predict_proba(input_data)

    if prediction[0] == 1:
        st.error(f"High Risk of Heart Disease\n\nProbability: {probability[0][1]*100:.2f}%")
    else:
        st.success(f"Low Risk of Heart Disease\n\nProbability: {probability[0][0]*100:.2f}%")