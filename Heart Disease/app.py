import os
import joblib
import streamlit as st
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model = joblib.load(os.path.join(BASE_DIR, "KNN_heart.pkl"))
scaler = joblib.load(os.path.join(BASE_DIR, "scaler.pkl"))
columns = joblib.load(os.path.join(BASE_DIR, "columns.pkl"))

st.set_page_config(page_title="Heart Predictor", page_icon="❤️")

st.title("❤️ Heart Disease Predictor")
st.write("Enter patient details")

age = st.slider("Age", 18, 100, 40)
sex = st.selectbox("Sex", ["M", "F"])
chest = st.selectbox("Chest Pain", ["ATA", "NAP", "TA", "ASY"])
bp = st.number_input("Resting BP", 80, 250, 120)
chol = st.number_input("Cholesterol", 100, 600, 200)
bs = st.selectbox("Fasting Blood Sugar", [0, 1])
ecg = st.selectbox("Resting ECG", ["Normal", "ST", "LVH"])
hr = st.slider("Max Heart Rate", 60, 220, 150)
angina = st.selectbox("Exercise Angina", ["Y", "N"])
oldpeak = st.slider("Oldpeak", 0.0, 6.0, 1.0)
slope = st.selectbox("ST Slope", ["Up", "Flat", "Down"])

if st.button("Predict"):

    data = pd.DataFrame([{
        "Age": age, "RestingBP": bp,
        "Cholesterol": chol, "FastingBS": bs,
        "MaxHR": hr, "Oldpeak": oldpeak,
        "Sex": sex, "ChestPainType": chest,
        "RestingECG": ecg, "ExerciseAngina": angina,
        "ST_Slope": slope
    }])

    data = pd.get_dummies(data)
    data = data.reindex(columns=columns, fill_value=0)

    data = scaler.transform(data)
    result = model.predict(data)[0]

    if result == 1:
        st.error("Heart Disease Detected")
    else:
        st.success("No Heart Disease Detected")

    st.caption("Educational prediction only, not a medical diagnosis.")
