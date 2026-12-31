import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Heart Disease Predictor",
    page_icon="❤️",
    layout="centered"
)


saved_model = joblib.load("heart_model.pkl")
model = saved_model["model"]
features = saved_model["features"]

st.title("❤️ Heart Disease Prediction System")
st.write("Machine Learning Based Heart Disease Prediction")

st.divider()

st.subheader("Enter Patient Medical Details")

age = st.number_input("Age", 1, 120, 52)
sex = st.selectbox("Sex", [0, 1])
cp = st.selectbox("Chest Pain Type (cp)", [0, 1, 2, 3])
trestbps = st.number_input("Resting Blood Pressure", 50, 250, 125)
chol = st.number_input("Cholesterol", 50, 600, 212)
fbs = st.selectbox("Fasting Blood Sugar (fbs)", [0, 1])
restecg = st.selectbox("Resting ECG (restecg)", [0, 1, 2])
thalach = st.number_input("Maximum Heart Rate", 50, 250, 168)
exang = st.selectbox("Exercise Induced Angina (exang)", [0, 1])
oldpeak = st.number_input("Oldpeak", 0.0, 10.0, 1.0)
slope = st.selectbox("Slope", [0, 1, 2])
ca = st.selectbox("Number of Major Vessels (ca)", [0, 1, 2, 3, 4])
thal = st.selectbox("Thal", [0, 1, 2, 3])

st.divider()

if st.button("Predict Heart Disease", type="primary"):

    patient = pd.DataFrame([{
        "age": age,
        "sex": sex,
        "cp": cp,
        "trestbps": trestbps,
        "chol": chol,
        "fbs": fbs,
        "restecg": restecg,
        "thalach": thalach,
        "exang": exang,
        "oldpeak": oldpeak,
        "slope": slope,
        "ca": ca,
        "thal": thal
    }])

    patient = patient[features]

    prediction = model.predict(patient)[0]
    probability = model.predict_proba(patient)[0][1]

    st.subheader("Prediction Result")

    st.metric(
        "Estimated Heart Disease Probability",
        f"{probability * 100:.1f}%"
    )

    if prediction == 1:
        st.error("Model Prediction: Heart Disease")
    else:
        st.success("Model Prediction: No Heart Disease")

    st.caption(
        "Educational demonstration only. "
        "This is not a medical diagnosis."
    )
