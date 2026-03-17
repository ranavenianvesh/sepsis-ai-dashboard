import streamlit as st
import pickle
import numpy as np
import pandas as pd
import random
import plotly.graph_objects as go
from twilio.rest import Client

# -----------------------------
# Twilio SMS Function
# -----------------------------

def send_sms_alert(risk_score):

    try:

        account_sid = "ACcde884e0d19c3f5ee47730f68fb19371"
        auth_token = "65e3795174a4e2b18384700fac9080b7"

        client = Client(account_sid, auth_token)

        message = client.messages.create(
            body=f"SEPSIS ALERT! Patient risk level is {risk_score:.2f}%. Immediate attention required.",
            from_="+12139314655",
            to="+919951579152"
        )

        return message.sid

    except Exception as e:
        return str(e)


# -----------------------------
# Load Model
# -----------------------------

model = pickle.load(open("sepsis_model.pkl","rb"))

# -----------------------------
# Dashboard Title
# -----------------------------

st.title("AI Powered Early Sepsis Warning Dashboard")

st.write("Enter patient vital signs to predict sepsis risk")

# -----------------------------
# Patient ID
# -----------------------------

patient_id = st.text_input("Patient ID")

# -----------------------------
# Input Sliders
# -----------------------------

hr = st.slider("Heart Rate",40,150)
temp = st.slider("Temperature",35.0,40.0)
spo2 = st.slider("Oxygen Saturation",80,100)
bp = st.slider("Blood Pressure",80,180)
resp = st.slider("Respiration Rate",10,40)
age = st.slider("Age",10,90)
wbc = st.slider("WBC",3,20)
lactate = st.slider("Lactate",0.0,8.0)

# -----------------------------
# Prediction
# -----------------------------

if st.button("Predict Sepsis Risk"):

    data = np.array([[hr,temp,spo2,bp,resp,age,wbc,lactate]])

    probability = model.predict_proba(data)

    risk_score = probability[0][1]*100

    st.subheader("Sepsis Risk Score")

    st.write(str(round(risk_score,2))+" %")

    # -----------------------------
    # Risk Meter
    # -----------------------------

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=risk_score,
        title={'text': "Sepsis Risk"},
        gauge={
            'axis': {'range':[0,100]},
            'steps':[
                {'range':[0,30],'color':'green'},
                {'range':[30,60],'color':'yellow'},
                {'range':[60,100],'color':'red'}
            ]
        }
    ))

    st.plotly_chart(fig)

    # -----------------------------
    # Risk Levels
    # -----------------------------

    if risk_score < 30:
        st.success("Low Risk")

    elif risk_score < 60:
        st.warning("Medium Risk")

    else:
        st.error("High Sepsis Risk")

    # -----------------------------
    # Risk Factors
    # -----------------------------

    st.subheader("Risk Factors")

    if hr > 110:
        st.write("High Heart Rate")

    if spo2 < 92:
        st.write("Low Oxygen")

    if lactate > 2:
        st.write("High Lactate")

    # -----------------------------
    # SMS Alert
    # -----------------------------

    if risk_score > 60:

        st.error("ALERT: Possible Sepsis Detected!")

        sms_status = send_sms_alert(risk_score)

        st.write("SMS Status:",sms_status)

    # -----------------------------
    # Vital Chart
    # -----------------------------

    st.subheader("Patient Vital Signs")

    vitals = pd.DataFrame({
        "Vital":[
        "Heart Rate",
        "Temperature",
        "SpO2",
        "Blood Pressure",
        "Respiration",
        "WBC",
        "Lactate"
        ],
        "Value":[hr,temp,spo2,bp,resp,wbc,lactate]
    })

    st.bar_chart(vitals.set_index("Vital"))

    # -----------------------------
    # ICU Monitoring Simulation
    # -----------------------------

    st.subheader("Real-Time ICU Monitoring")

    time_series = pd.DataFrame({
        "Heart Rate":[random.randint(80,120) for i in range(20)],
        "Oxygen":[random.randint(85,100) for i in range(20)],
        "Temperature":[round(random.uniform(36,39),2) for i in range(20)]
    })

    st.line_chart(time_series)

    # -----------------------------
    # Download Report
    # -----------------------------

    report = pd.DataFrame({
        "Parameter":["HR","Temp","SpO2","BP","Resp","Age","WBC","Lactate"],
        "Value":[hr,temp,spo2,bp,resp,age,wbc,lactate]
    })

    st.download_button(
        "Download Patient Report",
        report.to_csv(),
        file_name="patient_report.csv"
    )