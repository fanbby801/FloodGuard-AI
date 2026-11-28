
import streamlit as st
import pandas as pd
import joblib

model = joblib.load("flood_model.pkl")

st.set_page_config(page_title="FloodGuard AI", page_icon="🌊")

st.title("🌊 FloodGuard AI")
st.subheader("AI-Based Flood Detection and Early Warning System")

st.write("Enter Environmental Data Below")

rainfall = st.number_input("Rainfall (mm)", 0.0, 500.0, 50.0)
water = st.number_input("River Water Level (m)", 0.0, 20.0, 3.0)
rise = st.number_input("Water Level Rise", 0.0, 5.0, 0.5)
humidity = st.number_input("Humidity (%)", 0.0, 100.0, 60.0)
soil = st.number_input("Soil Moisture (%)", 0.0, 100.0, 40.0)

if st.button("Predict Flood Risk"):

    inputs = pd.DataFrame([[
        rainfall, water, rise, humidity, soil
    ]], columns=[
        'Rainfall', 'Water_Level', 'Water_Rise',
        'Humidity', 'Soil_Moisture'
    ])

    result = model.predict(inputs)[0]

    st.subheader("Flood Prediction Result")

    if result == "High":
        st.error("HIGH FLOOD RISK ⚠️")
    elif result == "Medium":
        st.warning("MEDIUM FLOOD RISK")
    else:
        st.success("LOW FLOOD RISK")

    st.write("Predicted Risk:", result)
    st.write("Prediction Probabilities:")
    st.bar_chart(
        pd.Series(model.predict_proba(inputs)[0],
                  index=model.classes_)
    )
