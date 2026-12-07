"""Streamlit app: predict the chance a booking will be cancelled.

Run:  streamlit run app.py   (after running train_model.py)
"""
import json

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Booking Cancellation Predictor", page_icon="🚌")
st.title("🚌 Booking Cancellation Predictor")
st.caption("A scikit-learn model trained on bus booking data.")

bundle = joblib.load("model.joblib")
model, features = bundle["model"], bundle["features"]
metrics = json.load(open("metrics.json"))

ROUTES = {1: ("Hyderabad - Bengaluru", 570), 2: ("Hyderabad - Chennai", 630),
          3: ("Hyderabad - Vijayawada", 275), 4: ("Hyderabad - Pune", 560),
          5: ("Hyderabad - Mumbai", 710), 6: ("Hyderabad - Warangal", 150),
          7: ("Hyderabad - Tirupati", 560), 8: ("Hyderabad - Goa", 640)}
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

col1, col2 = st.columns(2)
route_id = col1.selectbox("Route", list(ROUTES), format_func=lambda r: ROUTES[r][0])
weekday = col2.selectbox("Travel day", range(7), format_func=lambda d: DAYS[d])
lead_days = col1.slider("Days booked before travel", 0, 45, 7)
fare = col2.number_input("Fare (INR)", 100, 3000, 900, step=50)
hour = col1.selectbox("Departure hour", [6, 9, 18, 21, 22], index=2)
month = col2.slider("Travel month", 1, 12, 6)

row = pd.DataFrame([{
    "route_id": route_id, "travel_weekday": weekday, "lead_days": lead_days,
    "fare": fare, "fare_per_km": fare / ROUTES[route_id][1],
    "departure_hour": hour, "is_weekday": int(weekday < 5),
    "is_night": int(hour >= 21), "travel_month": month}])[features]

if st.button("Predict", type="primary"):
    p = model.predict_proba(row)[0, 1]
    st.metric("Cancellation probability", f"{p:.0%}")
    st.progress(float(p))
    st.write("⚠️ High cancellation risk" if p >= 0.5 else "✅ Likely to be confirmed")

with st.expander("About the model"):
    st.write(f"**Model:** {metrics['best_model']}  |  "
             f"**Test ROC-AUC:** {metrics['test_roc_auc']:.3f}  |  "
             f"**Baseline accuracy:** {metrics['baseline_accuracy']:.3f}")
    st.image("feature_importance.png")
    st.image("confusion_matrix.png")
