
import streamlit as st
import pandas as pd
import joblib
from datetime import date

st.set_page_config(
    page_title="Hotel Price Prediction",
    page_icon="🏨",
    layout="centered"
)


@st.cache_resource
def load_artifacts():
    model = joblib.load("model.pkl")
    hotel_encoder = joblib.load("hotel_encoder.pkl")
    return model, hotel_encoder


model, hotel_encoder = load_artifacts()

st.title("🏨 Hotel Cheapest Rate Predictor")
st.write(
    "Estimate a hotel's cheapest rate using lead time, "
    "occupancy, competitor rates, and weekend status."
)

# Hotel selection
hotel_ids = [str(x) for x in hotel_encoder.classes_]
hotel_id = st.selectbox("Hotel ID", hotel_ids)

# Check-in date and weekday
check_in = st.date_input("Check-in Date", value=date.today())
day_of_week = check_in.weekday()  # Monday=0, Sunday=6

# Weekend feature
is_weekend = st.checkbox(
    "Is check-in on a weekend (Saturday/Sunday)?",
    value=(day_of_week >= 5)
)

# Lead time
lead_time = st.number_input(
    "Lead Time (days)",
    min_value=1,
    max_value=31,
    value=7,
    step=1,
    help="Days between the scraping date and check-in date."
)

# Occupancy
occupancy = st.slider(
    "Occupancy (%)",
    min_value=0,
    max_value=100,
    value=50,
    step=1
)

# Competitor rates
st.subheader("Competitor Rates (₹)")

competitor_min = st.number_input(
    "Competitor Minimum Rate (₹)",
    min_value=0.0,
    value=3000.0,
    step=100.0
)

competitor_avg = st.number_input(
    "Competitor Average Rate (₹)",
    min_value=0.0,
    value=4000.0,
    step=100.0
)

competitor_max = st.number_input(
    "Competitor Maximum Rate (₹)",
    min_value=0.0,
    value=6000.0,
    step=100.0
)

# Prediction
if st.button("Predict Cheapest Rate", type="primary"):

    if not (
        competitor_min <= competitor_avg <= competitor_max
    ):
        st.error(
            "Please ensure competitor minimum ≤ average ≤ maximum."
        )

    else:
        try:
            encoded_hotel_id = hotel_encoder.transform(
                [str(hotel_id)]
            )[0]

            # Feature names match the training notebook.
            input_data = pd.DataFrame([{
                "hotel_id": encoded_hotel_id,
                "lead_time": int(lead_time),
                "day_of_week": int(day_of_week),
                "is_weekend": int(is_weekend),
                "occupancy": float(occupancy),
                "competitor_min": float(competitor_min),
                "competitor_avg": float(competitor_avg),
                "competitor_max": float(competitor_max)
            }])

            # Match the model's training feature order.
            if hasattr(model, "feature_names_in_"):
                input_data = input_data[
                    list(model.feature_names_in_)
                ]

            prediction = max(
                0.0,
                float(model.predict(input_data)[0])
            )

            st.success(
                f"Predicted Cheapest Rate: ₹{prediction:,.2f}"
            )

            st.metric(
                "Estimated Cheapest Rate",
                f"₹{prediction:,.2f}"
            )

            st.caption(
                "This is a model estimate, not a live booking quote "
                "or guaranteed available rate."
            )

            if is_weekend != (day_of_week >= 5):
                st.warning(
                    "The selected weekend status differs from "
                    "the calendar date. Both inputs are being used."
                )

        except Exception as exc:
            st.error(f"Prediction failed: {exc}")

st.divider()
st.caption("Hotel Price Prediction | Prototype")
