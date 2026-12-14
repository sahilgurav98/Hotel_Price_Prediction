import os
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Hotel Price Recommender",
    page_icon="🏨",
    layout="wide",
)

MODEL_PATH = "hotel_10001_price_model.joblib"
DEFAULT_COMP_IDS = [
    10012,
    20153,
    20130,
    10011,
    10002,
    10004,
    26841,
    24136,
    30219,
    482569,
]
DEFAULT_FEATURES = [
    "hotel_id",
    "day_of_week",
    "is_weekend",
    "lead_time",
    "occupancy",
    "estimated_price",
    "num_active_comps",
    "comp_min",
    "comp_median",
    "comp_max",
] + [f"comp_{c}" for c in DEFAULT_COMP_IDS]


# ==========================================
# Abstracted Backend Engine (Hidden from UI)
# ==========================================
@st.cache_resource
def load_pricing_engine(path: str):
  if os.path.exists(path):
    artifact = joblib.load(path)
    if isinstance(artifact, dict) and "model" in artifact:
      return (
          artifact["model"],
          artifact.get("feature_cols", DEFAULT_FEATURES),
          artifact.get("comp_ids", DEFAULT_COMP_IDS),
          artifact.get("target_hotel", 10001),
      )
    return artifact, DEFAULT_FEATURES, DEFAULT_COMP_IDS, 10001
  return None, DEFAULT_FEATURES, DEFAULT_COMP_IDS, 10001


def _build_feature_frame(
    hotel_id: int,
    estimated_price: float,
    lead_time: int,
    occupancy: float,
    day_of_week: int,
    active_comp_prices: list[float],
    feature_cols: list[str],
    comp_ids: list[int],
) -> pd.DataFrame:
  """Automatically derives statistical, count, calendar, and competitor slot features."""
  clean_prices = [float(p) for p in active_comp_prices if p is not None and p > 0]
  n_active = len(clean_prices)

  record = {
      "hotel_id": int(hotel_id),
      "day_of_week": int(day_of_week),
      "is_weekend": int(day_of_week in [4, 5, 6]),
      "lead_time": int(lead_time),
      "occupancy": float(occupancy),
      "estimated_price": float(estimated_price),
      "num_active_comps": n_active,
      "comp_min": float(np.min(clean_prices)) if clean_prices else np.nan,
      "comp_median": float(np.median(clean_prices)) if clean_prices else np.nan,
      "comp_max": float(np.max(clean_prices)) if clean_prices else np.nan,
  }

  for idx, cid in enumerate(comp_ids):
    record[f"comp_{cid}"] = (
        clean_prices[idx] if idx < len(clean_prices) else np.nan
    )

  for col in feature_cols:
    if col not in record:
      record[col] = np.nan

  return pd.DataFrame([record])[feature_cols]


def _fallback_rule_price(
    estimated_price: float,
    lead_time: int,
    occupancy: float,
    active_comp_prices: list[float],
) -> float:
  """Used only if the .joblib model file has not been generated yet."""
  lt_norm = np.clip((lead_time - 1) / 30.0, 0.0, 1.0)
  occ_norm = np.clip(occupancy / 100.0, 0.0, 1.0)
  mult_pct = np.clip(-45 + 145 * (0.65 * occ_norm + 0.35 * lt_norm), -50, 100)
  p_mult = estimated_price * (1.0 + mult_pct / 100.0)

  avail = sorted([float(p) for p in active_comp_prices if p and p > 0])
  if not avail:
    return float(p_mult)

  rho_target = np.clip(0.10 + 0.85 * (occ_norm**1.2), 0.0, 1.0)
  idx = int(np.clip(round(rho_target * len(avail)), 0, len(avail)))
  if idx == 0:
    p_rank = avail[0] * 0.96
  elif idx < len(avail):
    p_rank = 0.5 * (avail[idx - 1] + avail[idx])
  else:
    p_rank = avail[-1] * 1.05
  return float(0.5 * p_mult + 0.5 * p_rank)


def predict_recommendation(
    model,
    feature_cols,
    comp_ids,
    hotel_id: int,
    estimated_price: float,
    lead_time: int,
    occupancy: float,
    day_of_week: int,
    active_comp_prices: list[float],
) -> dict:
  """Runs feature abstraction, model prediction, and ascending market ranking."""
  X_feat = _build_feature_frame(
      hotel_id=hotel_id,
      estimated_price=estimated_price,
      lead_time=lead_time,
      occupancy=occupancy,
      day_of_week=day_of_week,
      active_comp_prices=active_comp_prices,
      feature_cols=feature_cols,
      comp_ids=comp_ids,
  )

  if model is not None:
    pred_price = float(model.predict(X_feat)[0])
  else:
    pred_price = _fallback_rule_price(
        estimated_price, lead_time, occupancy, active_comp_prices
    )

  pred_price = max(500.0, round(pred_price, 2))
  avail_sorted = sorted(
      [float(p) for p in active_comp_prices if p is not None and p > 0]
  )

  # Rank 1 = lowest price (cheapest); booked/unavailable hotels excluded
  rank = sum(1 for p in avail_sorted if p < pred_price) + 1
  total_active_hotels = len(avail_sorted) + 1

  return {
      "recommended_price": pred_price,
      "rank": rank,
      "total_hotels": total_active_hotels,
      "comp_avg": float(np.mean(avail_sorted)) if avail_sorted else 0.0,
      "comp_min": float(np.min(avail_sorted)) if avail_sorted else 0.0,
      "comp_max": float(np.max(avail_sorted)) if avail_sorted else 0.0,
      "avail_sorted": avail_sorted,
  }


# ==========================================
# Interactive UI
# ==========================================
model, feature_cols, comp_ids, default_hotel_id = load_pricing_engine(
    MODEL_PATH
)

st.title("🏨 Dynamic Hotel Price Recommendation System")
st.caption(
    "Enter hotel inputs and active competitor prices—feature engineering,"
    " market statistics, and ranking are computed automatically."
)

if model is None:
  st.warning(
      f"`{MODEL_PATH}` not found in the current folder yet. Running with the"
      " fallback pricing formula until you run the training notebook and save"
      " the model."
  )

with st.sidebar:
  st.header("1. Hotel & Demand Inputs")
  hotel_id = st.number_input(
      "Hotel ID", value=int(default_hotel_id), step=1, format="%d"
  )
  estimated_price = st.number_input(
      "Estimated Base Price (₹)",
      min_value=500.0,
      max_value=100000.0,
      value=6500.0,
      step=100.0,
  )
  lead_time = st.slider("Lead Time (Days)", min_value=1, max_value=31, value=10)
  occupancy = st.slider(
      "Occupancy (%)", min_value=0.0, max_value=100.0, value=65.0, step=1.0
  )

  day_names = [
      "Monday",
      "Tuesday",
      "Wednesday",
      "Thursday",
      "Friday",
      "Saturday",
      "Sunday",
  ]
  selected_day = st.selectbox("Check-in Day of Week", day_names, index=4)
  day_of_week = day_names.index(selected_day)

  st.divider()
  st.header("2. Dynamic Competitor Count")
  num_comps = st.slider(
      "Active Competitors (Unbooked)", min_value=4, max_value=10, value=6
  )

st.subheader(f"Enter Prices for {num_comps} Active Competitors")
default_sample_prices = [
    4200,
    5100,
    5800,
    6400,
    7200,
    7900,
    8500,
    9200,
    9800,
    10500,
]

cols = st.columns(5)
comp_prices = []
for i in range(num_comps):
  with cols[i % 5]:
    val = st.number_input(
        f"Competitor {i + 1} (₹)",
        min_value=500.0,
        max_value=100000.0,
        value=float(default_sample_prices[i]),
        step=100.0,
        key=f"comp_input_{i}",
    )
    comp_prices.append(val)

run_btn = st.button(
    "🚀 Generate Price Recommendation", type="primary", use_container_width=True
)

if run_btn or "last_result" in st.session_state:
  if run_btn:
    st.session_state["last_result"] = predict_recommendation(
        model=model,
        feature_cols=feature_cols,
        comp_ids=comp_ids,
        hotel_id=hotel_id,
        estimated_price=estimated_price,
        lead_time=lead_time,
        occupancy=occupancy,
        day_of_week=day_of_week,
        active_comp_prices=comp_prices,
    )

  res = st.session_state["last_result"]

  st.divider()
  m1, m2, m3, m4 = st.columns(4)
  m1.metric("Recommended Price", f"₹{res['recommended_price']:,.2f}")
  m2.metric("Market Rank (1 = Cheapest)", f"#{res['rank']} / {res['total_hotels']}")
  m3.metric("Competitor Average", f"₹{res['comp_avg']:,.2f}")
  m4.metric(
      "Competitor Range", f"₹{res['comp_min']:,.0f} – ₹{res['comp_max']:,.0f}"
  )

  # Sorted market ladder (ascending price)
  ladder_items = [{"Property": f"Competitor (Price ₹{p:,.0f})", "Price": p, "Type": "Competitor"} for p in res["avail_sorted"]]
  ladder_items.append({"Property": f"Your Hotel ({hotel_id}) — Recommended", "Price": res["recommended_price"], "Type": "Target Hotel"})
  ladder_df = pd.DataFrame(ladder_items).sort_values("Price", ascending=True).reset_index(drop=True)
  ladder_df.index = ladder_df.index + 1
  ladder_df.index.name = "Rank"

  left_col, right_col = st.columns([1.1, 1.2])

  with left_col:
    st.markdown("### 📊 Price Ranking Ladder (Lowest to Highest)")
    st.dataframe(ladder_df, use_container_width=True)

  with right_col:
    st.markdown("### 📈 Live Occupancy Elasticity Curve")
    occ_sweep = np.linspace(5, 98, 25)
    sweep_prices = [
        predict_recommendation(
            model=model,
            feature_cols=feature_cols,
            comp_ids=comp_ids,
            hotel_id=hotel_id,
            estimated_price=estimated_price,
            lead_time=lead_time,
            occupancy=float(o),
            day_of_week=day_of_week,
            active_comp_prices=comp_prices,
        )["recommended_price"]
        for o in occ_sweep
    ]

    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    ax.plot(occ_sweep, sweep_prices, marker="o", markersize=4)
    ax.axvline(occupancy, color="red", linestyle="--", label=f"Current Occ ({occupancy:.0f}%)")
    ax.set_xlabel("Occupancy (%)")
    ax.set_ylabel("Recommended Price (₹)")
    ax.set_title("How Occupancy Shifts Recommended Price")
    ax.legend()
    plt.tight_layout()
    st.pyplot(fig)