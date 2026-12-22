import streamlit as st
import joblib
import pandas as pd

st.set_page_config(
    page_title="Warehouse Order Picking Time Predictor",
    page_icon="📦",
    layout="centered"
)

@st.cache_resource
def load_artifacts():
    return joblib.load("warehouse_picking_artifacts.joblib")

saved = load_artifacts()

st.title("📦 Warehouse Order Picking Time Prediction")
st.markdown(
    "Predicts total order picking time (in minutes) before dispatch using a tuned "
    "**Gradient Boosting Regressor** (`R² = 0.9455`, `MAE = 0.994 min`)."
)

st.divider()

col1, col2 = st.columns(2)

with col1:
    item_count = st.slider("Item Count", min_value=1, max_value=40, value=14, step=1)
    total_weight_kg = st.slider("Total Weight (kg)", min_value=1.0, max_value=120.0, value=25.0, step=0.5)

with col2:
    travel_distance_m = st.slider("Travel Distance (m)", min_value=20.0, max_value=400.0, value=165.0, step=1.0)
    storage_zone = st.selectbox(
        "Storage Zone",
        options=["Fast_Moving", "Standard", "Cold_Storage", "Bulk_Heavy"],
        index=1
    )

if st.button("Predict Picking Time", type="primary", use_container_width=True):
    row = pd.DataFrame([{
        "item_count": int(item_count),
        "travel_distance_m": float(travel_distance_m),
        "total_weight_kg": float(total_weight_kg),
        "storage_zone": storage_zone
    }])

    row = pd.get_dummies(row, columns=["storage_zone"], dtype=int)
    row = row.reindex(columns=saved["columns"], fill_value=0)
    row[saved["num_cols"]] = saved["scaler"].transform(row[saved["num_cols"]])

    prediction = saved["model"].predict(row)[0]

    st.success(f"### Estimated Picking Time: **{prediction:.2f} minutes**")
