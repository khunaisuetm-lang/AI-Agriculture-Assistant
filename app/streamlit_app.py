"""
streamlit_app.py
-----------------
AI Agriculture Assistant — Capstone Dashboard combining 4 ML modules:
  1. Crop Recommendation
  2. Fertilizer Recommendation
  3. Crop Yield Prediction
  4. Disease Prediction

Run locally with:  streamlit run streamlit_app.py
"""

import streamlit as st
import pandas as pd
import joblib
import os

st.set_page_config(
    page_title="AI Agriculture Assistant",
    page_icon="🌿",
    layout="centered"
)

MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")


@st.cache_resource
def load_crop_rec():
    d = f"{MODEL_DIR}/crop_rec"
    return (joblib.load(f"{d}/best_model.pkl"), joblib.load(f"{d}/crop_encoder.pkl"),
            joblib.load(f"{d}/feature_cols.pkl"), joblib.load(f"{d}/best_model_name.pkl"))


@st.cache_resource
def load_fertilizer():
    d = f"{MODEL_DIR}/fertilizer"
    return (joblib.load(f"{d}/best_model.pkl"), joblib.load(f"{d}/soil_encoder.pkl"),
            joblib.load(f"{d}/crop_encoder.pkl"), joblib.load(f"{d}/fert_encoder.pkl"),
            joblib.load(f"{d}/feature_cols.pkl"), joblib.load(f"{d}/best_model_name.pkl"))


@st.cache_resource
def load_yield():
    d = f"{MODEL_DIR}/yield"
    return (joblib.load(f"{d}/best_model.pkl"), joblib.load(f"{d}/crop_encoder.pkl"),
            joblib.load(f"{d}/season_encoder.pkl"), joblib.load(f"{d}/state_encoder.pkl"),
            joblib.load(f"{d}/feature_cols.pkl"), joblib.load(f"{d}/best_model_name.pkl"))


@st.cache_resource
def load_disease():
    d = f"{MODEL_DIR}/disease"
    return (joblib.load(f"{d}/best_model.pkl"), joblib.load(f"{d}/crop_encoder.pkl"),
            joblib.load(f"{d}/disease_encoder.pkl"), joblib.load(f"{d}/feature_cols.pkl"),
            joblib.load(f"{d}/best_model_name.pkl"))


st.title("🌿 AI Agriculture Assistant")
st.caption("AlgoHub ML Internship — Week 8 Capstone Project")
st.markdown("An end-to-end intelligent system combining **4 ML modules** for smarter farming decisions.")

tab1, tab2, tab3, tab4 = st.tabs([
    "🌾 Crop Recommendation", "🧪 Fertilizer Recommendation",
    "📈 Yield Prediction", "🩺 Disease Prediction"
])

# ---------------------------------------------------------------------
# TAB 1: CROP RECOMMENDATION
# ---------------------------------------------------------------------
with tab1:
    model, crop_encoder, feature_cols, model_name = load_crop_rec()
    st.subheader("Crop Recommendation")
    st.caption(f"Model: {model_name}")

    c1, c2 = st.columns(2)
    with c1:
        n = st.slider("Nitrogen (N)", 0, 150, 60, key="cr_n")
        p = st.slider("Phosphorous (P)", 0, 80, 35, key="cr_p")
        k = st.slider("Potassium (K)", 0, 80, 35, key="cr_k")
        temp = st.slider("Temperature (°C)", 5, 45, 25, key="cr_temp")
    with c2:
        hum = st.slider("Humidity (%)", 10, 100, 60, key="cr_hum")
        ph = st.slider("Soil pH", 3.5, 9.0, 6.5, key="cr_ph")
        rain = st.slider("Rainfall (mm)", 100, 2600, 900, key="cr_rain")

    if st.button("🌱 Recommend Crop", use_container_width=True):
        input_df = pd.DataFrame([{
            "Nitrogen": n, "Phosphorous": p, "Potassium": k,
            "Temperature": temp, "Humidity": hum, "pH": ph, "Rainfall": rain
        }])[feature_cols]
        pred = model.predict(input_df)[0]
        crop = crop_encoder.inverse_transform([pred])[0]
        st.success(f"### ✅ Recommended Crop: **{crop}**")

# ---------------------------------------------------------------------
# TAB 2: FERTILIZER RECOMMENDATION
# ---------------------------------------------------------------------
with tab2:
    model, soil_encoder, crop_encoder, fert_encoder, feature_cols, model_name = load_fertilizer()
    st.subheader("Fertilizer Recommendation")
    st.caption(f"Model: {model_name}")

    c1, c2 = st.columns(2)
    with c1:
        temp = st.slider("Temperature (°C)", 10, 50, 28, key="f_temp")
        hum = st.slider("Humidity (%)", 10, 100, 55, key="f_hum")
        moist = st.slider("Soil Moisture (%)", 10, 80, 40, key="f_moist")
        soil = st.selectbox("Soil Type", soil_encoder.classes_, key="f_soil")
    with c2:
        crop = st.selectbox("Crop Type", crop_encoder.classes_, key="f_crop")
        n = st.slider("Nitrogen (N)", 0, 50, 20, key="f_n")
        k = st.slider("Potassium (K)", 0, 50, 20, key="f_k")
        p = st.slider("Phosphorous (P)", 0, 50, 20, key="f_p")

    if st.button("🧪 Recommend Fertilizer", use_container_width=True):
        input_df = pd.DataFrame([{
            "Temperature": temp, "Humidity": hum, "Moisture": moist,
            "Soil_Type_enc": soil_encoder.transform([soil])[0],
            "Crop_Type_enc": crop_encoder.transform([crop])[0],
            "Nitrogen": n, "Potassium": k, "Phosphorous": p
        }])[feature_cols]
        pred = model.predict(input_df)[0]
        fert = fert_encoder.inverse_transform([pred])[0]
        st.success(f"### ✅ Recommended Fertilizer: **{fert}**")

# ---------------------------------------------------------------------
# TAB 3: YIELD PREDICTION
# ---------------------------------------------------------------------
with tab3:
    model, crop_encoder, season_encoder, state_encoder, feature_cols, model_name = load_yield()
    st.subheader("Crop Yield Prediction")
    st.caption(f"Model: {model_name}")

    c1, c2 = st.columns(2)
    with c1:
        crop = st.selectbox("Crop", crop_encoder.classes_, key="y_crop")
        season = st.selectbox("Season", season_encoder.classes_, key="y_season")
        state = st.selectbox("State/Region", state_encoder.classes_, key="y_state")
        area = st.number_input("Area (Hectares)", 0.5, 100.0, 10.0, 0.5, key="y_area")
        rain = st.slider("Rainfall (mm)", 100, 3000, 1200, key="y_rain")
    with c2:
        temp = st.slider("Temperature (°C)", 5, 50, 27, key="y_temp")
        hum = st.slider("Humidity (%)", 10, 100, 60, key="y_hum")
        n = st.slider("Nitrogen (N)", 0, 150, 60, key="y_n")
        p = st.slider("Phosphorous (P)", 0, 100, 40, key="y_p")
        k = st.slider("Potassium (K)", 0, 100, 40, key="y_k")
    pesticide = st.slider("Pesticide Use", 0.0, 25.0, 10.0, key="y_pest")

    if st.button("📈 Predict Yield", use_container_width=True):
        input_df = pd.DataFrame([{
            "Crop_enc": crop_encoder.transform([crop])[0],
            "Season_enc": season_encoder.transform([season])[0],
            "State_enc": state_encoder.transform([state])[0],
            "Area_Hectares": area, "Rainfall_mm": rain, "Temperature": temp,
            "Humidity": hum, "Nitrogen": n, "Phosphorous": p, "Potassium": k,
            "Pesticide_Use": pesticide
        }])[feature_cols]
        pred = model.predict(input_df)[0]
        st.success(f"### 🌾 Predicted Yield: **{pred:.2f} tonnes/hectare**")
        st.info(f"### 📦 Estimated Total Production: **{pred * area:.2f} tonnes**")

# ---------------------------------------------------------------------
# TAB 4: DISEASE PREDICTION
# ---------------------------------------------------------------------
with tab4:
    model, crop_encoder, disease_encoder, feature_cols, model_name = load_disease()
    st.subheader("Crop Disease Prediction")
    st.caption(f"Model: {model_name}")
    st.markdown("Rate the observed plant symptoms on a scale of 0 (none) to 10 (severe).")

    crop = st.selectbox("Crop", crop_encoder.classes_, key="d_crop")
    c1, c2 = st.columns(2)
    with c1:
        spots = st.slider("Leaf Spots Severity", 0.0, 10.0, 2.0, key="d_spots")
        yellow = st.slider("Yellowing Severity", 0.0, 10.0, 2.0, key="d_yellow")
        wilt = st.slider("Wilting Severity", 0.0, 10.0, 1.0, key="d_wilt")
    with c2:
        leaf_temp = st.slider("Leaf Surface Temp (°C)", 10, 45, 25, key="d_temp")
        hum = st.slider("Humidity (%)", 10, 100, 55, key="d_hum")

    if st.button("🩺 Diagnose Plant", use_container_width=True):
        input_df = pd.DataFrame([{
            "Crop_enc": crop_encoder.transform([crop])[0],
            "Leaf_Spots_Severity": spots, "Yellowing_Severity": yellow,
            "Wilting_Severity": wilt, "Leaf_Temperature": leaf_temp, "Humidity": hum
        }])[feature_cols]
        pred = model.predict(input_df)[0]
        disease = disease_encoder.inverse_transform([pred])[0]
        if disease == "Healthy":
            st.success(f"### ✅ Diagnosis: **{disease}** — no action needed")
        else:
            st.error(f"### ⚠️ Diagnosis: **{disease}** — consult an agronomist for treatment")

st.divider()
with st.expander("ℹ️ About this capstone project"):
    st.write("""
    This is the **Week 8 Capstone Project** of the AlgoHub Software House ML
    Internship Program, integrating four independent ML pipelines into one
    unified AI Agriculture Assistant:

    1. **Crop Recommendation** — suggests the best crop from soil & climate data
    2. **Fertilizer Recommendation** — suggests the right fertilizer for soil/crop conditions
    3. **Crop Yield Prediction** — forecasts expected production
    4. **Disease Prediction** — flags likely plant disease from observed symptoms

    Each module uses its own trained classifier/regressor (Random Forest, KNN,
    XGBoost, LightGBM — best model auto-selected per module).
    **Backend:** FastAPI (see `/api`) exposes all 4 modules as REST endpoints.
    """)
