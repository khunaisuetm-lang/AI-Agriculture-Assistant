"""
main.py
--------
FastAPI backend for the AI Agriculture Assistant capstone.
Exposes 4 endpoints: /crop-recommend, /fertilizer-recommend, /predict-yield, /predict-disease
Run locally with:  uvicorn main:app --reload
Docs available at: http://127.0.0.1:8000/docs
"""

import os
import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")

app = FastAPI(
    title="AI Agriculture Assistant API",
    description="AlgoHub ML Internship - Week 8 Capstone Project (4 integrated ML modules)",
    version="1.0.0"
)

# ---- Load all 4 modules at startup ----
crop_model = joblib.load(f"{MODEL_DIR}/crop_rec/best_model.pkl")
crop_crop_encoder = joblib.load(f"{MODEL_DIR}/crop_rec/crop_encoder.pkl")
crop_feature_cols = joblib.load(f"{MODEL_DIR}/crop_rec/feature_cols.pkl")

fert_model = joblib.load(f"{MODEL_DIR}/fertilizer/best_model.pkl")
fert_soil_encoder = joblib.load(f"{MODEL_DIR}/fertilizer/soil_encoder.pkl")
fert_crop_encoder = joblib.load(f"{MODEL_DIR}/fertilizer/crop_encoder.pkl")
fert_fert_encoder = joblib.load(f"{MODEL_DIR}/fertilizer/fert_encoder.pkl")
fert_feature_cols = joblib.load(f"{MODEL_DIR}/fertilizer/feature_cols.pkl")

yield_model = joblib.load(f"{MODEL_DIR}/yield/best_model.pkl")
yield_crop_encoder = joblib.load(f"{MODEL_DIR}/yield/crop_encoder.pkl")
yield_season_encoder = joblib.load(f"{MODEL_DIR}/yield/season_encoder.pkl")
yield_state_encoder = joblib.load(f"{MODEL_DIR}/yield/state_encoder.pkl")
yield_feature_cols = joblib.load(f"{MODEL_DIR}/yield/feature_cols.pkl")

disease_model = joblib.load(f"{MODEL_DIR}/disease/best_model.pkl")
disease_crop_encoder = joblib.load(f"{MODEL_DIR}/disease/crop_encoder.pkl")
disease_disease_encoder = joblib.load(f"{MODEL_DIR}/disease/disease_encoder.pkl")
disease_feature_cols = joblib.load(f"{MODEL_DIR}/disease/feature_cols.pkl")


# ---- Request schemas ----
class CropRecInput(BaseModel):
    nitrogen: float = Field(..., example=80)
    phosphorous: float = Field(..., example=40)
    potassium: float = Field(..., example=40)
    temperature: float = Field(..., example=25)
    humidity: float = Field(..., example=70)
    ph: float = Field(..., example=6.5)
    rainfall: float = Field(..., example=1200)


class FertilizerInput(BaseModel):
    temperature: float = Field(..., example=28)
    humidity: float = Field(..., example=55)
    moisture: float = Field(..., example=40)
    soil_type: str = Field(..., example="Loamy")
    crop_type: str = Field(..., example="Maize")
    nitrogen: float = Field(..., example=20)
    potassium: float = Field(..., example=20)
    phosphorous: float = Field(..., example=20)


class YieldInput(BaseModel):
    crop: str = Field(..., example="Rice")
    season: str = Field(..., example="Kharif")
    state: str = Field(..., example="Punjab")
    area_hectares: float = Field(..., example=10.0)
    rainfall_mm: float = Field(..., example=1200)
    temperature: float = Field(..., example=27)
    humidity: float = Field(..., example=60)
    nitrogen: float = Field(..., example=60)
    phosphorous: float = Field(..., example=40)
    potassium: float = Field(..., example=40)
    pesticide_use: float = Field(..., example=10)


class DiseaseInput(BaseModel):
    crop: str = Field(..., example="Rice")
    leaf_spots_severity: float = Field(..., example=2.0)
    yellowing_severity: float = Field(..., example=2.0)
    wilting_severity: float = Field(..., example=1.0)
    leaf_temperature: float = Field(..., example=25)
    humidity: float = Field(..., example=55)


# ---- Routes ----
@app.get("/")
def root():
    return {
        "message": "AI Agriculture Assistant API is running.",
        "modules": ["/crop-recommend", "/fertilizer-recommend", "/predict-yield", "/predict-disease"],
        "docs": "/docs"
    }


@app.post("/crop-recommend")
def crop_recommend(data: CropRecInput):
    input_df = pd.DataFrame([{
        "Nitrogen": data.nitrogen, "Phosphorous": data.phosphorous, "Potassium": data.potassium,
        "Temperature": data.temperature, "Humidity": data.humidity, "pH": data.ph,
        "Rainfall": data.rainfall
    }])[crop_feature_cols]
    pred = crop_model.predict(input_df)[0]
    crop = crop_crop_encoder.inverse_transform([pred])[0]
    return {"recommended_crop": crop, "input_received": data.dict()}


@app.post("/fertilizer-recommend")
def fertilizer_recommend(data: FertilizerInput):
    input_df = pd.DataFrame([{
        "Temperature": data.temperature, "Humidity": data.humidity, "Moisture": data.moisture,
        "Soil_Type_enc": fert_soil_encoder.transform([data.soil_type])[0],
        "Crop_Type_enc": fert_crop_encoder.transform([data.crop_type])[0],
        "Nitrogen": data.nitrogen, "Potassium": data.potassium, "Phosphorous": data.phosphorous
    }])[fert_feature_cols]
    pred = fert_model.predict(input_df)[0]
    fertilizer = fert_fert_encoder.inverse_transform([pred])[0]
    return {"recommended_fertilizer": fertilizer, "input_received": data.dict()}


@app.post("/predict-yield")
def predict_yield(data: YieldInput):
    input_df = pd.DataFrame([{
        "Crop_enc": yield_crop_encoder.transform([data.crop])[0],
        "Season_enc": yield_season_encoder.transform([data.season])[0],
        "State_enc": yield_state_encoder.transform([data.state])[0],
        "Area_Hectares": data.area_hectares, "Rainfall_mm": data.rainfall_mm,
        "Temperature": data.temperature, "Humidity": data.humidity,
        "Nitrogen": data.nitrogen, "Phosphorous": data.phosphorous,
        "Potassium": data.potassium, "Pesticide_Use": data.pesticide_use
    }])[yield_feature_cols]
    pred = float(yield_model.predict(input_df)[0])
    return {
        "predicted_yield_tonnes_per_hectare": round(pred, 2),
        "estimated_total_production_tonnes": round(pred * data.area_hectares, 2),
        "input_received": data.dict()
    }


@app.post("/predict-disease")
def predict_disease(data: DiseaseInput):
    input_df = pd.DataFrame([{
        "Crop_enc": disease_crop_encoder.transform([data.crop])[0],
        "Leaf_Spots_Severity": data.leaf_spots_severity,
        "Yellowing_Severity": data.yellowing_severity,
        "Wilting_Severity": data.wilting_severity,
        "Leaf_Temperature": data.leaf_temperature,
        "Humidity": data.humidity
    }])[disease_feature_cols]
    pred = disease_model.predict(input_df)[0]
    disease = disease_disease_encoder.inverse_transform([pred])[0]
    return {"diagnosis": disease, "input_received": data.dict()}
