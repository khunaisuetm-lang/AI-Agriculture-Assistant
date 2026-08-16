"""
train_all_models.py
--------------------
Trains all 4 modules of the AI Agriculture Assistant capstone:
  1. Crop Recommendation      (classification: RF, XGBoost)
  2. Fertilizer Recommendation(classification: RF, KNN, XGBoost)
  3. Crop Yield Prediction    (regression: RF, XGBoost, LightGBM)
  4. Disease Prediction       (classification: RF, XGBoost)

Each module's best model + encoders are saved into its own subfolder under
models/ so the Streamlit dashboard and FastAPI backend can load them
independently.
"""

import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, mean_squared_error, mean_absolute_error, r2_score
from xgboost import XGBClassifier, XGBRegressor
from lightgbm import LGBMRegressor

DATA_DIR = "../data"


# ---------------------------------------------------------------------
# 1. CROP RECOMMENDATION
# ---------------------------------------------------------------------
def train_crop_recommendation():
    print("\n" + "=" * 60 + "\nMODULE 1: Crop Recommendation\n" + "=" * 60)
    df = pd.read_csv(f"{DATA_DIR}/crop_recommendation.csv")

    crop_encoder = LabelEncoder()
    df["Crop_enc"] = crop_encoder.fit_transform(df["Crop"])

    feature_cols = ["Nitrogen", "Phosphorous", "Potassium", "Temperature", "Humidity", "pH", "Rainfall"]
    X, y = df[feature_cols], df["Crop_enc"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    models = {
        "RandomForest": RandomForestClassifier(n_estimators=200, random_state=42),
        "XGBoost": XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1, eval_metric="mlogloss", random_state=42),
    }
    best_name, best_model, best_acc = None, None, -1
    for name, model in models.items():
        model.fit(X_train, y_train)
        acc = accuracy_score(y_test, model.predict(X_test))
        print(f"{name}: Accuracy = {acc:.4f}")
        if acc > best_acc:
            best_name, best_model, best_acc = name, model, acc

    print(f"Best: {best_name} ({best_acc:.4f})")
    joblib.dump(best_model, "crop_rec/best_model.pkl")
    joblib.dump(crop_encoder, "crop_rec/crop_encoder.pkl")
    joblib.dump(feature_cols, "crop_rec/feature_cols.pkl")
    joblib.dump(best_name, "crop_rec/best_model_name.pkl")


# ---------------------------------------------------------------------
# 2. FERTILIZER RECOMMENDATION
# ---------------------------------------------------------------------
def train_fertilizer():
    print("\n" + "=" * 60 + "\nMODULE 2: Fertilizer Recommendation\n" + "=" * 60)
    df = pd.read_csv(f"{DATA_DIR}/fertilizer_recommendation.csv")

    soil_encoder = LabelEncoder()
    crop_encoder = LabelEncoder()
    fert_encoder = LabelEncoder()
    df["Soil_Type_enc"] = soil_encoder.fit_transform(df["Soil_Type"])
    df["Crop_Type_enc"] = crop_encoder.fit_transform(df["Crop_Type"])
    df["Fertilizer_enc"] = fert_encoder.fit_transform(df["Fertilizer_Name"])

    feature_cols = ["Temperature", "Humidity", "Moisture", "Soil_Type_enc", "Crop_Type_enc",
                     "Nitrogen", "Potassium", "Phosphorous"]
    X, y = df[feature_cols], df["Fertilizer_enc"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    models = {
        "RandomForest": RandomForestClassifier(n_estimators=200, random_state=42),
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "XGBoost": XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1, eval_metric="mlogloss", random_state=42),
    }
    best_name, best_model, best_acc = None, None, -1
    for name, model in models.items():
        model.fit(X_train, y_train)
        acc = accuracy_score(y_test, model.predict(X_test))
        print(f"{name}: Accuracy = {acc:.4f}")
        if acc > best_acc:
            best_name, best_model, best_acc = name, model, acc

    print(f"Best: {best_name} ({best_acc:.4f})")
    joblib.dump(best_model, "fertilizer/best_model.pkl")
    joblib.dump(soil_encoder, "fertilizer/soil_encoder.pkl")
    joblib.dump(crop_encoder, "fertilizer/crop_encoder.pkl")
    joblib.dump(fert_encoder, "fertilizer/fert_encoder.pkl")
    joblib.dump(feature_cols, "fertilizer/feature_cols.pkl")
    joblib.dump(best_name, "fertilizer/best_model_name.pkl")


# ---------------------------------------------------------------------
# 3. CROP YIELD PREDICTION
# ---------------------------------------------------------------------
def train_yield():
    print("\n" + "=" * 60 + "\nMODULE 3: Crop Yield Prediction\n" + "=" * 60)
    df = pd.read_csv(f"{DATA_DIR}/crop_yield.csv")

    crop_encoder = LabelEncoder()
    season_encoder = LabelEncoder()
    state_encoder = LabelEncoder()
    df["Crop_enc"] = crop_encoder.fit_transform(df["Crop"])
    df["Season_enc"] = season_encoder.fit_transform(df["Season"])
    df["State_enc"] = state_encoder.fit_transform(df["State"])

    feature_cols = ["Crop_enc", "Season_enc", "State_enc", "Area_Hectares", "Rainfall_mm",
                     "Temperature", "Humidity", "Nitrogen", "Phosphorous", "Potassium", "Pesticide_Use"]
    X, y = df[feature_cols], df["Yield_Tonnes_Per_Hectare"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    models = {
        "RandomForestRegressor": RandomForestRegressor(n_estimators=300, random_state=42),
        "XGBoostRegressor": XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.05, random_state=42),
        "LightGBMRegressor": LGBMRegressor(n_estimators=300, max_depth=6, learning_rate=0.05, random_state=42, verbose=-1),
    }
    best_name, best_model, best_r2 = None, None, -1
    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        mae = mean_absolute_error(y_test, preds)
        r2 = r2_score(y_test, preds)
        print(f"{name}: RMSE={rmse:.4f} MAE={mae:.4f} R2={r2:.4f}")
        if r2 > best_r2:
            best_name, best_model, best_r2 = name, model, r2

    print(f"Best: {best_name} (R2={best_r2:.4f})")
    joblib.dump(best_model, "yield/best_model.pkl")
    joblib.dump(crop_encoder, "yield/crop_encoder.pkl")
    joblib.dump(season_encoder, "yield/season_encoder.pkl")
    joblib.dump(state_encoder, "yield/state_encoder.pkl")
    joblib.dump(feature_cols, "yield/feature_cols.pkl")
    joblib.dump(best_name, "yield/best_model_name.pkl")


# ---------------------------------------------------------------------
# 4. DISEASE PREDICTION
# ---------------------------------------------------------------------
def train_disease():
    print("\n" + "=" * 60 + "\nMODULE 4: Disease Prediction\n" + "=" * 60)
    df = pd.read_csv(f"{DATA_DIR}/disease_prediction.csv")

    crop_encoder = LabelEncoder()
    disease_encoder = LabelEncoder()
    df["Crop_enc"] = crop_encoder.fit_transform(df["Crop"])
    df["Disease_enc"] = disease_encoder.fit_transform(df["Disease"])

    feature_cols = ["Crop_enc", "Leaf_Spots_Severity", "Yellowing_Severity",
                     "Wilting_Severity", "Leaf_Temperature", "Humidity"]
    X, y = df[feature_cols], df["Disease_enc"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    models = {
        "RandomForest": RandomForestClassifier(n_estimators=200, random_state=42),
        "XGBoost": XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1, eval_metric="mlogloss", random_state=42),
    }
    best_name, best_model, best_acc = None, None, -1
    for name, model in models.items():
        model.fit(X_train, y_train)
        acc = accuracy_score(y_test, model.predict(X_test))
        print(f"{name}: Accuracy = {acc:.4f}")
        if acc > best_acc:
            best_name, best_model, best_acc = name, model, acc

    print(f"Best: {best_name} ({best_acc:.4f})")
    joblib.dump(best_model, "disease/best_model.pkl")
    joblib.dump(crop_encoder, "disease/crop_encoder.pkl")
    joblib.dump(disease_encoder, "disease/disease_encoder.pkl")
    joblib.dump(feature_cols, "disease/feature_cols.pkl")
    joblib.dump(best_name, "disease/best_model_name.pkl")


if __name__ == "__main__":
    train_crop_recommendation()
    train_fertilizer()
    train_yield()
    train_disease()
    print("\nAll 4 modules trained and saved successfully.")
