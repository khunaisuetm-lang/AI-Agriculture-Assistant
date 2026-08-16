"""
generate_datasets.py
---------------------
Generates domain-accurate synthetic datasets for all 4 modules of the
AI Agriculture Assistant capstone:
  1. Crop Recommendation      -> data/crop_recommendation.csv
  2. Fertilizer Recommendation-> data/fertilizer_recommendation.csv
  3. Crop Yield Prediction    -> data/crop_yield.csv
  4. Disease Prediction       -> data/disease_prediction.csv

No external dataset is downloaded, per internship policy — all data is built
from realistic agricultural value ranges and rule-based / formula-based
labels so every module trains a genuinely learnable model.
"""

import numpy as np
import pandas as pd

np.random.seed(42)

# ---------------------------------------------------------------------
# 1. CROP RECOMMENDATION  (N, P, K, temperature, humidity, ph, rainfall)
# ---------------------------------------------------------------------
CROPS = ["Rice", "Maize", "Wheat", "Cotton", "Sugarcane", "Millets",
         "Barley", "Soybean", "Groundnut", "Pulses"]

CROP_PROFILE = {
    "Rice":      dict(N=(80, 120), P=(35, 60), K=(35, 55), temp=(22, 32), hum=(70, 90), ph=(5.5, 7.0), rain=(1500, 2500)),
    "Maize":     dict(N=(60, 100), P=(30, 55), K=(20, 40), temp=(18, 30), hum=(50, 70), ph=(5.5, 7.5), rain=(600, 1100)),
    "Wheat":     dict(N=(50, 90),  P=(25, 45), K=(20, 40), temp=(10, 25), hum=(40, 60), ph=(6.0, 7.5), rain=(400, 900)),
    "Cotton":    dict(N=(40, 80),  P=(20, 40), K=(20, 40), temp=(22, 35), hum=(40, 65), ph=(6.0, 8.0), rain=(600, 1200)),
    "Sugarcane": dict(N=(100, 150),P=(40, 70), K=(40, 70), temp=(24, 35), hum=(65, 85), ph=(6.0, 7.5), rain=(1200, 2000)),
    "Millets":   dict(N=(20, 50),  P=(15, 30), K=(15, 30), temp=(25, 38), hum=(30, 50), ph=(5.5, 7.5), rain=(300, 700)),
    "Barley":    dict(N=(40, 70),  P=(20, 35), K=(15, 30), temp=(10, 22), hum=(35, 55), ph=(6.0, 7.8), rain=(300, 700)),
    "Soybean":   dict(N=(30, 60),  P=(30, 50), K=(30, 50), temp=(20, 30), hum=(55, 75), ph=(6.0, 7.0), rain=(600, 1100)),
    "Groundnut": dict(N=(20, 45),  P=(30, 55), K=(30, 55), temp=(24, 33), hum=(45, 65), ph=(6.0, 7.0), rain=(500, 1000)),
    "Pulses":    dict(N=(15, 40),  P=(25, 45), K=(15, 35), temp=(18, 30), hum=(35, 60), ph=(6.0, 7.5), rain=(350, 750)),
}


def gen_crop_recommendation(n_per_crop=250):
    rows = []
    for crop, profile in CROP_PROFILE.items():
        for _ in range(n_per_crop):
            n = np.random.uniform(*profile["N"])
            p = np.random.uniform(*profile["P"])
            k = np.random.uniform(*profile["K"])
            temp = np.random.uniform(*profile["temp"])
            hum = np.random.uniform(*profile["hum"])
            ph = np.random.uniform(*profile["ph"])
            rain = np.random.uniform(*profile["rain"])
            rows.append([n, p, k, temp, hum, ph, rain, crop])
    df = pd.DataFrame(rows, columns=[
        "Nitrogen", "Phosphorous", "Potassium", "Temperature",
        "Humidity", "pH", "Rainfall", "Crop"
    ])
    return df.sample(frac=1, random_state=42).reset_index(drop=True)


# ---------------------------------------------------------------------
# 2. FERTILIZER RECOMMENDATION
# ---------------------------------------------------------------------
SOIL_TYPES = ["Sandy", "Loamy", "Black", "Red", "Clayey"]


def pick_fertilizer(n, p, k, moisture):
    if n > 30 and p < 15:
        return "Urea"
    if p > 30 and k < 15:
        return "DAP"
    if k > 25 and n < 15:
        return "10-26-26"
    if n > 20 and p > 20 and k > 20:
        return "17-17-17"
    if moisture > 55 and n > 15:
        return "28-28"
    if p > 20 and k > 15:
        return "14-35-14"
    return "20-20"


def gen_fertilizer(n_rows=2000):
    rows = []
    for _ in range(n_rows):
        temperature = np.random.randint(20, 45)
        humidity = np.random.randint(30, 90)
        moisture = np.random.randint(20, 70)
        soil = np.random.choice(SOIL_TYPES)
        crop = np.random.choice(CROPS)
        nitrogen = np.random.randint(0, 45)
        potassium = np.random.randint(0, 45)
        phosphorous = np.random.randint(0, 45)
        fertilizer = pick_fertilizer(nitrogen, phosphorous, potassium, moisture)
        rows.append([temperature, humidity, moisture, soil, crop,
                     nitrogen, potassium, phosphorous, fertilizer])
    return pd.DataFrame(rows, columns=[
        "Temperature", "Humidity", "Moisture", "Soil_Type", "Crop_Type",
        "Nitrogen", "Potassium", "Phosphorous", "Fertilizer_Name"
    ])


# ---------------------------------------------------------------------
# 3. CROP YIELD PREDICTION
# ---------------------------------------------------------------------
SEASONS = ["Kharif", "Rabi", "Summer", "Whole Year"]
STATES = ["Punjab", "Sindh", "KPK", "Balochistan"]


def gen_yield(n_rows=2500):
    rows = []
    for _ in range(n_rows):
        crop = np.random.choice(CROPS)
        season = np.random.choice(SEASONS)
        state = np.random.choice(STATES)
        area = np.round(np.random.uniform(1, 50), 2)
        rainfall = np.random.uniform(300, 2500)
        temperature = np.random.uniform(15, 40)
        humidity = np.random.uniform(30, 90)
        nitrogen = np.random.uniform(10, 120)
        phosphorous = np.random.uniform(5, 80)
        potassium = np.random.uniform(5, 80)
        pesticide = np.random.uniform(0.5, 20)

        base_yield = (
            0.015 * rainfall + 0.08 * nitrogen + 0.05 * phosphorous
            + 0.04 * potassium - 0.06 * abs(temperature - 27)
            + 0.02 * humidity - 0.3 * pesticide
        )
        crop_factor = {
            "Rice": 1.3, "Maize": 1.4, "Wheat": 1.0, "Cotton": 0.6,
            "Sugarcane": 3.5, "Millets": 0.8, "Barley": 0.9,
            "Soybean": 1.1, "Groundnut": 1.0, "Pulses": 0.7
        }[crop]
        yield_val = max(0.2, base_yield * crop_factor / 10 + np.random.normal(0, 1.2))

        rows.append([crop, season, state, area, rainfall, temperature, humidity,
                     nitrogen, phosphorous, potassium, pesticide, round(yield_val, 2)])
    return pd.DataFrame(rows, columns=[
        "Crop", "Season", "State", "Area_Hectares", "Rainfall_mm", "Temperature",
        "Humidity", "Nitrogen", "Phosphorous", "Potassium", "Pesticide_Use",
        "Yield_Tonnes_Per_Hectare"
    ])


# ---------------------------------------------------------------------
# 4. DISEASE PREDICTION  (symptom-based tabular classifier)
# ---------------------------------------------------------------------
DISEASES = ["Healthy", "Leaf Blight", "Powdery Mildew", "Rust",
            "Bacterial Wilt", "Leaf Spot", "Mosaic Virus"]

DISEASE_PROFILE = {
    "Healthy":         dict(spots=(0, 1), yellowing=(0, 1), wilting=(0, 1), leaf_temp=(20, 30), humidity=(40, 60)),
    "Leaf Blight":     dict(spots=(6, 10), yellowing=(4, 8), wilting=(2, 5), leaf_temp=(24, 34), humidity=(65, 90)),
    "Powdery Mildew":  dict(spots=(3, 6), yellowing=(2, 5), wilting=(0, 3), leaf_temp=(18, 28), humidity=(45, 65)),
    "Rust":            dict(spots=(5, 9), yellowing=(3, 7), wilting=(1, 4), leaf_temp=(20, 30), humidity=(55, 80)),
    "Bacterial Wilt":  dict(spots=(1, 4), yellowing=(3, 6), wilting=(6, 10), leaf_temp=(25, 36), humidity=(60, 85)),
    "Leaf Spot":       dict(spots=(7, 10), yellowing=(2, 5), wilting=(0, 3), leaf_temp=(20, 30), humidity=(55, 75)),
    "Mosaic Virus":    dict(spots=(2, 5), yellowing=(6, 10), wilting=(2, 5), leaf_temp=(20, 32), humidity=(40, 70)),
}


def gen_disease(n_per_class=300):
    rows = []
    for disease, profile in DISEASE_PROFILE.items():
        for _ in range(n_per_class):
            crop = np.random.choice(CROPS)
            spots = np.random.uniform(*profile["spots"])
            yellowing = np.random.uniform(*profile["yellowing"])
            wilting = np.random.uniform(*profile["wilting"])
            leaf_temp = np.random.uniform(*profile["leaf_temp"])
            humidity = np.random.uniform(*profile["humidity"])
            rows.append([crop, round(spots, 1), round(yellowing, 1),
                         round(wilting, 1), round(leaf_temp, 1), round(humidity, 1), disease])
    df = pd.DataFrame(rows, columns=[
        "Crop", "Leaf_Spots_Severity", "Yellowing_Severity", "Wilting_Severity",
        "Leaf_Temperature", "Humidity", "Disease"
    ])
    return df.sample(frac=1, random_state=42).reset_index(drop=True)


if __name__ == "__main__":
    gen_crop_recommendation().to_csv("crop_recommendation.csv", index=False)
    gen_fertilizer().to_csv("fertilizer_recommendation.csv", index=False)
    gen_yield().to_csv("crop_yield.csv", index=False)
    gen_disease().to_csv("disease_prediction.csv", index=False)
    print("All 4 datasets generated successfully:")
    print(" - crop_recommendation.csv")
    print(" - fertilizer_recommendation.csv")
    print(" - crop_yield.csv")
    print(" - disease_prediction.csv")
