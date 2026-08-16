# 🌿 AlgoHub_Task8_AIAgricultureAssistant

**AlgoHub Software House — Machine Learning Internship Program**
**Week 8: AI Agriculture Assistant (Capstone)** (Advanced)

## 📌 Objective
Combine multiple ML models into one intelligent, end-to-end system covering:
1. **Crop Recommendation**
2. **Fertilizer Recommendation**
3. **Crop Yield Prediction**
4. **Disease Prediction**

This capstone integrates the pipelines from Weeks 5–7 with a new Disease
Prediction module into a single unified dashboard and API.

## 🗂️ Project Structure
```
AlgoHub_Task8_AIAgricultureAssistant/
├── data/
│   ├── generate_datasets.py          # Builds all 4 domain-accurate datasets
│   ├── crop_recommendation.csv
│   ├── fertilizer_recommendation.csv
│   ├── crop_yield.csv
│   └── disease_prediction.csv
├── models/
│   ├── train_all_models.py           # Trains all 4 modules end-to-end
│   ├── crop_rec/                     # Crop recommendation model + encoders
│   ├── fertilizer/                   # Fertilizer recommendation model + encoders
│   ├── yield/                        # Crop yield regression model + encoders
│   └── disease/                      # Disease prediction model + encoders
├── app/
│   └── streamlit_app.py              # Unified 4-tab Streamlit dashboard
├── api/
│   └── main.py                       # FastAPI backend (4 endpoints)
├── screenshots/                      # Add your demo screenshots here
├── requirements.txt
└── README.md
```

## ⚙️ Installation Guide

```bash
# 1. Clone the repository
git clone <your-repo-url>
cd AlgoHub_Task8_AIAgricultureAssistant

# 2. Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

## 📊 Dataset Information
All 4 datasets are independently generated using domain-accurate agricultural
value ranges (per internship policy — no external dataset requested):

| Dataset | Rows | Description |
|---|---|---|
| `crop_recommendation.csv` | 2,500 | N-P-K, temperature, humidity, pH, rainfall → best crop |
| `fertilizer_recommendation.csv` | 2,000 | Soil/crop conditions → best fertilizer |
| `crop_yield.csv` | 2,500 | Weather + soil + crop → yield (tonnes/hectare) |
| `disease_prediction.csv` | 2,100 | Leaf symptom severities → disease diagnosis |

Regenerate all datasets:
```bash
cd data
python generate_datasets.py
```

## 🧠 Model Training & Results

| Module | Models Compared | Best Model | Score |
|---|---|---|---|
| Crop Recommendation | RF, XGBoost | Random Forest | 93.4% Accuracy |
| Fertilizer Recommendation | RF, KNN, XGBoost | XGBoost | 100% Accuracy |
| Crop Yield Prediction | RF, XGBoost, LightGBM | LightGBM | R² = 0.83 |
| Disease Prediction | RF, XGBoost | Random Forest | 94.8% Accuracy |

Retrain all modules:
```bash
cd models
python train_all_models.py
```

## 🚀 Running the App

### Streamlit Dashboard (all 4 modules in tabs)
```bash
cd app
streamlit run streamlit_app.py
```
App opens at: `http://localhost:8501`

### FastAPI Backend (4 REST endpoints)
```bash
cd api
uvicorn main:app --reload
```
API docs available at: `http://127.0.0.1:8000/docs`

**Endpoints:**
| Endpoint | Purpose |
|---|---|
| `POST /crop-recommend` | Recommend best crop from soil/climate data |
| `POST /fertilizer-recommend` | Recommend fertilizer from soil/crop data |
| `POST /predict-yield` | Predict crop yield (tonnes/hectare) |
| `POST /predict-disease` | Diagnose plant disease from symptoms |

**Sample request (`/predict-disease`):**
```json
{
  "crop": "Rice",
  "leaf_spots_severity": 8,
  "yellowing_severity": 6,
  "wilting_severity": 2,
  "leaf_temperature": 28,
  "humidity": 75
}
```
**Sample response:**
```json
{ "diagnosis": "Rust", "input_received": { ... } }
```

## 📈 Results & Screenshots
_Add your Streamlit dashboard screenshots (all 4 tabs) and API docs screenshot here before submission._

## 🖥️ Deployment (Streamlit Community Cloud — free & live URL)
1. Push this folder to a **public GitHub repository**.
2. Go to https://share.streamlit.io and sign in with GitHub.
3. Click **"New app"** → select your repo, branch `main`, and set the file path to:
   `app/streamlit_app.py`
4. Click **Deploy**. You'll get a live public URL like:
   `https://<your-app-name>.streamlit.app`
5. Add this live URL to your GitHub README and LinkedIn post.

## 🎥 Submission Checklist
- [ ] Source code (this repo)
- [ ] GitHub repo with README, dataset info, screenshots
- [ ] ZIP file: `AlgoHub_Task8_AIAgricultureAssistant.zip`
- [ ] Demo video (5–10 min): overview of all 4 modules + live demo
- [ ] LinkedIn post tagging AlgoHub Software House
- [ ] Live Streamlit URL

## 🛠️ Tech Stack
Python · Pandas · NumPy · Scikit-Learn · XGBoost · LightGBM · Streamlit · FastAPI

---
*Built for AlgoHub Software House ML Internship Program — Capstone Project.*
