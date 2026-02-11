# NYC Taxi Demand Forecasting — End-to-End ML System

Predict **next-hour taxi pickups** by NYC TLC zone (PULocationID) using a production-style ML pipeline with time-aware evaluation and a live demo app.

------------------------------------------------------------------------

## Why this matters (business context)

Accurate short-term demand forecasts can support: - Driver positioning / dispatch decisions - Surge pricing and incentive timing - Staffing and operational planning - Managing peak-hour demand volatility

------------------------------------------------------------------------

## Data

**Source:** NYC TLC Yellow Taxi trip records (January 2023)\
**Aggregation:** hourly pickups per pickup zone (`PULocationID`)\
**Key pre-processing detail:** Missing hours are filled with **0 pickups** per zone to preserve temporal continuity (critical for correct lag features).

------------------------------------------------------------------------

## Problem setup

**Target:** `pickups_next_hour`\
**Granularity:** zone × hour (regression)

------------------------------------------------------------------------

## Feature engineering

Temporal features: - `lag_1` = pickups in previous hour\
- `lag_24` = pickups at the same hour the previous day\
- `rolling_mean_24` = average pickups over the prior 24 hours\
- `hour`, `day_of_week`, `is_weekend`

Spatial encoding: - One-hot encoding of `PULocationID`

------------------------------------------------------------------------

## Model comparison (time-aware cross-validation)

Evaluation uses **TimeSeriesSplit (5 folds)** (no shuffling).

| Model            |    MAE |    RMSE |
|------------------|-------:|--------:|
| Ridge (Baseline) | 5.8226 | 18.3864 |
| Random Forest    | 3.7807 | 13.2406 |

**Result:** Random Forest reduces **MAE by \~35%** and **RMSE by \~28%** vs the linear baseline, indicating strong nonlinear + seasonal structure in zone-level demand.

------------------------------------------------------------------------

## Interpretability + error analysis

Top feature importances (Random Forest): 1. `lag_24` (dominant: daily seasonality) 2. `lag_1` (short-term momentum) 3. `hour` 4. `rolling_mean_24` 5. `day_of_week`

Operational insight: - Highest average absolute error occurs around **5 PM (hour 17)**, with elevated error across **5–9 PM**, consistent with peak-demand volatility. - Lowest error occurs overnight (stable low-demand periods).

If available, include saved figures in `reports/figures/`: - `feature_importance.png` - `error_by_hour.png`

------------------------------------------------------------------------

## Repository structure

taxi-demand-forecasting/ app/ \# Streamlit demo data/ \# raw/ and processed/ (ignored by git) models/ \# saved model artifacts (joblib) reports/ \# metrics + figures src/taxi_demand/ \# training pipeline

------------------------------------------------------------------------

## How to run

### 1) Setup

bash python3 -m venv .venv source .venv/bin/activate pip install -r requirements.txt

### 2) Build Dataset

(monthly parquet -\> hourly demand) python src/taxi_demand/build_dataset.py

### 3) Train + evaluate python

src/taxi_demand/train.py

### Artifacts created:

models/random_forest_model.joblib

reports/metrics.json

### 4) Launch Streamlit

demo streamlit run app/streamlit_app.py Notes on the Streamlit demo The demo predicts next-hour pickups for a selected zone using the engineered feature schema. In a production deployment, lag features would be computed automatically from live streaming or hourly batch data.

### Run with Docker

bash docker build -t taxi-demand-app -f docker/Dockerfile .

docker run -p 8502:8501 taxi-demand-app

------------------------------------------------------------------------

## Future Improvements

- Hyperparameter tuning via RandomizedSearchCV
- Gradient Boosting / XGBoost comparison
- Multi-step forecasting
- SHAP feature importance analysis
- Deployment to cloud (Render / AWS / GCP)
::contentReference[oaicite:0]{index="0"}

## Demo

![Streamlit App Screenshot](reports/figures/demo_screenshot.png)

## Model Performance

| Model | MAE | RMSE |
|-------|------|------|
| Ridge (Baseline) | 5.82 | 18.39 |
| Random Forest | 3.78 | 13.24 |

Random Forest significantly improved forecasting accuracy over the linear baseline, largely driven by strong temporal features (lag_24 and lag_1).

## Technical Highlights

- TimeSeriesSplit cross-validation (no data leakage)
- Lag features (1-hour and 24-hour)
- Rolling 24-hour mean
- One-hot encoding for location
- Pipeline-based preprocessing
- Dockerized deployment
- Streamlit inference interface

