# RainCast AI — Intelligent Rainfall Prediction for India

RainCast AI is an end-to-end machine learning and meteorological intelligence application for **100 Indian cities**. It combines:
1. **Live Next-Day XGBoost ML Predictions (`t + 1`)** powered by the preserved ERA5-trained `XGBClassifier` + `XGBRegressor` on live recent 16-day Open-Meteo observations,
2. **Extended 16-Day Live Weather Forecasts (`2026+`)** directly from the Open-Meteo Weather Forecast API (`https://api.open-meteo.com/v1/forecast`, clearly labeled as external forecast outputs rather than XGBoost outputs), and
3. **Historical ERA5 Backtest & Evaluation (2010–2025)** across all archived city datasets.

> **Honest Dual-Source Design:** The saved XGBoost classifier and regressor only predict **next-day (`as_of_date + 1`)** rainfall occurrence and precipitation depth (`mm`) using 69 causal daily lag/rolling features. Extended multi-day (days 2–16) forecasts come directly from Open-Meteo and are never disguised as XGBoost predictions. See [`docs/FUTURE_MULTIDAY_ML_RESEARCH.md`](docs/FUTURE_MULTIDAY_ML_RESEARCH.md) for the future multi-day ML architecture.

---

## 1. Project Overview & Architecture

```text
Open-Meteo Historical Weather API (ERA5, 2010–2025)
  │
  ▼  ml/data_collection/collect_weather.py (concurrent, rate-limit-aware Parquet)
data/raw/india_weather_2010_2025.parquet/<City>.parquet
  │
  ▼  ml/training/dataset_validation.py (read-only snapshot & coverage checks)
  ▼  ml/features/feature_engineering.py (69 strictly causal features, shift(-1) targets)
  ▼  ml/training/train_models.py (XGBClassifier + XGBRegressor, CPU hist, n_jobs=2)
ml/models/ + reports/model_evaluation/
  │
  ▼  backend/ (FastAPI + Pydantic + PyArrow + XGBoost)
http://127.0.0.1:8000/api/*
  │
  ▼  frontend/ (React + Vite + TypeScript + Tailwind + Recharts + React Leaflet)
http://127.0.0.1:5173
```

---

## 2. Technology Stack

- **Data & ML**: Python `3.14`, Pandas, NumPy, PyArrow, XGBoost (`hist`), scikit-learn, Matplotlib
- **Backend API**: FastAPI, Uvicorn, Pydantic v2, HTTPX (testing)
- **Frontend**: React 18, TypeScript, Vite, Tailwind CSS, React Router, Axios, Recharts, Framer Motion, React Leaflet + OpenStreetMap/CARTO, Lucide React
- **Testing**: Pytest (backend, collector, ML pipeline) + Vitest / React Testing Library (frontend)

---

## 3. Machine Learning Pipeline & Dataset Details

- **Source**: Open-Meteo Historical Weather API (`https://archive-api.open-meteo.com/v1/archive`, `models=era5`, timezone `Asia/Kolkata`).
- **Trained Experiment Scope**: **9 Indian cities** (`Bengaluru`, `Chennai`, `Delhi`, `Hyderabad`, `Jaipur`, `Kolkata`, `Lucknow`, `Mumbai`, `Patna`), **52,596** daily records (`5,844` days/city across `2010-01-01` to `2025-12-31`), `0` missing values, `0` duplicates. *(100-city collection may still be running independently; newly completed cities remain supported as unseen cities with `city_code = -1` until retraining.)*
- **Feature Engineering (`69` causal features)**:
  - Observed as-of day weather (`16` base variables including latitude/longitude), diurnal `temp_range`, `dew_point_spread`, `pressure_diff_1d`, wind `sin`/`cos`
  - Rainfall lags (`1, 2, 3, 7, 14` days) and weather lags (`1, 3, 7` days for temperature, humidity, dew point, pressure, cloud cover, wind speed)
  - Strictly backward rolling statistics (`3, 7, 14` days, `center=False`)
  - Deterministic calendar `sin`/`cos` features for `target_date` (`t+1`)
  - Train-only `OrdinalEncoder` `city_code`
- **Chronological Split (by `target_date`)**:
  - **Train (`2010–2019`)**: `32,859` samples
  - **Validation (`2020–2021`)**: `6,579` samples
  - **Test (`2022–2025`)**: `13,149` samples

---

## 4. Model Evaluation Results (Held-Out Test Set: 2022–2025)

| Model | Key Metrics | Notes |
| --- | --- | --- |
| **XGBoost Classifier** (`rain_tomorrow > 0.1 mm`) | Accuracy `87.20%`, Precision `85.35%`, Recall `85.10%`, F1 `0.8522`, ROC-AUC `0.9425`, PR-AUC `0.9324`, Brier `0.0946` | Threshold `0.55` tuned on `2020–2021` validation split; `scale_pos_weight = 1.5218` |
| **XGBoost Regressor** (`next-day precipitation_sum`) | MAE `2.7936 mm`, RMSE `7.1718 mm`, R² `0.3557`, Rainy-day MAE `5.3272 mm` | Outperforms persistence (`MAE 2.8928 mm`, `RMSE 8.6987 mm`, `R² 0.0521`) |

### Data Audit Note (5,703 vs 6,154 Rainy Test Samples)
- `classification_metrics.json` reports **5,703** rainy test rows (`rain_tomorrow == 1`), whereas `regression_metrics.json` reports **6,154** `rainy_day_samples`.
- Root cause: `feature_engineering.py` evaluates `target_precip_mm > 0.1` in `float32`, where `np.float32(0.1) > np.float32(0.1)` is `False`. `evaluate_models.py` promotes `y_true` to `float64` (`0.10000000149011612 > 0.1` is `True`), classifying **451** exact `0.1 mm` test rows as rainy (`5,703 + 451 = 6,154`). Preserved without altering saved artifacts.

---

## 5. Setup & Running on Fedora (Existing `.venv`)

### Backend
Dependencies are already installed in `.venv/`. Start the FastAPI server from the project root:

```bash
cd ~/Desktop/RainCast-AI
.venv/bin/uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

### Frontend
Environment variable in `frontend/.env`:
```env
VITE_API_BASE_URL=http://127.0.0.1:8000
```

Install & start the Vite dev server (using Node.js in `~/.local/bin`):

```bash
export PATH="$HOME/.local/bin:$PATH"
cd ~/Desktop/RainCast-AI/frontend
npm install
npm run dev
```

Open `http://127.0.0.1:5173` (FastAPI Swagger docs at `http://127.0.0.1:8000/docs`).

---

## 6. API Endpoints

- `GET /api/health` — Backend status, loaded XGBoost models, feature count, threshold, city counts
- `GET /api/locations` — Supported cities, coordinates, regional grouping, and Parquet coverage bounds
- `GET /api/models` — Model metadata, hyperparameters, training period, and supported mode
- `GET /api/models/metrics` — Saved classification/regression reports, baselines, and feature importances
- `GET /api/models/features` — Real 69-feature schema with categories, descriptions, and importances
- `GET /api/models/actual-vs-predicted` — Sampled real test-set predictions from `XGBRegressor`
- `GET /api/models/plots/{plot_name}` — Saved `confusion_matrix`, `feature_importance`, `actual_vs_predicted` PNGs
- `GET /api/dataset` — ERA5 dataset metadata, verified quality info, and city-wise coverage
- `GET /api/history` — Actual archived ERA5 observations (`city`, `start_date`, `end_date`)
- `GET /api/forecast/{city}` — Live 16-day Open-Meteo weather forecast (`forecast_days=16`, `timezone=Asia/Kolkata`, `is_ml_prediction=false`, 15-min TTL cache)
- `GET /api/forecast/{city}/daily?target_date=YYYY-MM-DD` — Single-day forecast detail validated against Open-Meteo's returned 16-day horizon
- `POST /api/predict/live` — Next-day (`latest_observation_date + 1`) rainfall prediction using the saved XGBoost models on live recent 16-day Open-Meteo observations (`69` validated features; rejects multi-day ML requests)
- `POST /api/predict/historical` — Next-day historical backtest prediction for `{ city, as_of_date }` (`2010–2025` ERA5 Parquet)

---

## 7. Testing Commands

```bash
# Backend, collector, and ML pipeline tests
cd ~/Desktop/RainCast-AI
.venv/bin/python -m pytest -v tests/

# Frontend unit/component tests and production build
export PATH="$HOME/.local/bin:$PATH"
cd ~/Desktop/RainCast-AI/frontend
npm test
npm run build
```

---

## 8. Limitations & Future Multi-Day ML Research Extension

- **Next-Day ML Horizon Only**: Existing XGBoost models predict strictly `t + 1` (`as_of_date + 1`) using 69 causal daily lag/rolling features. Days `t + 2 .. t + 16` are sourced directly from Open-Meteo (`is_ml_prediction=false`) to prevent autoregressive covariate shift and look-ahead leakage.
- **9-City Trained Core**: Models were trained on 9 cities; unseen supported cities receive `city_code = -1` for next-day inference until retrained on the completed 100-city dataset.
- **Future Multi-Day ML Research Design**: [`docs/FUTURE_MULTIDAY_ML_RESEARCH.md`](docs/FUTURE_MULTIDAY_ML_RESEARCH.md) documents how to build a dedicated multi-day ML post-processor using the Open-Meteo **Historical Forecast API**, **Previous Runs API**, and **Single Runs API** aligned strictly by `(city, issue_time, lead_day)` against verified ERA5 targets.
