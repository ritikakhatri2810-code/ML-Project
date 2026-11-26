# RainCast AI — Future Multi-Day ML Research Extension

> **Scope & Status**: This document specifies the research methodology and architecture for extending RainCast AI from **next-day (`t + 1`) ERA5-trained ML inference** to a true **multi-day (`t + 1 .. t + 16`) ML post-processing / bias-correction system**. No new multi-day model is trained or deployed in the current release; existing saved XGBoost artifacts (`ml/models/rain_classifier.json` and `ml/models/rainfall_regressor.json`) remain unchanged.

---

## 1. Why the Existing ERA5 Models Cannot Independently Predict Days 2–16

The production XGBoost models were trained on historical Open-Meteo **ERA5 reanalysis observations** (`2010–2025`) with a strictly causal formulation:

- Given observed daily weather up to date $t$ (lag-1, lag-3, lag-7, 7-day & 14-day rolling statistics, calendar cyclical features, and city encoding across 69 features), the classifier and regressor predict **next-day** ($t + 1$) rainfall occurrence (`precipitation_sum > 0.1 mm`) and total precipitation (`mm`).
- For dates beyond $t + 1$ ($t + 2 \dots t + 16$), **actual atmospheric observations for $t + 1 \dots t + k - 1$ do not exist at inference time**.
- Feeding multi-day NWP forecast values autoregressively back into lag features designed for ERA5 observations introduces **covariate shift**, **compounding forecast error**, and **lead-time bias**, which invalidates the existing `0.872` accuracy / `0.9425` ROC-AUC evaluation metrics.

Therefore, multi-day (`+2 .. +16` days) precipitation displayed in the UI currently comes directly from the **Open-Meteo Weather Forecast API** and is explicitly labeled as an external meteorological provider forecast rather than an XGBoost output.

---

## 2. Target Architecture for a True Multi-Day ML Model

To train a statistically valid multi-day ML model (e.g., Model Output Statistics / NWP bias correction + probabilistic calibration), training features must replicate **exact information available at forecast issue time** $t_{\text{issue}}$ for each lead time $k \in \{1, \dots, 16\}$.

### 2.1 Required Open-Meteo Data Sources

| API Endpoint | Purpose in Research Pipeline | Key Parameters / Variables |
|---|---|---|
| **Open-Meteo Historical Forecast API** (`https://historical-forecast-api.open-meteo.com/v1/forecast`) | Provides archived operational NWP forecasts over past years without future reanalysis leakage. | `latitude`, `longitude`, `start_date`, `end_date`, daily forecast variables, `models` |
| **Open-Meteo Previous Runs API** (`https://previous-runs-api.open-meteo.com/v1/forecast`) | Exposes archived forecast runs indexed by lead day using variable suffixes (e.g., `_previous_day1`, `_previous_day2`, ..., `_previous_day7`), allowing extraction of what the NWP model predicted $k$ days before target date $T$. | `precipitation_sum`, `precipitation_sum_previous_day1..7`, `temperature_2m_max_previous_day1..7`, `wind_speed_10m_max_previous_day1..7`, etc. |
| **Open-Meteo Single Runs API** (`run=YYYY-MM-DDTHH:MM` on historical forecast endpoints) | Reconstructs exact single model initialization cycles (`00Z`, `06Z`, `12Z`, `18Z`) when exact forecast trajectory consistency across leads $1 \dots 16$ from a fixed `issue_time` is required. | Fixed `run` timestamp + full daily/hourly trajectory across horizon $k = 1 \dots 16$ |
| **Open-Meteo Historical Weather / ERA5 Archive** (`https://archive-api.open-meteo.com/v1/archive`) | Ground-truth verification labels paired against archived forecasts. | Observed `precipitation_sum(T)` and antecedent observed ERA5 anomalies up to $t_{\text{issue}}$ |

---

## 3. Target Alignment & Anti-Leakage Contract

Every training sample must be uniquely keyed by:

```text
(city, issue_time, lead_day)  ->  target_date = date(issue_time) + timedelta(days=lead_day)
```

### Strict Anti-Leakage Rules
1. **Antecedent observations only up to `issue_time`**: Any ERA5 or station lag features (`lag_1`, `roll7_sum`, etc.) must use `obs_date <= date(issue_time)` only. Never include observed ERA5 variables for `obs_date > date(issue_time)`.
2. **Archived NWP covariates only from `issue_time` (or earlier runs)**: Features for `target_date` may include NWP forecast outputs (predicted rain, CAPE/convective indicators, humidity, pressure tendency, 2m temperature, 10m wind, and cross-run forecast trend `forecast_at_issue - forecast_24h_earlier`) that were **actually issued at or before `issue_time`**.
3. **Explicit lead-day encoding**: `lead_day` ($k \in [1, 16]$) must be an explicit feature (or separate lead-horizon / grouped GBDT models for short-range `1–3d`, medium-range `4–7d`, and extended-range `8–16d`).
4. **No future target leakage in scaling/thresholding**: Missing-value imputation, isotonic/Platt calibration, and decision thresholds per lead bucket must be fitted strictly inside chronological training/validation folds.

---

## 4. Recommended Evaluation Protocol

1. **Chronological Walk-Forward / Expanding Window Split**:
   - Train on earlier archived forecast years (e.g., `2022–2024`), validate on `2025 H1`, test out-of-time on `2025 H2–2026`.
2. **Lead-Time-Stratified Metrics (Mandatory)**:
   - Never report a single pooled score across days 1–16; instead report metrics per lead day $k \in \{1, 2, 3, 5, 7, 10, 14, 16\}$:
     - Classification: **ROC-AUC**, **PR-AUC**, **Brier Score**, **Reliability / Calibration Curve**, **F1**
     - Regression / Probabilistic QPF: **MAE**, **RMSE**, **CRPS / Pinball Quantile Loss** (P10, P50, P90)
3. **Mandatory NWP Skill Score Baseline**:
   - Compare every ML model directly against the raw uncalibrated Open-Meteo NWP forecast (`Brier Skill Score` and `MAE Skill Score` relative to raw NWP `precipitation_sum` and `precipitation_probability_max`). A multi-day ML post-processor is only deployable for lead $k$ if it beats both raw NWP and climatology on out-of-sample tests.
