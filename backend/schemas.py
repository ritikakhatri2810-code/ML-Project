"""Pydantic request and response schemas for RainCast AI."""

from __future__ import annotations

from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """API health, loaded model status, and dataset availability."""

    status: Literal["ok", "degraded"]
    service: str
    version: str
    models_loaded: bool
    classifier_loaded: bool
    regressor_loaded: bool
    feature_count: int
    decision_threshold: float
    available_cities_count: int
    trained_cities_count: int
    timestamp: str


class LocationItem(BaseModel):
    """City metadata and historical ERA5 Parquet availability."""

    name: str
    latitude: float
    longitude: float
    region: str
    has_parquet_data: bool
    is_trained_city: bool
    rows: int | None = None
    min_date: str | None = None
    max_date: str | None = None
    min_as_of_date: str | None = None
    max_as_of_date: str | None = None


class LocationsResponse(BaseModel):
    """Supported locations and Parquet availability summary."""

    available_count: int
    trained_count: int
    total_supported_count: int
    locations: list[LocationItem]


class HistoricalPredictionRequest(BaseModel):
    """Request body for historical backtest prediction."""

    city: str = Field(..., min_length=1, description="City name from /api/locations.")
    as_of_date: date = Field(
        ...,
        description="Historical observation date (YYYY-MM-DD); predicts next day (as_of_date + 1).",
    )


class ObservedWeatherSnapshot(BaseModel):
    """Actual ERA5 weather conditions recorded on as_of_date."""

    temperature_2m_mean: float
    temperature_2m_max: float
    temperature_2m_min: float
    relative_humidity_2m_mean: float
    dew_point_2m_mean: float
    precipitation_sum: float
    cloud_cover_mean: float
    wind_speed_10m_max: float
    wind_speed_10m_mean: float
    pressure_msl_mean: float


class ModelInfoSummary(BaseModel):
    """Metadata describing the loaded XGBoost models used for inference."""

    classifier_model: str
    regressor_model: str
    decision_threshold: float
    rain_threshold_mm: float
    feature_count: int
    city_in_training_set: bool
    trained_at_utc: str | None = None


class HistoricalPredictionResponse(BaseModel):
    """Historical next-day rainfall prediction from saved XGBoost models."""

    city: str
    latitude: float
    longitude: float
    region: str
    as_of_date: date
    prediction_date: date
    rain_probability: float = Field(..., ge=0.0, le=1.0)
    rain_probability_pct: float = Field(..., ge=0.0, le=100.0)
    will_rain: bool
    classification_label: Literal["Rain", "No Rain"]
    predicted_rainfall_mm: float = Field(..., ge=0.0)
    intensity_category: Literal["No Rain", "Light", "Moderate", "Heavy", "Very Heavy"]
    actual_next_day_rainfall_mm: float | None = None
    actual_rain_tomorrow: bool | None = None
    observed_as_of_weather: ObservedWeatherSnapshot
    model_info: ModelInfoSummary
    is_historical_demonstration: bool = True
    data_source: str = "ECMWF ERA5 Historical Archive (2010-2025)"
    notice: str


class FeatureImportanceEntry(BaseModel):
    """Feature importance extracted directly from saved XGBoost models."""

    feature: str
    classifier_importance: float
    regressor_importance: float
    mean_importance: float


class ModelsOverviewResponse(BaseModel):
    """High-level summary of loaded XGBoost models and training configuration."""

    models_loaded: bool
    classifier: dict[str, Any]
    regressor: dict[str, Any]
    feature_count: int
    decision_threshold: float
    rain_threshold_mm: float
    training_period: str
    trained_cities: list[str]
    supported_prediction_mode: str
    trained_at_utc: str | None = None
    timings_seconds: dict[str, float]
    peak_memory_mb: float | None = None


class FeatureSchemaEntry(BaseModel):
    """Single feature definition with category, description, and model importances."""

    index: int
    name: str
    category: str
    description: str
    dtype: str
    classifier_importance: float
    regressor_importance: float
    mean_importance: float


class FeaturesSchemaResponse(BaseModel):
    """Full 69-feature schema and descriptions."""

    feature_count: int
    dtype: str
    classification_target: str
    regression_target: str
    city_encoding: dict[str, int]
    features: list[FeatureSchemaEntry]


class ModelsMetricsResponse(BaseModel):
    """Saved evaluation reports, model config, metadata, and feature importances."""

    models_loaded: bool
    classification_report: dict[str, Any]
    regression_report: dict[str, Any]
    training_metadata: dict[str, Any]
    training_config: dict[str, Any]
    feature_schema: dict[str, Any]
    feature_importance: list[FeatureImportanceEntry]
    available_plots: list[str]
    audit_note: str


class ActualVsPredictedPoint(BaseModel):
    """Single real test-set sample comparing actual vs XGBoostRegressor predicted rainfall."""

    city: str
    target_date: str
    actual_mm: float
    predicted_mm: float


class ActualVsPredictedResponse(BaseModel):
    """Sampled real held-out test set points from the saved XGBoostRegressor."""

    split: str
    total_test_samples: int
    returned_samples: int
    points: list[ActualVsPredictedPoint]


class ForecastDayItem(BaseModel):
    """Single day from Open-Meteo Weather Forecast API (provider data)."""

    date: date
    precipitation_sum: float | None = None
    precipitation_probability_max: int | None = None
    temperature_2m_max: float | None = None
    temperature_2m_min: float | None = None
    temperature_2m_mean: float | None = None
    wind_speed_10m_max: float | None = None
    relative_humidity_2m_mean: float | None = None
    weather_code: int | None = None
    weather_condition: str


class ForecastResponse(BaseModel):
    """Extended multi-day weather forecast from Open-Meteo (up to 16 days)."""

    city: str
    latitude: float
    longitude: float
    region: str
    timezone: str
    provider: str = "Open-Meteo Weather Forecast API"
    prediction_source: str = "Open-Meteo Weather Forecast (Provider)"
    is_ml_prediction: bool = False
    fetched_at_utc: str
    cached: bool = False
    forecast_days: int
    start_date: date
    end_date: date
    days: list[ForecastDayItem]
    disclaimer: str


class ForecastDailyResponse(BaseModel):
    """Filtered or full daily entries from Open-Meteo Forecast API."""

    city: str
    provider: str = "Open-Meteo Weather Forecast API"
    prediction_source: str = "Open-Meteo Weather Forecast (Provider)"
    is_ml_prediction: bool = False
    fetched_at_utc: str
    cached: bool = False
    start_date: date
    end_date: date
    days: list[ForecastDayItem]


class LiveMLPredictionRequest(BaseModel):
    """Request body for live next-day RainCast AI XGBoost prediction."""

    city: str = Field(..., min_length=1, description="Supported city name from /api/locations.")
    target_date: date | None = Field(
        default=None,
        description="Optional target date; must match next-day (as_of_date + 1) for XGBoost inference.",
    )


class LiveMLPredictionResponse(BaseModel):
    """Next-day rainfall prediction generated by saved RainCast AI XGBoost models."""

    city: str
    latitude: float
    longitude: float
    region: str
    as_of_date: date
    prediction_date: date
    rain_probability: float = Field(..., ge=0.0, le=1.0)
    rain_probability_pct: float = Field(..., ge=0.0, le=100.0)
    will_rain: bool
    classification_label: Literal["Rain", "No Rain"]
    predicted_rainfall_mm: float = Field(..., ge=0.0)
    intensity_category: Literal["No Rain", "Light", "Moderate", "Heavy", "Very Heavy"]
    observed_as_of_weather: ObservedWeatherSnapshot
    model_info: ModelInfoSummary
    prediction_source: str = "RainCast AI XGBoost Next-Day Models"
    is_ml_prediction: bool = True
    observation_source: str
    compatibility_notice: str
    horizon_limitation: str
    fetched_at_utc: str


class DatasetCityCoverage(BaseModel):
    """Verified per-city Parquet coverage entry."""

    city: str
    region: str
    latitude: float
    longitude: float
    rows: int
    min_date: str
    max_date: str
    is_trained_city: bool


class DatasetInfoResponse(BaseModel):
    """Verified dataset overview, quality summary, and city coverage."""

    data_source: str
    historical_period: str
    trained_cities_count: int
    trained_cities: list[str]
    trained_records_count: int
    available_parquet_cities_count: int
    available_parquet_records_count: int
    latest_available_observation_date: str | None
    verified_missing_values: int
    verified_duplicate_records: int
    split_counts: dict[str, int]
    weather_variables: list[str]
    cities: list[DatasetCityCoverage]


class HistoricalObservationRecord(BaseModel):
    """Single daily ERA5 historical observation row."""

    date: str
    temperature_2m_mean: float
    temperature_2m_max: float
    temperature_2m_min: float
    relative_humidity_2m_mean: float
    dew_point_2m_mean: float
    precipitation_sum: float
    rain_sum: float
    precipitation_hours: float
    cloud_cover_mean: float
    wind_speed_10m_max: float
    wind_speed_10m_mean: float
    wind_direction_10m_dominant: float
    pressure_msl_mean: float
    weather_code: int | None = None


class HistorySummary(BaseModel):
    """Aggregated summary over the returned historical slice."""

    record_count: int
    total_precipitation_mm: float
    rainy_days_count: int
    max_daily_precipitation_mm: float
    mean_temperature_c: float
    mean_humidity_pct: float


class HistoricalObservationsResponse(BaseModel):
    """Real historical ERA5 observations for a city and date window."""

    city: str
    region: str
    latitude: float
    longitude: float
    start_date: str
    end_date: str
    data_source: str = "ECMWF ERA5 Historical Archive"
    summary: HistorySummary
    records: list[HistoricalObservationRecord]
