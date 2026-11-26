"""Trained XGBoost model loading, historical inference, and evaluation report service."""

from __future__ import annotations

from datetime import date, timedelta
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from xgboost import XGBClassifier, XGBRegressor

from backend.config import Settings, get_settings
from backend.schemas import (
    ActualVsPredictedPoint,
    ActualVsPredictedResponse,
    FeatureImportanceEntry,
    FeatureSchemaEntry,
    FeaturesSchemaResponse,
    HistoricalPredictionRequest,
    HistoricalPredictionResponse,
    LiveMLPredictionResponse,
    ModelInfoSummary,
    ModelsMetricsResponse,
    ModelsOverviewResponse,
    ObservedWeatherSnapshot,
)
from backend.services.dataset_service import (
    REQUIRED_HISTORY_DAYS,
    classify_region,
    load_city_parquet_for_inference,
)
from ml.data_collection.city_coordinates import get_city_coordinates
from ml.features.feature_engineering import (
    build_feature_matrix_from_city_files,
    engineer_city_features,
    engineer_live_next_day_features,
    verify_no_leakage,
)

HISTORICAL_DEMO_NOTICE = (
    "Historical ERA5 reanalysis demonstration: features were computed strictly from "
    "archived weather observations on or before the selected as-of date. Not live weather data."
)

AUDIT_DISCREPANCY_NOTE = (
    "Classification reports 5,703 rainy test rows (target_precip_mm > 0.1 evaluated in float32), "
    "whereas regression rainy_day_samples reports 6,154 because compute_regression_metrics casts "
    "float32 values to float64 before comparing > 0.1; 451 test rows equal np.float32(0.1) "
    "(0.10000000149011612 > 0.1 in float64)."
)

PLOT_FILES: dict[str, str] = {
    "confusion_matrix": "confusion_matrix.png",
    "feature_importance": "feature_importance.png",
    "actual_vs_predicted": "actual_vs_predicted.png",
}

_DIRECT_FEATURE_DESCRIPTIONS: dict[str, tuple[str, str]] = {
    "latitude": ("Spatial", "City WGS84 latitude (degrees North)."),
    "longitude": ("Spatial", "City WGS84 longitude (degrees East)."),
    "city_code": ("Spatial", "Ordinal-encoded city identity fitted strictly on training data."),
    "temperature_2m_mean": ("Temperature", "As-of day mean 2m air temperature (°C)."),
    "temperature_2m_max": ("Temperature", "As-of day maximum 2m air temperature (°C)."),
    "temperature_2m_min": ("Temperature", "As-of day minimum 2m air temperature (°C)."),
    "temp_range": ("Temperature", "Diurnal temperature range (max - min °C) on as-of day."),
    "relative_humidity_2m_mean": ("Moisture", "As-of day mean relative humidity at 2m (%)."),
    "dew_point_2m_mean": ("Moisture", "As-of day mean dew point temperature (°C)."),
    "dew_point_spread": ("Moisture", "Dew-point depression (mean temp - dew point °C)."),
    "precipitation_sum": ("Precipitation", "As-of day total precipitation (mm), i.e., t-1 relative to target."),
    "rain_sum": ("Precipitation", "As-of day liquid rain accumulation (mm)."),
    "precipitation_hours": ("Precipitation", "Hours with measurable precipitation on as-of day."),
    "cloud_cover_mean": ("Atmospheric", "As-of day mean total cloud cover (%)."),
    "wind_speed_10m_max": ("Wind", "As-of day maximum 10m wind speed (km/h)."),
    "wind_speed_10m_mean": ("Wind", "As-of day mean 10m wind speed (km/h)."),
    "wind_direction_10m_dominant": ("Wind", "As-of day dominant 10m wind direction (degrees)."),
    "wind_dir_sin": ("Wind", "Sine transform of dominant wind direction."),
    "wind_dir_cos": ("Wind", "Cosine transform of dominant wind direction."),
    "pressure_msl_mean": ("Atmospheric", "As-of day mean sea-level atmospheric pressure (hPa)."),
    "pressure_diff_1d": ("Atmospheric", "1-day pressure change up to as-of day (hPa)."),
    "weather_code": ("Atmospheric", "WMO daily weather code observed on as-of day."),
    "target_month": ("Temporal", "Calendar month (1–12) of the target prediction date."),
    "target_day_of_year": ("Temporal", "Day of year (1–366) of the target prediction date."),
    "target_month_sin": ("Temporal", "Cyclical sine encoding of target month."),
    "target_month_cos": ("Temporal", "Cyclical cosine encoding of target month."),
    "target_doy_sin": ("Temporal", "Cyclical sine encoding of target day of year."),
    "target_doy_cos": ("Temporal", "Cyclical cosine encoding of target day of year."),
}


def describe_feature(name: str) -> tuple[str, str]:
    """Return (category, description) for any of the 69 engineered features."""
    if name in _DIRECT_FEATURE_DESCRIPTIONS:
        return _DIRECT_FEATURE_DESCRIPTIONS[name]
    if name.startswith("precip_lag_"):
        days = name.split("_")[-1]
        return ("Lag", f"Precipitation sum {days} day(s) prior to as-of date (mm).")
    if "_lag_" in name:
        prefix, days = name.rsplit("_lag_", 1)
        labels = {
            "temp_mean": "mean temperature (°C)",
            "humidity": "relative humidity (%)",
            "dew_point": "dew point (°C)",
            "pressure": "mean sea-level pressure (hPa)",
            "cloud_cover": "cloud cover (%)",
            "wind_speed": "mean wind speed (km/h)",
        }
        return ("Lag", f"Causal {labels.get(prefix, prefix)} {days} day(s) before as-of date.")
    if name.startswith("precip_roll_"):
        _, _, stat, win = name.split("_")
        return ("Rolling", f"Backward {win}-day rolling precipitation {stat} ending on as-of date (mm).")
    if name.startswith("temp_mean_roll_mean_"):
        win = name.split("_")[-1]
        return ("Rolling", f"Backward {win}-day rolling mean temperature ending on as-of date (°C).")
    if name.startswith("humidity_roll_mean_"):
        win = name.split("_")[-1]
        return ("Rolling", f"Backward {win}-day rolling mean humidity ending on as-of date (%).")
    return ("Engineered", f"Causal feature '{name}'.")


class ModelUnavailableError(RuntimeError):
    """Raised when required trained model artifacts or reports are unavailable."""


class InsufficientHistoryError(ValueError):
    """Raised when as_of_date lacks required historical lag context or next-day coverage."""


def _categorize_rainfall(mm: float) -> str:
    if mm < 0.1:
        return "No Rain"
    if mm < 15.5:
        return "Light"
    if mm < 64.5:
        return "Moderate"
    if mm < 115.5:
        return "Heavy"
    return "Very Heavy"


class ModelService:
    """Loads saved XGBoost artifacts and executes real historical inference."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.classifier: XGBClassifier | None = None
        self.regressor: XGBRegressor | None = None
        self.feature_schema: dict[str, Any] | None = None
        self.training_config: dict[str, Any] | None = None
        self.training_metadata: dict[str, Any] | None = None
        self.classification_report: dict[str, Any] | None = None
        self.regression_report: dict[str, Any] | None = None
        self.models_loaded: bool = False
        self._cached_avp: ActualVsPredictedResponse | None = None
        self.reload()

    def reload(self) -> None:
        """Load saved XGBoost models, schemas, and evaluation reports from disk."""
        mdir = self.settings.models_dir
        rdir = self.settings.reports_dir

        self.classifier = None
        self.regressor = None
        self.feature_schema = None
        self.training_config = None
        self.training_metadata = None
        self.classification_report = None
        self.regression_report = None
        self.models_loaded = False
        self._cached_avp = None

        clf_path = mdir / "rain_classifier.json"
        reg_path = mdir / "rainfall_regressor.json"
        schema_path = mdir / "feature_schema.json"
        config_path = mdir / "training_config.json"
        meta_path = mdir / "training_metadata.json"

        if not (clf_path.exists() and reg_path.exists() and schema_path.exists() and config_path.exists()):
            return

        try:
            clf = XGBClassifier()
            clf.load_model(clf_path)
            reg = XGBRegressor()
            reg.load_model(reg_path)

            feature_schema = json.loads(schema_path.read_text(encoding="utf-8"))
            feature_cols = feature_schema.get("feature_columns", [])
            verify_no_leakage(feature_cols)

            training_config = json.loads(config_path.read_text(encoding="utf-8"))
            training_metadata = (
                json.loads(meta_path.read_text(encoding="utf-8"))
                if meta_path.exists()
                else {}
            )

            cls_rep_path = rdir / "classification_metrics.json"
            reg_rep_path = rdir / "regression_metrics.json"
            cls_report = (
                json.loads(cls_rep_path.read_text(encoding="utf-8"))
                if cls_rep_path.exists()
                else {}
            )
            reg_report = (
                json.loads(reg_rep_path.read_text(encoding="utf-8"))
                if reg_rep_path.exists()
                else {}
            )

            self.classifier = clf
            self.regressor = reg
            self.feature_schema = feature_schema
            self.training_config = training_config
            self.training_metadata = training_metadata
            self.classification_report = cls_report
            self.regression_report = reg_report
            self.models_loaded = True
        except Exception:
            self.classifier = None
            self.regressor = None
            self.models_loaded = False

    @property
    def decision_threshold(self) -> float:
        if self.training_config and "decision_threshold" in self.training_config:
            return float(self.training_config["decision_threshold"])
        return 0.55

    @property
    def feature_count(self) -> int:
        if self.feature_schema and "feature_columns" in self.feature_schema:
            return len(self.feature_schema["feature_columns"])
        return 0

    @property
    def trained_cities_count(self) -> int:
        if self.feature_schema and "city_encoding" in self.feature_schema:
            return len(self.feature_schema["city_encoding"])
        return 0

    def get_models_overview(self) -> ModelsOverviewResponse:
        """Return model types, versions, thresholds, and training period metadata."""
        if not self.models_loaded or self.feature_schema is None or self.training_config is None:
            raise ModelUnavailableError("Saved XGBoost model artifacts are unavailable.")

        meta = self.training_metadata or {}
        splits = self.training_config.get("splits", {})
        return ModelsOverviewResponse(
            models_loaded=True,
            classifier={
                "name": "XGBClassifier",
                "artifact": "ml/models/rain_classifier.json",
                "target": self.feature_schema.get("classification_target"),
                "best_iteration": meta.get("classifier_best_iteration"),
                "params": self.training_config.get("classifier_params", {}),
            },
            regressor={
                "name": "XGBRegressor",
                "artifact": "ml/models/rainfall_regressor.json",
                "target": self.feature_schema.get("regression_target"),
                "best_iteration": meta.get("regressor_best_iteration"),
                "params": self.training_config.get("regressor_params", {}),
            },
            feature_count=self.feature_count,
            decision_threshold=self.decision_threshold,
            rain_threshold_mm=float(self.training_config.get("rain_threshold_mm", 0.1)),
            training_period=f"{splits.get('train_start', '2010-01-01')} to {splits.get('test_end', '2025-12-31')}",
            trained_cities=list(meta.get("valid_cities", [])),
            supported_prediction_mode="Historical ERA5 Next-Day Backtest (POST /api/predict/historical)",
            trained_at_utc=meta.get("trained_at_utc"),
            timings_seconds=dict(meta.get("timings_seconds", {})),
            peak_memory_mb=meta.get("peak_memory_mb"),
        )

    def get_features_schema(self) -> FeaturesSchemaResponse:
        """Return the real 69-feature schema with descriptions and model importances."""
        if (
            not self.models_loaded
            or self.classifier is None
            or self.regressor is None
            or self.feature_schema is None
        ):
            raise ModelUnavailableError("Saved feature schema and models are unavailable.")

        feature_cols: list[str] = self.feature_schema["feature_columns"]
        clf_imp = np.asarray(self.classifier.feature_importances_, dtype=np.float64)
        reg_imp = np.asarray(self.regressor.feature_importances_, dtype=np.float64)

        entries: list[FeatureSchemaEntry] = []
        for idx, (name, c_val, r_val) in enumerate(zip(feature_cols, clf_imp, reg_imp, strict=True), start=1):
            cat, desc = describe_feature(name)
            entries.append(
                FeatureSchemaEntry(
                    index=idx,
                    name=name,
                    category=cat,
                    description=desc,
                    dtype=str(self.feature_schema.get("dtype", "float32")),
                    classifier_importance=round(float(c_val), 5),
                    regressor_importance=round(float(r_val), 5),
                    mean_importance=round(float(0.5 * (c_val + r_val)), 5),
                )
            )

        return FeaturesSchemaResponse(
            feature_count=len(entries),
            dtype=str(self.feature_schema.get("dtype", "float32")),
            classification_target=str(self.feature_schema.get("classification_target", "")),
            regression_target=str(self.feature_schema.get("regression_target", "")),
            city_encoding=dict(self.feature_schema.get("city_encoding", {})),
            features=entries,
        )

    def predict_historical(
        self,
        request: HistoricalPredictionRequest,
    ) -> HistoricalPredictionResponse:
        """Compute causal features up to as_of_date from Parquet and predict t+1 rainfall."""
        if (
            not self.models_loaded
            or self.classifier is None
            or self.regressor is None
            or self.feature_schema is None
            or self.training_config is None
        ):
            raise ModelUnavailableError(
                "Trained XGBoost models are not loaded. Check ml/models/ artifacts."
            )

        city, city_df = load_city_parquet_for_inference(request.city, settings=self.settings)

        min_date_str = str(city_df["date"].min())
        max_date_str = str(city_df["date"].max())
        min_dt = date.fromisoformat(min_date_str)
        max_dt = date.fromisoformat(max_date_str)

        required_start_dt = min_dt + timedelta(days=REQUIRED_HISTORY_DAYS)
        max_as_of_dt = max_dt - timedelta(days=1)
        as_of_dt = request.as_of_date

        if as_of_dt < min_dt or as_of_dt > max_dt:
            raise InsufficientHistoryError(
                f"as_of_date {as_of_dt.isoformat()} is outside available ERA5 coverage for "
                f"{city.name} ({min_date_str} to {max_date_str})."
            )
        if as_of_dt < required_start_dt:
            raise InsufficientHistoryError(
                f"as_of_date {as_of_dt.isoformat()} lacks {REQUIRED_HISTORY_DAYS} prior days "
                f"required for lag/rolling features. Earliest valid as_of_date for {city.name} "
                f"is {required_start_dt.isoformat()}."
            )
        if as_of_dt > max_as_of_dt:
            raise InsufficientHistoryError(
                f"as_of_date {as_of_dt.isoformat()} is the final available date ({max_date_str}) "
                f"and has no next-day target. Latest valid as_of_date is {max_as_of_dt.isoformat()}."
            )

        as_of_str = as_of_dt.isoformat()
        causal_slice = city_df[city_df["date"] <= (as_of_dt + timedelta(days=1)).isoformat()].copy()
        rain_threshold = float(self.feature_schema.get("rain_threshold_mm", 0.1))
        engineered = engineer_city_features(causal_slice, rain_threshold_mm=rain_threshold)
        del causal_slice

        row_df = engineered[engineered["date"] == as_of_str].copy()
        if row_df.empty:
            raise InsufficientHistoryError(
                f"Could not construct complete features for {city.name} on {as_of_str}."
            )

        expected_pred_date = (as_of_dt + timedelta(days=1)).isoformat()
        actual_pred_date = str(row_df["target_date"].iloc[0])
        if actual_pred_date != expected_pred_date:
            raise InsufficientHistoryError(
                f"Missing next-day record {expected_pred_date} after {as_of_str} for {city.name}."
            )

        city_encoding: dict[str, int] = self.feature_schema["city_encoding"]
        city_in_training = city.name in city_encoding
        encoded_city = float(city_encoding.get(city.name, -1))
        row_df["city_code"] = np.float32(encoded_city)

        feature_columns: list[str] = self.feature_schema["feature_columns"]
        missing_features = [col for col in feature_columns if col not in row_df.columns]
        if missing_features:
            raise ModelUnavailableError(
                f"Engineered features missing schema columns: {missing_features}"
            )

        X_frame = row_df[feature_columns]
        X = X_frame.to_numpy(dtype=np.float32, copy=True)
        if X.shape != (1, len(feature_columns)):
            raise ModelUnavailableError(
                f"Feature vector shape mismatch: expected (1, {len(feature_columns)}), got {X.shape}."
            )

        if np.isnan(X).any():
            nan_cols = [col for col in feature_columns if pd.isna(X_frame[col].iloc[0])]
            raise InsufficientHistoryError(
                f"Insufficient historical features (NaN values in {nan_cols}) for {city.name} on {as_of_str}."
            )

        threshold = self.decision_threshold
        rain_prob = float(np.clip(self.classifier.predict_proba(X)[0, 1], 0.0, 1.0))
        will_rain = rain_prob >= threshold
        predicted_mm = round(max(0.0, float(self.regressor.predict(X)[0])), 2)

        actual_next_mm = round(float(row_df["target_precip_mm"].iloc[0]), 2)
        actual_next_rain = bool(int(row_df["rain_tomorrow"].iloc[0]) == 1)

        observed = ObservedWeatherSnapshot(
            temperature_2m_mean=round(float(row_df["temperature_2m_mean"].iloc[0]), 2),
            temperature_2m_max=round(float(row_df["temperature_2m_max"].iloc[0]), 2),
            temperature_2m_min=round(float(row_df["temperature_2m_min"].iloc[0]), 2),
            relative_humidity_2m_mean=round(float(row_df["relative_humidity_2m_mean"].iloc[0]), 2),
            dew_point_2m_mean=round(float(row_df["dew_point_2m_mean"].iloc[0]), 2),
            precipitation_sum=round(float(row_df["precipitation_sum"].iloc[0]), 2),
            cloud_cover_mean=round(float(row_df["cloud_cover_mean"].iloc[0]), 2),
            wind_speed_10m_max=round(float(row_df["wind_speed_10m_max"].iloc[0]), 2),
            wind_speed_10m_mean=round(float(row_df["wind_speed_10m_mean"].iloc[0]), 2),
            pressure_msl_mean=round(float(row_df["pressure_msl_mean"].iloc[0]), 2),
        )

        trained_at = (
            self.training_metadata.get("trained_at_utc")
            if self.training_metadata
            else None
        )
        return HistoricalPredictionResponse(
            city=city.name,
            latitude=city.latitude,
            longitude=city.longitude,
            region=classify_region(city),
            as_of_date=as_of_dt,
            prediction_date=date.fromisoformat(expected_pred_date),
            rain_probability=round(rain_prob, 4),
            rain_probability_pct=round(rain_prob * 100.0, 2),
            will_rain=will_rain,
            classification_label="Rain" if will_rain else "No Rain",
            predicted_rainfall_mm=predicted_mm,
            intensity_category=_categorize_rainfall(predicted_mm),
            actual_next_day_rainfall_mm=actual_next_mm,
            actual_rain_tomorrow=actual_next_rain,
            observed_as_of_weather=observed,
            model_info=ModelInfoSummary(
                classifier_model="XGBoostClassifier (rain_classifier.json)",
                regressor_model="XGBoostRegressor (rainfall_regressor.json)",
                decision_threshold=threshold,
                rain_threshold_mm=rain_threshold,
                feature_count=len(feature_columns),
                city_in_training_set=city_in_training,
                trained_at_utc=trained_at,
            ),
            is_historical_demonstration=True,
            notice=HISTORICAL_DEMO_NOTICE,
        )

    def predict_live_next_day(
        self,
        city_name: str,
        recent_obs_df: pd.DataFrame,
        fetched_at_utc: str,
        requested_target_date: date | None = None,
    ) -> LiveMLPredictionResponse:
        """Run next-day XGBoost inference using validated recent 16-day observations."""
        if (
            not self.models_loaded
            or self.classifier is None
            or self.regressor is None
            or self.feature_schema is None
            or self.training_config is None
        ):
            raise ModelUnavailableError(
                "Trained XGBoost models are not loaded. Check ml/models/ artifacts."
            )

        city = get_city_coordinates(city_name)
        engineered_row = engineer_live_next_day_features(recent_obs_df)

        as_of_dt = date.fromisoformat(str(engineered_row["date"].iloc[0]))
        pred_dt = date.fromisoformat(str(engineered_row["target_date"].iloc[0]))

        if requested_target_date is not None and requested_target_date != pred_dt:
            raise InsufficientHistoryError(
                f"Existing RainCast AI XGBoost models only predict next-day rainfall "
                f"({pred_dt.isoformat()} from latest observations on {as_of_dt.isoformat()}). "
                f"Requested date {requested_target_date.isoformat()} cannot be predicted by "
                f"the 1-day XGBoost models; use GET /api/forecast/{city.name} for up to 16 days."
            )

        city_encoding: dict[str, int] = self.feature_schema["city_encoding"]
        city_in_training = city.name in city_encoding
        encoded_city = float(city_encoding.get(city.name, -1))
        engineered_row["city_code"] = np.float32(encoded_city)

        feature_columns: list[str] = self.feature_schema["feature_columns"]
        missing_features = [col for col in feature_columns if col not in engineered_row.columns]
        if missing_features:
            raise ModelUnavailableError(
                f"Engineered live features missing schema columns: {missing_features}"
            )

        X_frame = engineered_row[feature_columns]
        X = X_frame.to_numpy(dtype=np.float32, copy=True)
        if X.shape != (1, len(feature_columns)):
            raise ModelUnavailableError(
                f"Live feature vector shape mismatch: expected (1, {len(feature_columns)}), got {X.shape}."
            )
        if np.isnan(X).any():
            nan_cols = [col for col in feature_columns if pd.isna(X_frame[col].iloc[0])]
            raise InsufficientHistoryError(
                f"Incomplete live feature vector (NaNs in {nan_cols}) for {city.name}."
            )

        threshold = self.decision_threshold
        rain_threshold = float(self.feature_schema.get("rain_threshold_mm", 0.1))
        rain_prob = float(np.clip(self.classifier.predict_proba(X)[0, 1], 0.0, 1.0))
        will_rain = rain_prob >= threshold
        predicted_mm = round(max(0.0, float(self.regressor.predict(X)[0])), 2)

        observed = ObservedWeatherSnapshot(
            temperature_2m_mean=round(float(engineered_row["temperature_2m_mean"].iloc[0]), 2),
            temperature_2m_max=round(float(engineered_row["temperature_2m_max"].iloc[0]), 2),
            temperature_2m_min=round(float(engineered_row["temperature_2m_min"].iloc[0]), 2),
            relative_humidity_2m_mean=round(
                float(engineered_row["relative_humidity_2m_mean"].iloc[0]), 2
            ),
            dew_point_2m_mean=round(float(engineered_row["dew_point_2m_mean"].iloc[0]), 2),
            precipitation_sum=round(float(engineered_row["precipitation_sum"].iloc[0]), 2),
            cloud_cover_mean=round(float(engineered_row["cloud_cover_mean"].iloc[0]), 2),
            wind_speed_10m_max=round(float(engineered_row["wind_speed_10m_max"].iloc[0]), 2),
            wind_speed_10m_mean=round(float(engineered_row["wind_speed_10m_mean"].iloc[0]), 2),
            pressure_msl_mean=round(float(engineered_row["pressure_msl_mean"].iloc[0]), 2),
        )

        trained_at = (
            self.training_metadata.get("trained_at_utc")
            if self.training_metadata
            else None
        )
        return LiveMLPredictionResponse(
            city=city.name,
            latitude=city.latitude,
            longitude=city.longitude,
            region=classify_region(city),
            as_of_date=as_of_dt,
            prediction_date=pred_dt,
            rain_probability=round(rain_prob, 4),
            rain_probability_pct=round(rain_prob * 100.0, 2),
            will_rain=will_rain,
            classification_label="Rain" if will_rain else "No Rain",
            predicted_rainfall_mm=predicted_mm,
            intensity_category=_categorize_rainfall(predicted_mm),
            observed_as_of_weather=observed,
            model_info=ModelInfoSummary(
                classifier_model="XGBoostClassifier (rain_classifier.json)",
                regressor_model="XGBoostRegressor (rainfall_regressor.json)",
                decision_threshold=threshold,
                rain_threshold_mm=rain_threshold,
                feature_count=len(feature_columns),
                city_in_training_set=city_in_training,
                trained_at_utc=trained_at,
            ),
            observation_source="Open-Meteo Recent Daily Observations & Analysis (past_days=16)",
            compatibility_notice=(
                "Models were trained on ECMWF ERA5 reanalysis (2010-2019); live next-day "
                "inference uses validated Open-Meteo recent daily observations/analysis "
                "across all 69 schema features."
            ),
            horizon_limitation=(
                "Existing XGBoost models predict 1 day ahead only. Upcoming 2-16 day "
                "horizons are served separately by the Open-Meteo Weather Forecast API."
            ),
            fetched_at_utc=fetched_at_utc,
        )

    def get_models_metrics(self) -> ModelsMetricsResponse:
        """Return exact saved evaluation reports, metadata, and model feature importances."""
        if (
            not self.models_loaded
            or self.classifier is None
            or self.regressor is None
            or self.feature_schema is None
            or self.training_config is None
            or self.classification_report is None
            or self.regression_report is None
        ):
            raise ModelUnavailableError(
                "Saved XGBoost models or evaluation reports are unavailable."
            )

        feature_cols: list[str] = self.feature_schema["feature_columns"]
        clf_imp = np.asarray(self.classifier.feature_importances_, dtype=np.float64)
        reg_imp = np.asarray(self.regressor.feature_importances_, dtype=np.float64)

        importance_entries = [
            FeatureImportanceEntry(
                feature=name,
                classifier_importance=round(float(c_val), 5),
                regressor_importance=round(float(r_val), 5),
                mean_importance=round(float(0.5 * (c_val + r_val)), 5),
            )
            for name, c_val, r_val in zip(feature_cols, clf_imp, reg_imp, strict=True)
        ]
        importance_entries.sort(key=lambda item: item.mean_importance, reverse=True)

        available_plots = [
            plot_key
            for plot_key, filename in PLOT_FILES.items()
            if (self.settings.reports_dir / filename).exists()
        ]

        return ModelsMetricsResponse(
            models_loaded=True,
            classification_report=self.classification_report,
            regression_report=self.regression_report,
            training_metadata=self.training_metadata or {},
            training_config=self.training_config,
            feature_schema=self.feature_schema,
            feature_importance=importance_entries,
            available_plots=available_plots,
            audit_note=AUDIT_DISCREPANCY_NOTE,
        )

    def get_plot_path(self, plot_name: str) -> Path:
        """Return validated file path for a saved evaluation plot PNG."""
        if plot_name not in PLOT_FILES:
            raise KeyError(f"Unknown plot '{plot_name}'. Available: {list(PLOT_FILES.keys())}")
        path = self.settings.reports_dir / PLOT_FILES[plot_name]
        if not path.exists():
            raise FileNotFoundError(f"Evaluation plot '{path.name}' not found.")
        return path

    def get_actual_vs_predicted_samples(
        self,
        max_samples: int = 600,
    ) -> ActualVsPredictedResponse:
        """Compute evenly sampled real test-set actual vs predicted rainfall points."""
        if (
            not self.models_loaded
            or self.regressor is None
            or self.feature_schema is None
            or self.training_config is None
            or not self.training_metadata
        ):
            raise ModelUnavailableError("Trained models and training metadata are unavailable.")

        if self._cached_avp is not None and len(self._cached_avp.points) <= max_samples:
            return self._cached_avp

        city_files = [
            Path(p)
            for p in self.training_metadata.get("valid_city_files", [])
            if Path(p).exists()
        ]
        if not city_files:
            raise ModelUnavailableError("Validated training city Parquet files are unavailable.")

        splits = self.training_config["splits"]
        data = build_feature_matrix_from_city_files(
            city_files=city_files,
            train_start=splits["train_start"],
            train_end=splits["train_end"],
            val_start=splits["val_start"],
            val_end=splits["val_end"],
            test_start=splits["test_start"],
            test_end=splits["test_end"],
            rain_threshold_mm=float(self.training_config["rain_threshold_mm"]),
        )

        test_split = data["test"]
        X_test = test_split["X"]
        y_test = test_split["y_reg"]
        meta_test: pd.DataFrame = test_split["meta"]
        total = len(y_test)

        preds = np.clip(self.regressor.predict(X_test), 0.0, None)
        if total > max_samples:
            indices = np.linspace(0, total - 1, num=max_samples, dtype=int)
        else:
            indices = np.arange(total, dtype=int)

        points = [
            ActualVsPredictedPoint(
                city=str(meta_test["city"].iloc[idx]),
                target_date=str(meta_test["target_date"].iloc[idx]),
                actual_mm=round(float(y_test[idx]), 2),
                predicted_mm=round(float(preds[idx]), 2),
            )
            for idx in indices
        ]

        response = ActualVsPredictedResponse(
            split=f"{splits['test_start']} to {splits['test_end']}",
            total_test_samples=int(total),
            returned_samples=len(points),
            points=points,
        )
        self._cached_avp = response
        return response


_model_service: ModelService | None = None


def get_model_service() -> ModelService:
    """Return singleton ModelService instance."""
    global _model_service
    if _model_service is None:
        _model_service = ModelService()
    return _model_service
