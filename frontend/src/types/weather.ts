export interface HealthResponse {
  status: "ok" | "degraded";
  service: string;
  version: string;
  models_loaded: boolean;
  classifier_loaded: boolean;
  regressor_loaded: boolean;
  feature_count: number;
  decision_threshold: number;
  available_cities_count: number;
  trained_cities_count: number;
  timestamp: string;
}

export interface LocationItem {
  name: string;
  latitude: number;
  longitude: number;
  region: string;
  has_parquet_data: boolean;
  is_trained_city: boolean;
  rows: number | null;
  min_date: string | null;
  max_date: string | null;
  min_as_of_date: string | null;
  max_as_of_date: string | null;
}

export interface LocationsResponse {
  available_count: number;
  trained_count: number;
  total_supported_count: number;
  locations: LocationItem[];
}

export interface ModelsOverviewResponse {
  models_loaded: boolean;
  classifier: {
    name: string;
    artifact: string;
    target: string;
    best_iteration?: number;
    params: Record<string, unknown>;
  };
  regressor: {
    name: string;
    artifact: string;
    target: string;
    best_iteration?: number;
    params: Record<string, unknown>;
  };
  feature_count: number;
  decision_threshold: number;
  rain_threshold_mm: number;
  training_period: string;
  trained_cities: string[];
  supported_prediction_mode: string;
  trained_at_utc: string | null;
  timings_seconds: Record<string, number>;
  peak_memory_mb: number | null;
}

export interface FeatureSchemaEntry {
  index: number;
  name: string;
  category: string;
  description: string;
  dtype: string;
  classifier_importance: number;
  regressor_importance: number;
  mean_importance: number;
}

export interface FeaturesSchemaResponse {
  feature_count: number;
  dtype: string;
  classification_target: string;
  regression_target: string;
  city_encoding: Record<string, number>;
  features: FeatureSchemaEntry[];
}

export interface HistoricalPredictionRequest {
  city: string;
  as_of_date: string;
}

export interface ObservedWeatherSnapshot {
  temperature_2m_mean: number;
  temperature_2m_max: number;
  temperature_2m_min: number;
  relative_humidity_2m_mean: number;
  dew_point_2m_mean: number;
  precipitation_sum: number;
  cloud_cover_mean: number;
  wind_speed_10m_max: number;
  wind_speed_10m_mean: number;
  pressure_msl_mean: number;
}

export interface ModelInfoSummary {
  classifier_model: string;
  regressor_model: string;
  decision_threshold: number;
  rain_threshold_mm: number;
  feature_count: number;
  city_in_training_set: boolean;
  trained_at_utc: string | null;
}

export interface HistoricalPredictionResponse {
  city: string;
  latitude: number;
  longitude: number;
  region: string;
  as_of_date: string;
  prediction_date: string;
  rain_probability: number;
  rain_probability_pct: number;
  will_rain: boolean;
  classification_label: "Rain" | "No Rain";
  predicted_rainfall_mm: number;
  intensity_category: "No Rain" | "Light" | "Moderate" | "Heavy" | "Very Heavy";
  actual_next_day_rainfall_mm: number | null;
  actual_rain_tomorrow: boolean | null;
  observed_as_of_weather: ObservedWeatherSnapshot;
  model_info: ModelInfoSummary;
  is_historical_demonstration: boolean;
  data_source: string;
  notice: string;
}

export interface ClassificationMetricsBlock {
  threshold: number;
  samples: number;
  class_distribution: {
    rain_1: number;
    no_rain_0: number;
    rain_rate_pct: number;
  };
  accuracy: number;
  precision: number;
  recall: number;
  f1_score: number;
  roc_auc: number | null;
  pr_auc: number | null;
  brier_score: number;
  confusion_matrix: {
    labels: string[];
    matrix: number[][];
    tn: number;
    fp: number;
    fn: number;
    tp: number;
  };
}

export interface RegressionMetricsBlock {
  samples: number;
  rainy_day_samples: number;
  mae_mm: number;
  rmse_mm: number;
  r2_score: number | null;
  rainy_day_mae_mm: number | null;
}

export interface FeatureImportanceEntry {
  feature: string;
  classifier_importance: number;
  regressor_importance: number;
  mean_importance: number;
}

export interface ModelsMetricsResponse {
  models_loaded: boolean;
  classification_report: {
    target: string;
    decision_threshold: number;
    test_metrics: ClassificationMetricsBlock;
    test_metrics_at_0_5: ClassificationMetricsBlock;
    validation_metrics: ClassificationMetricsBlock;
    baselines_on_test: Record<string, ClassificationMetricsBlock>;
  };
  regression_report: {
    target: string;
    test_metrics: RegressionMetricsBlock;
    validation_metrics: RegressionMetricsBlock;
    baselines_on_test: Record<string, RegressionMetricsBlock>;
  };
  training_metadata: {
    trained_at_utc?: string;
    parquet_dir?: string;
    valid_cities_count?: number;
    valid_cities?: string[];
    total_valid_records?: number;
    split_sample_counts?: {
      train: number;
      validation: number;
      test: number;
    };
    train_class_distribution?: {
      rain_1: number;
      no_rain_0: number;
      scale_pos_weight: number;
    };
    classifier_best_iteration?: number;
    regressor_best_iteration?: number;
    timings_seconds?: {
      classifier_fit: number;
      regressor_fit: number;
      total_pipeline: number;
    };
    peak_memory_mb?: number;
  };
  training_config: {
    classifier_params: Record<string, unknown>;
    regressor_params: Record<string, unknown>;
    decision_threshold: number;
    rain_threshold_mm: number;
    splits: Record<string, string>;
  };
  feature_schema: {
    feature_columns: string[];
    feature_count: number;
    dtype: string;
    city_encoding: Record<string, number>;
    classification_target: string;
    regression_target: string;
    rain_threshold_mm: number;
  };
  feature_importance: FeatureImportanceEntry[];
  available_plots: string[];
  audit_note: string;
}

export interface ActualVsPredictedPoint {
  city: string;
  target_date: string;
  actual_mm: number;
  predicted_mm: number;
}

export interface ActualVsPredictedResponse {
  split: string;
  total_test_samples: number;
  returned_samples: number;
  points: ActualVsPredictedPoint[];
}

export interface DatasetCityCoverage {
  city: string;
  region: string;
  latitude: number;
  longitude: number;
  rows: number;
  min_date: string;
  max_date: string;
  is_trained_city: boolean;
}

export interface DatasetInfoResponse {
  data_source: string;
  historical_period: string;
  trained_cities_count: number;
  trained_cities: string[];
  trained_records_count: number;
  available_parquet_cities_count: number;
  available_parquet_records_count: number;
  latest_available_observation_date: string | null;
  verified_missing_values: number;
  verified_duplicate_records: number;
  split_counts: Record<string, number>;
  weather_variables: string[];
  cities: DatasetCityCoverage[];
}

export interface HistoricalObservationRecord {
  date: string;
  temperature_2m_mean: number;
  temperature_2m_max: number;
  temperature_2m_min: number;
  relative_humidity_2m_mean: number;
  dew_point_2m_mean: number;
  precipitation_sum: number;
  rain_sum: number;
  precipitation_hours: number;
  cloud_cover_mean: number;
  wind_speed_10m_max: number;
  wind_speed_10m_mean: number;
  wind_direction_10m_dominant: number;
  pressure_msl_mean: number;
  weather_code: number | null;
}

export interface HistoricalObservationsResponse {
  city: string;
  region: string;
  latitude: number;
  longitude: number;
  start_date: string;
  end_date: string;
  data_source: string;
  summary: {
    record_count: number;
    total_precipitation_mm: number;
    rainy_days_count: number;
    max_daily_precipitation_mm: number;
    mean_temperature_c: number;
    mean_humidity_pct: number;
  };
  records: HistoricalObservationRecord[];
}

export interface ForecastDayItem {
  date: string;
  precipitation_sum: number | null;
  precipitation_probability_max: number | null;
  temperature_2m_max: number | null;
  temperature_2m_min: number | null;
  temperature_2m_mean: number | null;
  wind_speed_10m_max: number | null;
  relative_humidity_2m_mean: number | null;
  weather_code: number | null;
  weather_condition: string;
}

export interface ForecastResponse {
  city: string;
  latitude: number;
  longitude: number;
  region: string;
  timezone: string;
  provider: string;
  prediction_source: string;
  is_ml_prediction: boolean;
  fetched_at_utc: string;
  cached: boolean;
  forecast_days: number;
  start_date: string;
  end_date: string;
  days: ForecastDayItem[];
  disclaimer: string;
}

export interface ForecastDailyResponse {
  city: string;
  provider: string;
  prediction_source: string;
  is_ml_prediction: boolean;
  fetched_at_utc: string;
  cached: boolean;
  start_date: string;
  end_date: string;
  days: ForecastDayItem[];
}

export interface LiveMLPredictionRequest {
  city: string;
  target_date?: string;
}

export interface LiveMLPredictionResponse {
  city: string;
  latitude: number;
  longitude: number;
  region: string;
  as_of_date: string;
  prediction_date: string;
  rain_probability: number;
  rain_probability_pct: number;
  will_rain: boolean;
  classification_label: "Rain" | "No Rain";
  predicted_rainfall_mm: number;
  intensity_category: "No Rain" | "Light" | "Moderate" | "Heavy" | "Very Heavy";
  observed_as_of_weather: ObservedWeatherSnapshot;
  model_info: ModelInfoSummary;
  prediction_source: string;
  is_ml_prediction: boolean;
  observation_source: string;
  compatibility_notice: string;
  horizon_limitation: string;
  fetched_at_utc: string;
}
