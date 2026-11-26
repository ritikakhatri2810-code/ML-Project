import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { AppShell } from "../App";
import { ApiOfflineError, weatherApi } from "../services/api";

vi.mock("../components/maps/IndiaLeafletMap", () => ({
  IndiaLeafletMap: ({ selectedCity }: { selectedCity: string }) => (
    <div data-testid="india-map-mock">Map centered on {selectedCity}</div>
  ),
}));

const mockHealth = {
  status: "ok" as const,
  service: "RainCast AI API",
  version: "1.0.0",
  models_loaded: true,
  classifier_loaded: true,
  regressor_loaded: true,
  feature_count: 69,
  decision_threshold: 0.55,
  available_cities_count: 9,
  trained_cities_count: 9,
  timestamp: "2026-11-26T18:00:00Z",
};

const mockLocations = {
  available_count: 1,
  trained_count: 1,
  total_supported_count: 100,
  locations: [
    {
      name: "Delhi",
      latitude: 28.6139,
      longitude: 77.209,
      region: "North",
      has_parquet_data: true,
      is_trained_city: true,
      rows: 5844,
      min_date: "2010-01-01",
      max_date: "2025-12-31",
      min_as_of_date: "2010-01-15",
      max_as_of_date: "2025-12-30",
    },
  ],
};

const mockMetrics = {
  models_loaded: true,
  classification_report: {
    target: "rain_tomorrow",
    decision_threshold: 0.55,
    test_metrics: {
      threshold: 0.55,
      samples: 13149,
      class_distribution: { rain_1: 5703, no_rain_0: 7446, rain_rate_pct: 43.37 },
      accuracy: 0.872,
      precision: 0.8535,
      recall: 0.851,
      f1_score: 0.8522,
      roc_auc: 0.9425,
      pr_auc: 0.9324,
      brier_score: 0.0946,
      confusion_matrix: {
        labels: ["No Rain (0)", "Rain (1)"],
        matrix: [[6613, 833], [850, 4853]],
        tn: 6613,
        fp: 833,
        fn: 850,
        tp: 4853,
      },
    },
    test_metrics_at_0_5: {} as never,
    validation_metrics: {} as never,
    baselines_on_test: {},
  },
  regression_report: {
    target: "next_day precipitation_sum (mm)",
    test_metrics: {
      samples: 13149,
      rainy_day_samples: 6154,
      mae_mm: 2.7936,
      rmse_mm: 7.1718,
      r2_score: 0.3557,
      rainy_day_mae_mm: 5.3272,
    },
    validation_metrics: {} as never,
    baselines_on_test: {},
  },
  training_metadata: {
    trained_at_utc: "2026-11-26T13:01:31+00:00",
    valid_cities_count: 9,
    total_valid_records: 52596,
    split_sample_counts: { train: 32859, validation: 6579, test: 13149 },
    timings_seconds: { classifier_fit: 3.46, regressor_fit: 1.69, total_pipeline: 9.69 },
    peak_memory_mb: 355.01,
  },
  training_config: {
    classifier_params: { tree_method: "hist", n_jobs: 2 },
    regressor_params: { tree_method: "hist", n_jobs: 2 },
    decision_threshold: 0.55,
    rain_threshold_mm: 0.1,
    splits: { train_start: "2010-01-01", test_end: "2025-12-31" },
  },
  feature_schema: {
    feature_columns: ["latitude", "longitude"],
    feature_count: 69,
    dtype: "float32",
    city_encoding: { Delhi: 2 },
    classification_target: "rain_tomorrow",
    regression_target: "next_day precipitation_sum",
    rain_threshold_mm: 0.1,
  },
  feature_importance: [
    { feature: "relative_humidity_2m_mean", classifier_importance: 0.12, regressor_importance: 0.08, mean_importance: 0.1 },
  ],
  available_plots: ["confusion_matrix"],
  audit_note: "Float32 vs float64 audit note.",
};

const mockDataset = {
  data_source: "Open-Meteo Historical Weather API (ECMWF ERA5 Reanalysis)",
  historical_period: "2010-01-01 to 2025-12-31",
  trained_cities_count: 9,
  trained_cities: ["Delhi"],
  trained_records_count: 52596,
  available_parquet_cities_count: 9,
  available_parquet_records_count: 52596,
  latest_available_observation_date: "2025-12-31",
  verified_missing_values: 0,
  verified_duplicate_records: 0,
  split_counts: { train: 32859, validation: 6579, test: 13149 },
  weather_variables: ["temperature_2m_mean", "precipitation_sum"],
  cities: [
    {
      city: "Delhi",
      region: "North",
      latitude: 28.6139,
      longitude: 77.209,
      rows: 5844,
      min_date: "2010-01-01",
      max_date: "2025-12-31",
      is_trained_city: true,
    },
  ],
};

const mockFeatures = {
  feature_count: 69,
  dtype: "float32",
  classification_target: "rain_tomorrow",
  regression_target: "next_day precipitation_sum",
  city_encoding: { Delhi: 2 },
  features: [
    {
      index: 1,
      name: "latitude",
      category: "Spatial",
      description: "City WGS84 latitude.",
      dtype: "float32",
      classifier_importance: 0.01,
      regressor_importance: 0.02,
      mean_importance: 0.015,
    },
  ],
};

describe("RainCast AI Frontend", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    vi.spyOn(weatherApi, "getHealth").mockResolvedValue(mockHealth);
    vi.spyOn(weatherApi, "getLocations").mockResolvedValue(mockLocations);
    vi.spyOn(weatherApi, "getModelsMetrics").mockResolvedValue(mockMetrics);
    vi.spyOn(weatherApi, "getDatasetInfo").mockResolvedValue(mockDataset);
    vi.spyOn(weatherApi, "getModelsFeatures").mockResolvedValue(mockFeatures);
    vi.spyOn(weatherApi, "getActualVsPredicted").mockResolvedValue({
      split: "2022-01-01 to 2025-12-31",
      total_test_samples: 13149,
      returned_samples: 1,
      points: [{ city: "Delhi", target_date: "2024-07-16", actual_mm: 11.4, predicted_mm: 7.91 }],
    });
    vi.spyOn(weatherApi, "getHistory").mockResolvedValue({
      city: "Delhi",
      region: "North",
      latitude: 28.6139,
      longitude: 77.209,
      start_date: "2025-12-01",
      end_date: "2025-12-02",
      data_source: "ECMWF ERA5 Historical Archive",
      summary: {
        record_count: 2,
        total_precipitation_mm: 0,
        rainy_days_count: 0,
        max_daily_precipitation_mm: 0,
        mean_temperature_c: 15,
        mean_humidity_pct: 65,
      },
      records: [],
    });
    vi.spyOn(weatherApi, "predictLive").mockResolvedValue({
      city: "Delhi",
      latitude: 28.6139,
      longitude: 77.209,
      region: "North",
      as_of_date: "2026-11-26",
      prediction_date: "2026-11-27",
      rain_probability: 0.14,
      rain_probability_pct: 14.0,
      will_rain: false,
      classification_label: "No Rain",
      predicted_rainfall_mm: 0.05,
      intensity_category: "No Rain",
      observed_as_of_weather: {
        temperature_2m_mean: 19.5,
        temperature_2m_max: 26.2,
        temperature_2m_min: 13.8,
        relative_humidity_2m_mean: 58.0,
        dew_point_2m_mean: 11.2,
        precipitation_sum: 0.0,
        cloud_cover_mean: 18.0,
        wind_speed_10m_max: 11.0,
        wind_speed_10m_mean: 6.4,
        pressure_msl_mean: 1015.4,
      },
      model_info: {
        classifier_model: "XGBoostClassifier (rain_classifier.json)",
        regressor_model: "XGBoostRegressor (rainfall_regressor.json)",
        decision_threshold: 0.55,
        rain_threshold_mm: 0.1,
        feature_count: 69,
        city_in_training_set: true,
        trained_at_utc: "2026-11-26T13:01:31+00:00",
      },
      prediction_source: "RainCast AI XGBoost Next-Day Models",
      is_ml_prediction: true,
      observation_source: "Open-Meteo Forecast recent observations (past_days=16)",
      compatibility_notice: "Trained on ERA5; running on recent Open-Meteo daily observations.",
      horizon_limitation: "Next-day (t+1) only; days 2-16 come from Open-Meteo Forecast API.",
      fetched_at_utc: "2026-11-26T18:00:00Z",
    });
    vi.spyOn(weatherApi, "getForecast").mockResolvedValue({
      city: "Delhi",
      latitude: 28.6139,
      longitude: 77.209,
      region: "North",
      timezone: "Asia/Kolkata",
      provider: "Open-Meteo Weather Forecast API",
      prediction_source: "Open-Meteo Weather Forecast (Provider)",
      is_ml_prediction: false,
      fetched_at_utc: "2026-11-26T18:00:00Z",
      cached: false,
      forecast_days: 16,
      start_date: "2026-11-26",
      end_date: "2026-12-11",
      disclaimer: "Provider weather forecast, not generated by XGBoost.",
      days: Array.from({ length: 16 }, (_, idx) => {
        const dayNum = 26 + idx;
        const isoDate =
          dayNum <= 30
            ? `2026-11-${String(dayNum).padStart(2, "0")}`
            : `2026-12-${String(dayNum - 30).padStart(2, "0")}`;
        return {
          date: isoDate,
          precipitation_sum: idx === 2 ? 3.4 : 0.0,
          precipitation_probability_max: idx === 2 ? 72 : 10,
          temperature_2m_max: 27.0,
          temperature_2m_min: 14.0,
          temperature_2m_mean: 20.5,
          wind_speed_10m_max: 12.0,
          relative_humidity_2m_mean: 55.0,
          weather_code: idx === 2 ? 61 : 1,
          weather_condition: idx === 2 ? "Slight Rain" : "Mainly Clear",
        };
      }),
    });
  });

  it("renders Google-Maps-style Explore home with interactive map and quick predict", async () => {
    render(
      <MemoryRouter initialEntries={["/"]}>
        <AppShell />
      </MemoryRouter>
    );

    expect(await screen.findByTestId("india-map-mock")).toBeInTheDocument();
    expect(screen.getByPlaceholderText(/Search any of 100 Indian cities/i)).toBeInTheDocument();
    expect(screen.getByText(/87\.20% Acc/i)).toBeInTheDocument();
  });

  it("renders separated Live Next-Day ML vs Open-Meteo 16-Day Forecast and switches to Historical Backtest", async () => {
    vi.spyOn(weatherApi, "predictHistorical").mockResolvedValue({
      city: "Delhi",
      latitude: 28.6139,
      longitude: 77.209,
      region: "North",
      as_of_date: "2024-07-15",
      prediction_date: "2024-07-16",
      rain_probability: 0.9727,
      rain_probability_pct: 97.27,
      will_rain: true,
      classification_label: "Rain",
      predicted_rainfall_mm: 7.91,
      intensity_category: "Light",
      actual_next_day_rainfall_mm: 11.4,
      actual_rain_tomorrow: true,
      observed_as_of_weather: {
        temperature_2m_mean: 30.1,
        temperature_2m_max: 34.5,
        temperature_2m_min: 26.2,
        relative_humidity_2m_mean: 80.0,
        dew_point_2m_mean: 26.0,
        precipitation_sum: 2.1,
        cloud_cover_mean: 85.0,
        wind_speed_10m_max: 18.0,
        wind_speed_10m_mean: 11.0,
        pressure_msl_mean: 1001.2,
      },
      model_info: {
        classifier_model: "XGBoostClassifier (rain_classifier.json)",
        regressor_model: "XGBoostRegressor (rainfall_regressor.json)",
        decision_threshold: 0.55,
        rain_threshold_mm: 0.1,
        feature_count: 69,
        city_in_training_set: true,
        trained_at_utc: "2026-11-26T13:01:31+00:00",
      },
      is_historical_demonstration: true,
      data_source: "ECMWF ERA5 Historical Archive (2010-2025)",
      notice: "Historical ERA5 reanalysis demonstration.",
    });

    render(
      <MemoryRouter initialEntries={["/predict"]}>
        <AppShell />
      </MemoryRouter>
    );

    expect(await screen.findByText(/RainCast AI ML Prediction \(Next-Day Only\)/i)).toBeInTheDocument();
    expect(screen.getByText(/XGBOOST MODEL OUTPUT/i)).toBeInTheDocument();
    expect(screen.getByText(/Extended 16-Day Weather Forecast \(Provider\)/i)).toBeInTheDocument();
    expect(screen.getByText(/OPEN-METEO PROVIDER • NOT XGBOOST/i)).toBeInTheDocument();
    expect(await screen.findByText(/16-Day Forecast Calendar/i)).toBeInTheDocument();

    // Check 16-day forecast horizon calendar validation on out-of-range date
    const dateInput = document.getElementById("forecast-date-picker") as HTMLInputElement;
    expect(dateInput).not.toBeNull();
    fireEvent.change(dateInput, { target: { value: "2027-01-10" } });
    expect(await screen.findByText(/outside the available 16-day forecast horizon/i)).toBeInTheDocument();

    // Switch to Historical ERA5 Backtest mode and verify existing inference works
    fireEvent.click(screen.getByRole("button", { name: /Historical ERA5 Backtest/i }));
    const btn = await screen.findByRole("button", { name: /Predict Historical Next-Day Rain/i });
    fireEvent.click(btn);

    await waitFor(() => {
      expect(screen.getByText(/Delhi — Target Date 2024-07-16/i)).toBeInTheDocument();
    });
    expect(screen.getByText("97.3%")).toBeInTheDocument();
    expect(screen.getByText(/7\.91/)).toBeInTheDocument();
  });

  it("displays API Offline banner when backend is unreachable", async () => {
    vi.spyOn(weatherApi, "getHealth").mockRejectedValue(new ApiOfflineError("Server offline"));
    render(
      <MemoryRouter initialEntries={["/"]}>
        <AppShell />
      </MemoryRouter>
    );

    expect(await screen.findByText("Backend API Offline")).toBeInTheDocument();
  });
});
