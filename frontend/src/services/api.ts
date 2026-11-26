import axios, { AxiosError } from "axios";
import type {
  ActualVsPredictedResponse,
  DatasetInfoResponse,
  FeaturesSchemaResponse,
  ForecastDailyResponse,
  ForecastResponse,
  HealthResponse,
  HistoricalObservationsResponse,
  HistoricalPredictionRequest,
  HistoricalPredictionResponse,
  LiveMLPredictionRequest,
  LiveMLPredictionResponse,
  LocationsResponse,
  ModelsMetricsResponse,
  ModelsOverviewResponse,
} from "../types/weather";

const rawBaseUrl = import.meta.env.VITE_API_BASE_URL as string | undefined;
export const API_BASE_URL = (rawBaseUrl?.trim() || "http://127.0.0.1:8000").replace(/\/+$/, "");

export class ApiOfflineError extends Error {
  constructor(message = "RainCast AI backend is unreachable.") {
    super(message);
    this.name = "ApiOfflineError";
  }
}

export class ApiHttpError extends Error {
  status: number;

  constructor(status: number, message: string) {
    super(message);
    this.name = "ApiHttpError";
    this.status = status;
  }
}

export const httpClient = axios.create({
  baseURL: API_BASE_URL,
  timeout: 15_000,
  headers: {
    "Content-Type": "application/json",
  },
});

function normalizeAxiosError(err: unknown): Error {
  if (axios.isAxiosError(err)) {
    const axiosErr = err as AxiosError<{ detail?: string }>;
    if (!axiosErr.response) {
      return new ApiOfflineError(
        "Cannot connect to the RainCast AI FastAPI server. Ensure uvicorn is running on port 8000."
      );
    }
    const status = axiosErr.response.status;
    const detail =
      typeof axiosErr.response.data?.detail === "string"
        ? axiosErr.response.data.detail
        : `Request failed with HTTP ${status}`;
    return new ApiHttpError(status, detail);
  }
  return err instanceof Error ? err : new Error("Unexpected API error");
}

async function get<T>(path: string, params?: Record<string, string | number | boolean | undefined>): Promise<T> {
  try {
    const response = await httpClient.get<T>(path, { params });
    return response.data;
  } catch (err) {
    throw normalizeAxiosError(err);
  }
}

async function post<T, B>(path: string, body: B): Promise<T> {
  try {
    const response = await httpClient.post<T>(path, body);
    return response.data;
  } catch (err) {
    throw normalizeAxiosError(err);
  }
}

export const plotUrl = (plotName: string): string =>
  `${API_BASE_URL}/api/models/plots/${plotName}`;

export const weatherApi = {
  getHealth: () => get<HealthResponse>("/api/health"),

  getLocations: (onlyAvailable = false, search?: string) =>
    get<LocationsResponse>("/api/locations", {
      only_available: onlyAvailable || undefined,
      search: search?.trim() || undefined,
    }),

  getModelsOverview: () => get<ModelsOverviewResponse>("/api/models"),

  getModelsMetrics: () => get<ModelsMetricsResponse>("/api/models/metrics"),

  getModelsFeatures: () => get<FeaturesSchemaResponse>("/api/models/features"),

  getDatasetInfo: () => get<DatasetInfoResponse>("/api/dataset"),

  getHistory: (city: string, startDate?: string, endDate?: string, limit = 366) =>
    get<HistoricalObservationsResponse>("/api/history", {
      city,
      start_date: startDate || undefined,
      end_date: endDate || undefined,
      limit,
    }),

  getActualVsPredicted: (maxSamples = 500) =>
    get<ActualVsPredictedResponse>("/api/models/actual-vs-predicted", {
      max_samples: maxSamples,
    }),

  predictHistorical: (payload: HistoricalPredictionRequest) =>
    post<HistoricalPredictionResponse, HistoricalPredictionRequest>(
      "/api/predict/historical",
      payload
    ),

  predictLive: (payload: LiveMLPredictionRequest) =>
    post<LiveMLPredictionResponse, LiveMLPredictionRequest>(
      "/api/predict/live",
      payload
    ),

  getForecast: (city: string, forecastDays = 16) =>
    get<ForecastResponse>(`/api/forecast/${encodeURIComponent(city)}`, {
      forecast_days: forecastDays,
    }),

  getForecastDaily: (city: string, targetDate?: string, forecastDays = 16) =>
    get<ForecastDailyResponse>(`/api/forecast/${encodeURIComponent(city)}/daily`, {
      target_date: targetDate || undefined,
      forecast_days: forecastDays,
    }),
};
