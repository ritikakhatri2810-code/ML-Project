import { motion } from "framer-motion";
import {
  AlertCircle,
  Calendar,
  CheckCircle2,
  Clock,
  CloudRain,
  Cpu,
  Globe,
  History,
  Loader2,
  MapPin,
  Thermometer,
  Wind,
} from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ComposedChart,
  Line,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import {
  EmptyState,
  ErrorPanel,
  HistoricalNoticeBanner,
  LoadingPanel,
} from "../components/common/StatusStates";
import { IndiaLeafletMap } from "../components/maps/IndiaLeafletMap";
import { ProbabilityGauge } from "../components/prediction/ProbabilityGauge";
import { weatherApi } from "../services/api";
import type {
  ForecastDayItem,
  ForecastResponse,
  HistoricalObservationsResponse,
  HistoricalPredictionResponse,
  LiveMLPredictionResponse,
  LocationItem,
} from "../types/weather";

type PredictionMode = "live" | "historical";

const HISTORICAL_QUICK_DATES: Array<{ label: string; date: string }> = [
  { label: "Monsoon Peak (2024-07-15)", date: "2024-07-15" },
  { label: "NE Monsoon (2023-11-10)", date: "2023-11-10" },
  { label: "Dry Winter (2024-01-15)", date: "2024-01-15" },
  { label: "Pre-Monsoon (2025-05-20)", date: "2025-05-20" },
];

function shiftIsoDate(iso: string, deltaDays: number): string {
  const dt = new Date(`${iso}T00:00:00Z`);
  dt.setUTCDate(dt.getUTCDate() + deltaDays);
  return dt.toISOString().slice(0, 10);
}

function formatWeekday(isoDate: string): string {
  const dt = new Date(`${isoDate}T00:00:00Z`);
  return dt.toLocaleDateString("en-IN", { weekday: "short", timeZone: "UTC" });
}

function formatShortDate(isoDate: string): string {
  const dt = new Date(`${isoDate}T00:00:00Z`);
  return dt.toLocaleDateString("en-IN", { month: "short", day: "numeric", timeZone: "UTC" });
}

export function Prediction({
  locations,
  selectedCity,
  onSelectCity,
  onApiStatusChange,
}: {
  locations: LocationItem[];
  selectedCity: string;
  onSelectCity: (city: string) => void;
  onApiStatusChange: (offline: boolean) => void;
}) {
  const [mode, setMode] = useState<PredictionMode>("live");

  const selectableCities = useMemo(() => {
    if (mode === "historical") {
      return locations.filter((loc) => loc.has_parquet_data);
    }
    return locations;
  }, [locations, mode]);

  const activeLocation = useMemo(
    () =>
      selectableCities.find((loc) => loc.name === selectedCity) ??
      selectableCities[0] ??
      null,
    [selectableCities, selectedCity]
  );

  // Live & Upcoming (2026+) state
  const [liveMl, setLiveMl] = useState<LiveMLPredictionResponse | null>(null);
  const [forecast, setForecast] = useState<ForecastResponse | null>(null);
  const [selectedForecastDate, setSelectedForecastDate] = useState<string>("");
  const [loadingLive, setLoadingLive] = useState(false);
  const [liveMlError, setLiveMlError] = useState<string | null>(null);
  const [forecastError, setForecastError] = useState<string | null>(null);
  const [calendarDateError, setCalendarDateError] = useState<string | null>(null);

  // Historical backtest state
  const [asOfDate, setAsOfDate] = useState<string>("2024-07-15");
  const [histResult, setHistResult] = useState<HistoricalPredictionResponse | null>(null);
  const [contextHistory, setContextHistory] =
    useState<HistoricalObservationsResponse | null>(null);
  const [submittingHist, setSubmittingHist] = useState(false);
  const [histError, setHistError] = useState<string | null>(null);

  useEffect(() => {
    if (activeLocation && activeLocation.name !== selectedCity) {
      onSelectCity(activeLocation.name);
    }
  }, [activeLocation, selectedCity, onSelectCity]);

  const fetchLiveAndForecast = async (cityName: string) => {
    setLoadingLive(true);
    setLiveMlError(null);
    setForecastError(null);
    setCalendarDateError(null);

    const [mlSettled, fcSettled] = await Promise.allSettled([
      weatherApi.predictLive({ city: cityName }),
      weatherApi.getForecast(cityName, 16),
    ]);

    let anyOffline = false;
    if (mlSettled.status === "fulfilled") {
      setLiveMl(mlSettled.value);
    } else {
      setLiveMl(null);
      const err = mlSettled.reason;
      setLiveMlError(err instanceof Error ? err.message : "Live ML inference failed.");
      if (err instanceof Error && err.name === "ApiOfflineError") anyOffline = true;
    }

    if (fcSettled.status === "fulfilled") {
      setForecast(fcSettled.value);
      setSelectedForecastDate(fcSettled.value.days[0]?.date ?? "");
    } else {
      setForecast(null);
      const err = fcSettled.reason;
      setForecastError(err instanceof Error ? err.message : "Forecast provider unavailable.");
      if (err instanceof Error && err.name === "ApiOfflineError") anyOffline = true;
    }

    onApiStatusChange(anyOffline);
    setLoadingLive(false);
  };

  useEffect(() => {
    if (mode === "live" && activeLocation) {
      void fetchLiveAndForecast(activeLocation.name);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [mode, activeLocation?.name]);

  const selectedForecastDay: ForecastDayItem | null = useMemo(() => {
    if (!forecast?.days.length) return null;
    return (
      forecast.days.find((d) => d.date === selectedForecastDate) ??
      forecast.days[0]
    );
  }, [forecast, selectedForecastDate]);

  const handleForecastDatePick = (picked: string) => {
    setSelectedForecastDate(picked);
    if (!forecast) return;
    if (picked < forecast.start_date || picked > forecast.end_date) {
      setCalendarDateError(
        `Date ${picked} is outside the available 16-day forecast horizon (${forecast.start_date} to ${forecast.end_date}).`
      );
    } else {
      setCalendarDateError(null);
    }
  };

  const handleHistoricalSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!activeLocation) return;
    setSubmittingHist(true);
    setHistError(null);
    try {
      const startWindow = shiftIsoDate(asOfDate, -29);
      const minDate = activeLocation.min_date ?? "2010-01-01";
      const safeStart = startWindow < minDate ? minDate : startWindow;

      const [response, histRes] = await Promise.all([
        weatherApi.predictHistorical({
          city: activeLocation.name,
          as_of_date: asOfDate,
        }),
        weatherApi.getHistory(activeLocation.name, safeStart, asOfDate, 31),
      ]);
      setHistResult(response);
      setContextHistory(histRes);
      onApiStatusChange(false);
    } catch (err) {
      const message =
        err instanceof Error ? err.message : "Historical prediction request failed.";
      setHistError(message);
      if (err instanceof Error && err.name === "ApiOfflineError") {
        onApiStatusChange(true);
      }
    } finally {
      setSubmittingHist(false);
    }
  };

  return (
    <motion.div
      initial={{ opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.25 }}
      className="mx-auto max-w-7xl space-y-6 px-4 py-6 sm:px-6 lg:px-8"
    >
      <div className="flex flex-col gap-4 sm:flex-row sm:items-end sm:justify-between">
        <div>
          <p className="text-xs font-semibold uppercase tracking-widest text-[#22D3EE]">
            Dual-Source Rainfall Intelligence
          </p>
          <h1 className="mt-1 text-2xl font-bold tracking-tight text-[#F8FAFC]">
            Rainfall Forecast &amp; Prediction Studio
          </h1>
          <p className="mt-1 text-sm text-[#94A3B8]">
            Compare RainCast AI&apos;s next-day XGBoost ML inference with live 16-day
            Open-Meteo forecasts, or run historical ERA5 backtests (2010–2025).
          </p>
        </div>

        <div className="inline-flex rounded-2xl border border-white/10 bg-[#0B1728] p-1">
          <button
            type="button"
            onClick={() => setMode("live")}
            className={`inline-flex items-center gap-2 rounded-xl px-4 py-2 text-xs font-semibold transition ${
              mode === "live"
                ? "bg-gradient-to-r from-[#22D3EE] to-[#38BDF8] text-[#07111F] shadow"
                : "text-slate-300 hover:text-white"
            }`}
          >
            <Globe className="h-3.5 w-3.5" />
            Live &amp; 16-Day Forecast (2026+)
          </button>
          <button
            type="button"
            onClick={() => setMode("historical")}
            className={`inline-flex items-center gap-2 rounded-xl px-4 py-2 text-xs font-semibold transition ${
              mode === "historical"
                ? "bg-gradient-to-r from-[#22D3EE] to-[#38BDF8] text-[#07111F] shadow"
                : "text-slate-300 hover:text-white"
            }`}
          >
            <History className="h-3.5 w-3.5" />
            Historical ERA5 Backtest
          </button>
        </div>
      </div>

      <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
        {/* Left column: city selector, mode-specific controls, and interactive map */}
        <div className="space-y-5 xl:col-span-4">
          <div className="space-y-4 rounded-2xl border border-white/10 bg-[#101F33]/85 p-5 shadow-xl">
            <div>
              <label
                htmlFor="city-select"
                className="block text-xs font-medium text-slate-300"
              >
                Select Indian City ({selectableCities.length} available)
              </label>
              <select
                id="city-select"
                value={activeLocation?.name ?? ""}
                onChange={(e) => onSelectCity(e.target.value)}
                disabled={!selectableCities.length}
                className="mt-1.5 w-full rounded-xl border border-slate-700/80 bg-[#07111F] px-3 py-2.5 text-sm text-[#F8FAFC] focus:border-[#22D3EE] focus:outline-none disabled:opacity-50"
              >
                {selectableCities.map((loc) => (
                  <option key={loc.name} value={loc.name}>
                    {loc.name} ({loc.region})
                    {loc.is_trained_city ? " — Trained" : ""}
                  </option>
                ))}
              </select>
            </div>

            {mode === "live" ? (
              <div className="space-y-4">
                <div>
                  <label
                    htmlFor="forecast-date-picker"
                    className="block text-xs font-medium text-slate-300"
                  >
                    Inspect Forecast Date (16-Day Horizon)
                  </label>
                  <div className="relative mt-1.5">
                    <Calendar className="pointer-events-none absolute left-3 top-3 h-4 w-4 text-slate-400" />
                    <input
                      id="forecast-date-picker"
                      type="date"
                      value={selectedForecastDate}
                      min={forecast?.start_date}
                      max={forecast?.end_date}
                      onChange={(e) => handleForecastDatePick(e.target.value)}
                      className="w-full rounded-xl border border-slate-700/80 bg-[#07111F] py-2.5 pl-9 pr-3 text-sm text-[#F8FAFC] focus:border-[#22D3EE] focus:outline-none"
                    />
                  </div>
                  {forecast && (
                    <p className="mt-1.5 text-[11px] text-[#94A3B8]">
                      Available horizon: {forecast.start_date} to {forecast.end_date} (
                      {forecast.forecast_days} days)
                    </p>
                  )}
                  {calendarDateError && (
                    <p className="mt-1.5 text-xs text-rose-300">{calendarDateError}</p>
                  )}
                </div>

                <button
                  type="button"
                  disabled={loadingLive || !activeLocation}
                  onClick={() =>
                    activeLocation && void fetchLiveAndForecast(activeLocation.name)
                  }
                  className="flex w-full items-center justify-center gap-2 rounded-xl bg-gradient-to-r from-[#22D3EE] to-[#38BDF8] px-4 py-3 text-sm font-semibold text-[#07111F] shadow-lg shadow-cyan-500/20 transition hover:brightness-110 disabled:opacity-50"
                >
                  {loadingLive ? (
                    <>
                      <Loader2 className="h-4 w-4 animate-spin" />
                      Refreshing Live ML &amp; Forecast...
                    </>
                  ) : (
                    <>
                      <CloudRain className="h-4 w-4" />
                      Refresh Live ML &amp; 16-Day Forecast
                    </>
                  )}
                </button>
              </div>
            ) : (
              <form onSubmit={handleHistoricalSubmit} className="space-y-4">
                <div>
                  <label
                    htmlFor="as-of-date-input"
                    className="block text-xs font-medium text-slate-300"
                  >
                    Historical As-Of Date (2010–2025)
                  </label>
                  <div className="relative mt-1.5">
                    <Calendar className="pointer-events-none absolute left-3 top-3 h-4 w-4 text-slate-400" />
                    <input
                      id="as-of-date-input"
                      type="date"
                      value={asOfDate}
                      min={activeLocation?.min_as_of_date ?? undefined}
                      max={activeLocation?.max_as_of_date ?? undefined}
                      onChange={(e) => setAsOfDate(e.target.value)}
                      className="w-full rounded-xl border border-slate-700/80 bg-[#07111F] py-2.5 pl-9 pr-3 text-sm text-[#F8FAFC] focus:border-[#22D3EE] focus:outline-none"
                      required
                    />
                  </div>
                  {activeLocation && (
                    <p className="mt-1.5 text-[11px] text-[#94A3B8]">
                      Valid ERA5 window: {activeLocation.min_as_of_date} to{" "}
                      {activeLocation.max_as_of_date}
                    </p>
                  )}
                </div>

                <div className="flex flex-wrap gap-1.5">
                  {HISTORICAL_QUICK_DATES.map((qd) => (
                    <button
                      key={qd.date}
                      type="button"
                      onClick={() => setAsOfDate(qd.date)}
                      className={`rounded-lg border px-2.5 py-1 text-[11px] transition ${
                        asOfDate === qd.date
                          ? "border-[#22D3EE]/60 bg-cyan-400/15 text-cyan-200"
                          : "border-slate-700/80 bg-[#07111F] text-slate-300 hover:border-slate-600"
                      }`}
                    >
                      {qd.label}
                    </button>
                  ))}
                </div>

                <button
                  type="submit"
                  disabled={submittingHist || !activeLocation}
                  className="flex w-full items-center justify-center gap-2 rounded-xl bg-gradient-to-r from-[#22D3EE] to-[#38BDF8] px-4 py-3 text-sm font-semibold text-[#07111F] shadow-lg shadow-cyan-500/20 transition hover:brightness-110 disabled:opacity-50"
                >
                  {submittingHist ? (
                    <>
                      <Loader2 className="h-4 w-4 animate-spin" />
                      Running Historical XGBoost...
                    </>
                  ) : (
                    <>
                      <History className="h-4 w-4" />
                      Predict Historical Next-Day Rain
                    </>
                  )}
                </button>
              </form>
            )}
          </div>

          <div className="overflow-hidden rounded-2xl border border-white/10 bg-[#101F33]/85 p-3">
            <div className="mb-2 flex items-center justify-between px-1 text-xs">
              <span className="flex items-center gap-1.5 font-semibold text-white">
                <MapPin className="h-3.5 w-3.5 text-[#22D3EE]" />
                {activeLocation?.name ?? selectedCity}
              </span>
              <span className="font-mono text-[11px] text-slate-400">
                {activeLocation
                  ? `${activeLocation.latitude.toFixed(2)}°N, ${activeLocation.longitude.toFixed(2)}°E`
                  : ""}
              </span>
            </div>
            <IndiaLeafletMap
              locations={locations}
              selectedCity={activeLocation?.name ?? selectedCity}
              onSelectCity={onSelectCity}
              showAllSupported={mode === "live"}
              heightClass="h-56 rounded-xl"
              showControls={false}
            />
          </div>
        </div>

        {/* Right column */}
        <div className="space-y-6 xl:col-span-8">
          {mode === "live" ? (
            <>
              {/* SOURCE A: RainCast AI XGBoost Next-Day ML Prediction */}
              <section className="rounded-2xl border border-cyan-500/35 bg-gradient-to-br from-[#101F33] to-[#0B1728] p-6 shadow-xl">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <Cpu className="h-5 w-5 text-[#22D3EE]" />
                    <h2 className="text-base font-bold text-white">
                      RainCast AI ML Prediction (Next-Day Only)
                    </h2>
                  </div>
                  <span className="rounded-full border border-cyan-400/40 bg-cyan-400/15 px-3 py-0.5 text-[11px] font-semibold text-[#22D3EE]">
                    XGBOOST MODEL OUTPUT
                  </span>
                </div>

                {loadingLive && !liveMl ? (
                  <div className="mt-4">
                    <LoadingPanel label="Fetching latest 16-day observations & running 69-feature XGBoost inference..." />
                  </div>
                ) : liveMlError ? (
                  <div className="mt-4">
                    <ErrorPanel
                      title="Live Next-Day ML Prediction Unavailable"
                      message={liveMlError}
                      onRetry={() =>
                        activeLocation && void fetchLiveAndForecast(activeLocation.name)
                      }
                    />
                  </div>
                ) : liveMl ? (
                  <div className="mt-5 space-y-4">
                    <div className="grid grid-cols-1 items-center gap-5 md:grid-cols-3">
                      <div className="flex justify-center rounded-xl border border-white/10 bg-[#07111F]/80 p-4">
                        <ProbabilityGauge
                          probabilityPct={liveMl.rain_probability_pct}
                          thresholdPct={liveMl.model_info.decision_threshold * 100}
                          willRain={liveMl.will_rain}
                        />
                      </div>

                      <div className="rounded-xl border border-white/10 bg-[#07111F]/80 p-4">
                        <div className="text-xs text-[#94A3B8]">
                          XGBoost Predicted Rain ({liveMl.prediction_date})
                        </div>
                        <div className="mt-2 text-3xl font-bold text-white">
                          {liveMl.predicted_rainfall_mm.toFixed(2)}{" "}
                          <span className="text-base font-normal text-slate-400">mm</span>
                        </div>
                        <div className="mt-2 text-xs text-slate-300">
                          Classification:{" "}
                          <span className="font-semibold text-[#22D3EE]">
                            {liveMl.classification_label}
                          </span>{" "}
                          • {liveMl.intensity_category}
                        </div>
                      </div>

                      <div className="space-y-2 rounded-xl border border-white/10 bg-[#07111F]/80 p-4 text-xs">
                        <div className="flex justify-between">
                          <span className="text-[#94A3B8]">As-Of Observations</span>
                          <span className="font-mono text-white">{liveMl.as_of_date}</span>
                        </div>
                        <div className="flex justify-between">
                          <span className="text-[#94A3B8]">Target Date (t+1)</span>
                          <span className="font-mono text-[#22D3EE]">
                            {liveMl.prediction_date}
                          </span>
                        </div>
                        <div className="flex justify-between">
                          <span className="text-[#94A3B8]">Feature Schema</span>
                          <span className="font-mono text-white">
                            {liveMl.model_info.feature_count} features
                          </span>
                        </div>
                        <div className="flex justify-between">
                          <span className="text-[#94A3B8]">City Training Status</span>
                          <span className="font-mono text-emerald-300">
                            {liveMl.model_info.city_in_training_set
                              ? "Trained"
                              : "Unseen (-1)"}
                          </span>
                        </div>
                      </div>
                    </div>

                    <div className="flex items-start gap-2.5 rounded-xl border border-amber-500/25 bg-amber-500/5 px-3.5 py-2.5 text-xs text-amber-100/90">
                      <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-amber-400" />
                      <div>
                        <strong>Scope &amp; Input Provenance:</strong>{" "}
                        {liveMl.compatibility_notice} {liveMl.horizon_limitation}
                      </div>
                    </div>
                  </div>
                ) : (
                  <EmptyState
                    title="No live ML prediction yet"
                    description="Select a city to run next-day XGBoost inference."
                  />
                )}
              </section>

              {/* SOURCE B: Open-Meteo Extended 16-Day Weather Forecast (Provider) */}
              <section className="rounded-2xl border border-blue-500/30 bg-[#101F33]/85 p-6 shadow-xl">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <div className="flex items-center gap-2">
                      <Globe className="h-5 w-5 text-[#38BDF8]" />
                      <h2 className="text-base font-bold text-white">
                        Extended 16-Day Weather Forecast (Provider)
                      </h2>
                    </div>
                    {forecast && (
                      <p className="mt-1 flex items-center gap-2 text-xs text-[#94A3B8]">
                        <span>Source: {forecast.provider}</span>
                        <span>•</span>
                        <span className="inline-flex items-center gap-1">
                          <Clock className="h-3 w-3" />
                          Updated: {forecast.fetched_at_utc.replace("T", " ").slice(0, 19)} UTC
                          {forecast.cached ? " (cached)" : ""}
                        </span>
                      </p>
                    )}
                  </div>
                  <span className="rounded-full border border-blue-400/40 bg-blue-500/15 px-3 py-0.5 text-[11px] font-semibold text-blue-200">
                    OPEN-METEO PROVIDER • NOT XGBOOST
                  </span>
                </div>

                {loadingLive && !forecast ? (
                  <div className="mt-4">
                    <LoadingPanel label="Loading 16-day Open-Meteo forecast calendar..." />
                  </div>
                ) : forecastError ? (
                  <div className="mt-4">
                    <ErrorPanel
                      title="Open-Meteo Forecast Provider Unavailable"
                      message={forecastError}
                      onRetry={() =>
                        activeLocation && void fetchLiveAndForecast(activeLocation.name)
                      }
                    />
                  </div>
                ) : forecast?.days?.length ? (
                  <div className="mt-5 space-y-5">
                    {/* Selected day detail card */}
                    {selectedForecastDay && !calendarDateError && (
                      <div className="grid grid-cols-2 gap-3 rounded-xl border border-blue-400/25 bg-[#0B1728] p-4 sm:grid-cols-5">
                        <div>
                          <div className="text-[11px] text-[#94A3B8]">Selected Date</div>
                          <div className="mt-1 font-mono text-sm font-bold text-white">
                            {selectedForecastDay.date}
                          </div>
                          <div className="text-[11px] text-[#38BDF8]">
                            {selectedForecastDay.weather_condition}
                          </div>
                        </div>
                        <div>
                          <div className="text-[11px] text-[#94A3B8]">Rain Probability</div>
                          <div className="mt-1 font-mono text-lg font-bold text-[#22D3EE]">
                            {selectedForecastDay.precipitation_probability_max ?? "—"}%
                          </div>
                        </div>
                        <div>
                          <div className="text-[11px] text-[#94A3B8]">Expected Rain</div>
                          <div className="mt-1 font-mono text-lg font-bold text-white">
                            {selectedForecastDay.precipitation_sum ?? "—"} mm
                          </div>
                        </div>
                        <div>
                          <div className="text-[11px] text-[#94A3B8]">Temp (Min / Max)</div>
                          <div className="mt-1 font-mono text-sm font-semibold text-amber-200">
                            {selectedForecastDay.temperature_2m_min ?? "—"}° /{" "}
                            {selectedForecastDay.temperature_2m_max ?? "—"}°C
                          </div>
                        </div>
                        <div>
                          <div className="text-[11px] text-[#94A3B8]">Humidity / Wind</div>
                          <div className="mt-1 flex items-center gap-2 font-mono text-xs text-slate-200">
                            <span>{selectedForecastDay.relative_humidity_2m_mean ?? "—"}%</span>
                            <span>•</span>
                            <span className="inline-flex items-center gap-1">
                              <Wind className="h-3 w-3 text-slate-400" />
                              {selectedForecastDay.wind_speed_10m_max ?? "—"} km/h
                            </span>
                          </div>
                        </div>
                      </div>
                    )}

                    {/* 16-Day Interactive Forecast Calendar Grid */}
                    <div>
                      <h3 className="mb-2.5 text-xs font-semibold uppercase tracking-wider text-slate-300">
                        16-Day Forecast Calendar ({forecast.start_date} to {forecast.end_date})
                      </h3>
                      <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-4">
                        {forecast.days.map((day) => {
                          const isSelected = day.date === selectedForecastDay?.date;
                          const rainy = (day.precipitation_sum ?? 0) > 0.1 || (day.precipitation_probability_max ?? 0) >= 50;
                          return (
                            <button
                              key={day.date}
                              type="button"
                              onClick={() => handleForecastDatePick(day.date)}
                              className={`rounded-xl border p-3 text-left transition ${
                                isSelected
                                  ? "border-[#22D3EE] bg-cyan-500/15 shadow-lg shadow-cyan-500/10"
                                  : "border-white/10 bg-[#0B1728]/85 hover:border-white/25"
                              }`}
                            >
                              <div className="flex items-center justify-between text-[11px]">
                                <span className="font-semibold text-white">
                                  {formatWeekday(day.date)}, {formatShortDate(day.date)}
                                </span>
                                <span
                                  className={`font-mono font-semibold ${
                                    rainy ? "text-[#22D3EE]" : "text-slate-400"
                                  }`}
                                >
                                  {day.precipitation_probability_max ?? "—"}%
                                </span>
                              </div>
                              <div className="mt-1.5 truncate text-[11px] text-[#94A3B8]">
                                {day.weather_condition}
                              </div>
                              <div className="mt-2 flex items-center justify-between font-mono text-xs">
                                <span className="text-white">
                                  {day.precipitation_sum ?? 0} mm
                                </span>
                                <span className="text-[11px] text-amber-200/90">
                                  {day.temperature_2m_min ?? "—"}° /{" "}
                                  {day.temperature_2m_max ?? "—"}°
                                </span>
                              </div>
                            </button>
                          );
                        })}
                      </div>
                    </div>

                    {/* 16-Day Precipitation & Probability Chart */}
                    <div className="rounded-xl border border-white/10 bg-[#0B1728]/80 p-4">
                      <h3 className="text-xs font-semibold text-slate-200">
                        16-Day Rainfall Probability &amp; Precipitation Volume
                      </h3>
                      <div className="mt-3 h-52 w-full">
                        <ResponsiveContainer width="100%" height="100%">
                          <ComposedChart data={forecast.days}>
                            <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                            <XAxis dataKey="date" stroke="#94A3B8" fontSize={10} minTickGap={16} />
                            <YAxis yAxisId="mm" stroke="#38BDF8" fontSize={10} unit=" mm" />
                            <YAxis
                              yAxisId="prob"
                              orientation="right"
                              stroke="#22D3EE"
                              fontSize={10}
                              domain={[0, 100]}
                              unit="%"
                            />
                            <Tooltip
                              contentStyle={{
                                backgroundColor: "#0B1728",
                                borderColor: "#172B45",
                                borderRadius: "10px",
                                color: "#F8FAFC",
                              }}
                            />
                            <Bar
                              yAxisId="mm"
                              dataKey="precipitation_sum"
                              name="Expected Rain (mm)"
                              fill="#38BDF8"
                              radius={[4, 4, 0, 0]}
                            />
                            <Line
                              yAxisId="prob"
                              type="monotone"
                              dataKey="precipitation_probability_max"
                              name="Rain Probability (%)"
                              stroke="#22D3EE"
                              strokeWidth={2}
                              dot={{ r: 2.5 }}
                            />
                          </ComposedChart>
                        </ResponsiveContainer>
                      </div>
                    </div>
                  </div>
                ) : (
                  <EmptyState
                    title="No forecast data available"
                    description="Open-Meteo returned no daily entries."
                  />
                )}
              </section>
            </>
          ) : (
            /* HISTORICAL BACKTEST MODE (2010-2025) */
            <>
              <HistoricalNoticeBanner
                notice={
                  histResult?.notice ??
                  "Historical ERA5 reanalysis demonstration: features are computed strictly from archived weather observations on or before the selected as-of date. Not live weather data."
                }
              />

              {histError && <ErrorPanel title="Historical Prediction Error" message={histError} />}

              {!histResult ? (
                <EmptyState
                  title="Ready for Historical Backtest"
                  description="Select a Parquet-ready city and historical as-of date (2010–2025), then click 'Predict Historical Next-Day Rain'."
                />
              ) : (
                <>
                  <div className="rounded-2xl border border-white/10 bg-[#101F33]/85 p-6 shadow-xl">
                    <div className="flex flex-wrap items-start justify-between gap-3">
                      <div>
                        <h2 className="text-lg font-bold text-[#F8FAFC]">
                          {histResult.city} — Target Date {histResult.prediction_date}
                        </h2>
                        <p className="mt-0.5 text-xs text-[#94A3B8]">
                          Computed from ERA5 features as of {histResult.as_of_date} •{" "}
                          {histResult.region}
                        </p>
                      </div>
                      <span
                        className={`rounded-full px-3.5 py-1 text-xs font-semibold ${
                          histResult.will_rain
                            ? "border border-cyan-400/40 bg-cyan-500/15 text-[#22D3EE]"
                            : "border border-emerald-400/40 bg-emerald-500/15 text-emerald-300"
                        }`}
                      >
                        {histResult.classification_label} (Threshold{" "}
                        {(histResult.model_info.decision_threshold * 100).toFixed(0)}%)
                      </span>
                    </div>

                    <div className="mt-6 grid grid-cols-1 items-center gap-6 md:grid-cols-3">
                      <div className="flex justify-center rounded-xl border border-white/10 bg-[#0B1728] p-4">
                        <ProbabilityGauge
                          probabilityPct={histResult.rain_probability_pct}
                          thresholdPct={histResult.model_info.decision_threshold * 100}
                          willRain={histResult.will_rain}
                        />
                      </div>

                      <div className="rounded-xl border border-white/10 bg-[#0B1728] p-5">
                        <div className="flex items-center gap-2 text-xs text-[#94A3B8]">
                          <CloudRain className="h-4 w-4 text-[#38BDF8]" />
                          Predicted Precipitation
                        </div>
                        <div className="mt-3 text-3xl font-bold text-[#F8FAFC]">
                          {histResult.predicted_rainfall_mm.toFixed(2)}{" "}
                          <span className="text-base font-normal text-[#94A3B8]">mm</span>
                        </div>
                        <p className="mt-2 text-xs text-[#94A3B8]">
                          Intensity:{" "}
                          <span className="font-medium text-slate-200">
                            {histResult.intensity_category}
                          </span>
                        </p>
                      </div>

                      <div className="rounded-xl border border-white/10 bg-[#0B1728] p-5">
                        <div className="flex items-center gap-2 text-xs text-[#94A3B8]">
                          <CheckCircle2 className="h-4 w-4 text-emerald-400" />
                          Actual ERA5 ({histResult.prediction_date})
                        </div>
                        <div className="mt-3 text-3xl font-bold text-emerald-300">
                          {histResult.actual_next_day_rainfall_mm !== null
                            ? `${histResult.actual_next_day_rainfall_mm.toFixed(2)} `
                            : "N/A"}
                          {histResult.actual_next_day_rainfall_mm !== null && (
                            <span className="text-base font-normal text-[#94A3B8]">mm</span>
                          )}
                        </div>
                        <p className="mt-2 text-xs text-[#94A3B8]">
                          Observed:{" "}
                          <span className="font-medium text-slate-200">
                            {histResult.actual_rain_tomorrow === null
                              ? "N/A"
                              : histResult.actual_rain_tomorrow
                                ? "Rain (> 0.1 mm)"
                                : "No Rain"}
                          </span>
                        </p>
                      </div>
                    </div>
                  </div>

                  {contextHistory && contextHistory.records.length > 0 && (
                    <div className="rounded-2xl border border-white/10 bg-[#101F33]/85 p-5">
                      <div className="flex items-center justify-between">
                        <div>
                          <h3 className="text-sm font-semibold text-white">
                            30-Day Rainfall Context Leading Up to {histResult.as_of_date}
                          </h3>
                          <p className="text-xs text-[#94A3B8]">
                            Actual ERA5 precipitation feeding lag &amp; rolling features
                          </p>
                        </div>
                        <span className="font-mono text-xs text-[#22D3EE]">
                          {contextHistory.summary.total_precipitation_mm} mm window
                        </span>
                      </div>
                      <div className="mt-3 h-40 w-full">
                        <ResponsiveContainer width="100%" height="100%">
                          <BarChart data={contextHistory.records}>
                            <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                            <XAxis dataKey="date" stroke="#94A3B8" fontSize={10} minTickGap={18} />
                            <YAxis stroke="#94A3B8" fontSize={10} unit=" mm" />
                            <Tooltip
                              contentStyle={{
                                backgroundColor: "#0B1728",
                                borderColor: "#172B45",
                                borderRadius: "10px",
                                color: "#F8FAFC",
                              }}
                            />
                            <Bar
                              dataKey="precipitation_sum"
                              name="Observed Rain (mm)"
                              fill="#22D3EE"
                              radius={[4, 4, 0, 0]}
                            />
                          </BarChart>
                        </ResponsiveContainer>
                      </div>
                    </div>
                  )}

                  <div className="rounded-2xl border border-white/10 bg-[#101F33]/85 p-5">
                    <h3 className="flex items-center gap-2 text-sm font-semibold text-[#F8FAFC]">
                      <Thermometer className="h-4 w-4 text-amber-400" />
                      Observed ERA5 Conditions ({histResult.as_of_date})
                    </h3>
                    <div className="mt-3 grid grid-cols-2 gap-2.5 text-xs sm:grid-cols-4">
                      <StatRow
                        label="Mean Temp"
                        value={`${histResult.observed_as_of_weather.temperature_2m_mean} °C`}
                      />
                      <StatRow
                        label="Humidity"
                        value={`${histResult.observed_as_of_weather.relative_humidity_2m_mean}%`}
                      />
                      <StatRow
                        label="Pressure"
                        value={`${histResult.observed_as_of_weather.pressure_msl_mean} hPa`}
                      />
                      <StatRow
                        label="As-Of Rain"
                        value={`${histResult.observed_as_of_weather.precipitation_sum} mm`}
                      />
                    </div>
                  </div>
                </>
              )}
            </>
          )}
        </div>
      </div>
    </motion.div>
  );
}

function StatRow({ label, value }: { label: string; value: string }) {
  return (
    <div className="flex items-center justify-between gap-2 rounded-lg border border-white/10 bg-[#0B1728] px-3 py-2">
      <span className="text-[#94A3B8]">{label}</span>
      <span className="truncate font-mono text-[#F8FAFC]">{value}</span>
    </div>
  );
}
