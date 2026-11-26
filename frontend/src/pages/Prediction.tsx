import { motion } from "framer-motion";
import {
  Calendar,
  CheckCircle2,
  CloudRain,
  Cpu,
  Loader2,
  MapPin,
  Thermometer,
} from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import {
  EmptyState,
  ErrorPanel,
  HistoricalNoticeBanner,
} from "../components/common/StatusStates";
import { IndiaLeafletMap } from "../components/maps/IndiaLeafletMap";
import { ProbabilityGauge } from "../components/prediction/ProbabilityGauge";
import { weatherApi } from "../services/api";
import type {
  HistoricalObservationsResponse,
  HistoricalPredictionResponse,
  LocationItem,
} from "../types/weather";

const QUICK_DATES: Array<{ label: string; date: string }> = [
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
  const availableCities = useMemo(
    () => locations.filter((loc) => loc.has_parquet_data),
    [locations]
  );

  const activeLocation = useMemo(
    () =>
      availableCities.find((loc) => loc.name === selectedCity) ??
      availableCities[0] ??
      null,
    [availableCities, selectedCity]
  );

  const [asOfDate, setAsOfDate] = useState<string>("2024-07-15");
  const [result, setResult] = useState<HistoricalPredictionResponse | null>(null);
  const [contextHistory, setContextHistory] =
    useState<HistoricalObservationsResponse | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (activeLocation && activeLocation.name !== selectedCity) {
      onSelectCity(activeLocation.name);
    }
  }, [activeLocation, selectedCity, onSelectCity]);

  const handlePredict = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!activeLocation) return;
    setSubmitting(true);
    setError(null);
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
      setResult(response);
      setContextHistory(histRes);
      onApiStatusChange(false);
    } catch (err) {
      const message =
        err instanceof Error ? err.message : "Historical prediction request failed.";
      setError(message);
      if (err instanceof Error && err.name === "ApiOfflineError") {
        onApiStatusChange(true);
      }
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <motion.div
      initial={{ opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.25 }}
      className="mx-auto max-w-7xl space-y-6 px-4 py-6 sm:px-6 lg:px-8"
    >
      <div>
        <p className="text-xs font-semibold uppercase tracking-widest text-[#22D3EE]">
          Spatial Forecast &amp; Backtest Studio
        </p>
        <h1 className="mt-1 text-2xl font-bold tracking-tight text-[#F8FAFC]">
          Next-Day Rainfall Prediction
        </h1>
        <p className="mt-1 text-sm text-[#94A3B8]">
          Select an Indian city on the map or dropdown, choose an archived ERA5
          date, and run live XGBoost inference.
        </p>
      </div>

      <HistoricalNoticeBanner
        notice={
          result?.notice ??
          "Historical ERA5 reanalysis demonstration: features are computed strictly from archived weather observations on or before the selected as-of date. Not live weather data."
        }
      />

      {error && <ErrorPanel title="Prediction Error" message={error} />}

      <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
        <div className="space-y-5 xl:col-span-4">
          <form
            onSubmit={handlePredict}
            className="space-y-4 rounded-2xl border border-white/10 bg-[#101F33]/85 p-5 shadow-xl"
          >
            <div>
              <label
                htmlFor="city-select"
                className="block text-xs font-medium text-slate-300"
              >
                Supported City (Parquet Available)
              </label>
              <select
                id="city-select"
                value={activeLocation?.name ?? ""}
                onChange={(e) => onSelectCity(e.target.value)}
                disabled={!availableCities.length}
                className="mt-1.5 w-full rounded-xl border border-slate-700/80 bg-[#07111F] px-3 py-2.5 text-sm text-[#F8FAFC] focus:border-[#22D3EE] focus:outline-none disabled:opacity-50"
              >
                {availableCities.length === 0 ? (
                  <option value="">No Parquet cities available</option>
                ) : (
                  availableCities.map((loc) => (
                    <option key={loc.name} value={loc.name}>
                      {loc.name} ({loc.region})
                      {loc.is_trained_city ? " — Trained" : " — Unseen City"}
                    </option>
                  ))
                )}
              </select>
              {activeLocation && (
                <p className="mt-1.5 text-[11px] text-[#94A3B8]">
                  Valid as-of window: {activeLocation.min_as_of_date} to{" "}
                  {activeLocation.max_as_of_date}
                </p>
              )}
            </div>

            <div>
              <label
                htmlFor="as-of-date-input"
                className="block text-xs font-medium text-slate-300"
              >
                Historical As-Of Date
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
            </div>

            <div>
              <p className="text-[11px] font-medium text-[#94A3B8]">
                Quick Historical Dates
              </p>
              <div className="mt-2 flex flex-wrap gap-1.5">
                {QUICK_DATES.map((qd) => (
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
            </div>

            <button
              type="submit"
              disabled={submitting || !activeLocation}
              className="flex w-full items-center justify-center gap-2 rounded-xl bg-gradient-to-r from-[#22D3EE] to-[#38BDF8] px-4 py-3 text-sm font-semibold text-[#07111F] shadow-lg shadow-cyan-500/20 transition hover:brightness-110 disabled:opacity-50"
            >
              {submitting ? (
                <>
                  <Loader2 className="h-4 w-4 animate-spin" />
                  Running XGBoost Inference...
                </>
              ) : (
                <>
                  <CloudRain className="h-4 w-4" />
                  Predict Next-Day Rainfall
                </>
              )}
            </button>
          </form>

          {/* Integrated interactive city locator map */}
          <div className="overflow-hidden rounded-2xl border border-white/10 bg-[#101F33]/85 p-3">
            <div className="mb-2 flex items-center justify-between px-1 text-xs">
              <span className="flex items-center gap-1.5 font-semibold text-white">
                <MapPin className="h-3.5 w-3.5 text-[#22D3EE]" />
                City Location ({activeLocation?.name ?? selectedCity})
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
              heightClass="h-56 rounded-xl"
              showControls={false}
            />
          </div>
        </div>

        <div className="space-y-6 xl:col-span-8">
          {!result ? (
            <EmptyState
              title="Ready for Historical Inference"
              description="Select a city and historical as-of date, then click 'Predict Next-Day Rainfall' to invoke POST /api/predict/historical."
            />
          ) : (
            <>
              <div className="rounded-2xl border border-white/10 bg-[#101F33]/85 p-6 shadow-xl">
                <div className="flex flex-wrap items-start justify-between gap-3">
                  <div>
                    <h2 className="text-lg font-bold text-[#F8FAFC]">
                      {result.city} — Target Date {result.prediction_date}
                    </h2>
                    <p className="mt-0.5 text-xs text-[#94A3B8]">
                      Computed from ERA5 features as of {result.as_of_date} •{" "}
                      {result.region} ({result.latitude.toFixed(2)}°N,{" "}
                      {result.longitude.toFixed(2)}°E)
                    </p>
                  </div>
                  <span
                    className={`rounded-full px-3.5 py-1 text-xs font-semibold ${
                      result.will_rain
                        ? "border border-cyan-400/40 bg-cyan-500/15 text-[#22D3EE]"
                        : "border border-emerald-400/40 bg-emerald-500/15 text-emerald-300"
                    }`}
                  >
                    {result.classification_label} (Threshold{" "}
                    {(result.model_info.decision_threshold * 100).toFixed(0)}%)
                  </span>
                </div>

                <div className="mt-6 grid grid-cols-1 items-center gap-6 md:grid-cols-3">
                  <div className="flex justify-center rounded-xl border border-white/10 bg-[#0B1728] p-4">
                    <ProbabilityGauge
                      probabilityPct={result.rain_probability_pct}
                      thresholdPct={result.model_info.decision_threshold * 100}
                      willRain={result.will_rain}
                    />
                  </div>

                  <div className="rounded-xl border border-white/10 bg-[#0B1728] p-5">
                    <div className="flex items-center gap-2 text-xs text-[#94A3B8]">
                      <CloudRain className="h-4 w-4 text-[#38BDF8]" />
                      Predicted Precipitation
                    </div>
                    <div className="mt-3 text-3xl font-bold text-[#F8FAFC]">
                      {result.predicted_rainfall_mm.toFixed(2)}{" "}
                      <span className="text-base font-normal text-[#94A3B8]">
                        mm
                      </span>
                    </div>
                    <p className="mt-2 text-xs text-[#94A3B8]">
                      Intensity:{" "}
                      <span className="font-medium text-slate-200">
                        {result.intensity_category}
                      </span>
                    </p>
                  </div>

                  <div className="rounded-xl border border-white/10 bg-[#0B1728] p-5">
                    <div className="flex items-center gap-2 text-xs text-[#94A3B8]">
                      <CheckCircle2 className="h-4 w-4 text-emerald-400" />
                      Actual ERA5 ({result.prediction_date})
                    </div>
                    <div className="mt-3 text-3xl font-bold text-emerald-300">
                      {result.actual_next_day_rainfall_mm !== null
                        ? `${result.actual_next_day_rainfall_mm.toFixed(2)} `
                        : "N/A"}
                      {result.actual_next_day_rainfall_mm !== null && (
                        <span className="text-base font-normal text-[#94A3B8]">
                          mm
                        </span>
                      )}
                    </div>
                    <p className="mt-2 text-xs text-[#94A3B8]">
                      Observed:{" "}
                      <span className="font-medium text-slate-200">
                        {result.actual_rain_tomorrow === null
                          ? "N/A"
                          : result.actual_rain_tomorrow
                            ? "Rain (> 0.1 mm)"
                            : "No Rain"}
                      </span>
                    </p>
                  </div>
                </div>
              </div>

              {/* 30-day preceding rainfall window leading up to as_of_date */}
              {contextHistory && contextHistory.records.length > 0 && (
                <div className="rounded-2xl border border-white/10 bg-[#101F33]/85 p-5">
                  <div className="flex items-center justify-between">
                    <div>
                      <h3 className="text-sm font-semibold text-white">
                        30-Day Rainfall Context Leading Up to {result.as_of_date}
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

              <div className="grid grid-cols-1 gap-6 md:grid-cols-2">
                <div className="rounded-2xl border border-white/10 bg-[#101F33]/85 p-5">
                  <h3 className="flex items-center gap-2 text-sm font-semibold text-[#F8FAFC]">
                    <Thermometer className="h-4 w-4 text-amber-400" />
                    Observed ERA5 Conditions ({result.as_of_date})
                  </h3>
                  <div className="mt-3 grid grid-cols-2 gap-2.5 text-xs">
                    <StatRow
                      label="Mean Temp"
                      value={`${result.observed_as_of_weather.temperature_2m_mean} °C`}
                    />
                    <StatRow
                      label="Max / Min"
                      value={`${result.observed_as_of_weather.temperature_2m_max} / ${result.observed_as_of_weather.temperature_2m_min} °C`}
                    />
                    <StatRow
                      label="Humidity"
                      value={`${result.observed_as_of_weather.relative_humidity_2m_mean}%`}
                    />
                    <StatRow
                      label="Dew Point"
                      value={`${result.observed_as_of_weather.dew_point_2m_mean} °C`}
                    />
                    <StatRow
                      label="Cloud Cover"
                      value={`${result.observed_as_of_weather.cloud_cover_mean}%`}
                    />
                    <StatRow
                      label="Pressure"
                      value={`${result.observed_as_of_weather.pressure_msl_mean} hPa`}
                    />
                    <StatRow
                      label="As-Of Rain"
                      value={`${result.observed_as_of_weather.precipitation_sum} mm`}
                    />
                    <StatRow
                      label="Max Wind"
                      value={`${result.observed_as_of_weather.wind_speed_10m_max} km/h`}
                    />
                  </div>
                </div>

                <div className="rounded-2xl border border-white/10 bg-[#101F33]/85 p-5">
                  <h3 className="flex items-center gap-2 text-sm font-semibold text-[#F8FAFC]">
                    <Cpu className="h-4 w-4 text-[#22D3EE]" />
                    Model &amp; Source Details
                  </h3>
                  <div className="mt-3 space-y-2 text-xs">
                    <StatRow
                      label="Classifier"
                      value={result.model_info.classifier_model}
                    />
                    <StatRow
                      label="Regressor"
                      value={result.model_info.regressor_model}
                    />
                    <StatRow
                      label="Feature Vector"
                      value={`${result.model_info.feature_count} causal features`}
                    />
                    <StatRow
                      label="Threshold"
                      value={`${result.model_info.decision_threshold} (rain > ${result.model_info.rain_threshold_mm} mm)`}
                    />
                    <StatRow
                      label="City In Training Set"
                      value={
                        result.model_info.city_in_training_set
                          ? "Yes (encoded)"
                          : "No (unseen city -1)"
                      }
                    />
                    <StatRow label="Data Source" value={result.data_source} />
                  </div>
                </div>
              </div>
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
