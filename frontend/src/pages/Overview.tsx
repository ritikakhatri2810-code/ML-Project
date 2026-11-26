import { AnimatePresence, motion } from "framer-motion";
import {
  ArrowRight,
  Calendar,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  CloudRain,
  Droplets,
  Gauge,
  Loader2,
  MapPin,
  Search,
  Thermometer,
  X,
} from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { useNavigate } from "react-router-dom";
import {
  Area,
  AreaChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
} from "recharts";
import {
  ErrorPanel,
  LoadingPanel,
} from "../components/common/StatusStates";
import { IndiaLeafletMap } from "../components/maps/IndiaLeafletMap";
import { ProbabilityGauge } from "../components/prediction/ProbabilityGauge";
import { weatherApi } from "../services/api";
import type {
  DatasetInfoResponse,
  HealthResponse,
  HistoricalObservationsResponse,
  HistoricalPredictionResponse,
  LocationItem,
  ModelsMetricsResponse,
} from "../types/weather";

export function Overview({
  health,
  locations,
  metrics,
  dataset,
  selectedCity,
  onSelectCity,
  loading,
  error,
  onRetry,
}: {
  health: HealthResponse | null;
  locations: LocationItem[];
  metrics: ModelsMetricsResponse | null;
  dataset: DatasetInfoResponse | null;
  selectedCity: string;
  onSelectCity: (city: string) => void;
  loading: boolean;
  error: string | null;
  onRetry: () => void;
}) {
  const navigate = useNavigate();
  const [searchQuery, setSearchQuery] = useState("");
  const [searchFocused, setSearchFocused] = useState(false);
  const [panelCollapsed, setPanelCollapsed] = useState(false);
  const [asOfDate, setAsOfDate] = useState("2024-07-15");

  const [prediction, setPrediction] =
    useState<HistoricalPredictionResponse | null>(null);
  const [predicting, setPredicting] = useState(false);
  const [predictError, setPredictError] = useState<string | null>(null);

  const [recentHistory, setRecentHistory] =
    useState<HistoricalObservationsResponse | null>(null);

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

  const searchMatches = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    if (!q) return availableCities.slice(0, 8);
    return availableCities
      .filter(
        (loc) =>
          loc.name.toLowerCase().includes(q) ||
          loc.region.toLowerCase().includes(q)
      )
      .slice(0, 8);
  }, [availableCities, searchQuery]);

  const trainedQuickCities = useMemo(
    () => availableCities.filter((loc) => loc.is_trained_city).slice(0, 6),
    [availableCities]
  );

  useEffect(() => {
    if (!activeLocation) return;
    let cancelled = false;
    setPrediction(null);
    setPredictError(null);
    weatherApi
      .getHistory(activeLocation.name, "2025-12-01", "2025-12-31", 31)
      .then((res) => {
        if (!cancelled) setRecentHistory(res);
      })
      .catch(() => {
        if (!cancelled) setRecentHistory(null);
      });
    return () => {
      cancelled = true;
    };
  }, [activeLocation]);

  const handleCityPick = (cityName: string) => {
    onSelectCity(cityName);
    setSearchQuery("");
    setSearchFocused(false);
    setPanelCollapsed(false);
  };

  const handleQuickPredict = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!activeLocation) return;
    setPredicting(true);
    setPredictError(null);
    try {
      const res = await weatherApi.predictHistorical({
        city: activeLocation.name,
        as_of_date: asOfDate,
      });
      setPrediction(res);
    } catch (err) {
      setPredictError(
        err instanceof Error ? err.message : "Prediction failed."
      );
    } finally {
      setPredicting(false);
    }
  };

  if (loading && !locations.length) {
    return (
      <div className="mx-auto max-w-6xl p-6">
        <LoadingPanel label="Loading RainCast AI geospatial engine..." />
      </div>
    );
  }

  if (error && !locations.length) {
    return (
      <div className="mx-auto max-w-6xl p-6">
        <ErrorPanel message={error} onRetry={onRetry} />
      </div>
    );
  }

  const cls = metrics?.classification_report?.test_metrics;
  const reg = metrics?.regression_report?.test_metrics;

  return (
    <div className="relative h-[calc(100vh-4rem)] min-h-[640px] w-full overflow-hidden bg-[#07111F]">
      {/* Full-bleed Google Maps style interactive canvas */}
      <IndiaLeafletMap
        locations={locations}
        selectedCity={activeLocation?.name ?? selectedCity}
        onSelectCity={(city) => {
          onSelectCity(city);
          setPanelCollapsed(false);
        }}
        onInspectCity={(city) => {
          onSelectCity(city);
          navigate("/predict");
        }}
        defaultLayer="street"
        heightClass="h-full w-full"
        bottomLeftOffsetClass="bottom-5 left-4 lg:left-[416px]"
      />

      {/* Top-right floating real ML badge & historical disclaimer */}
      <div className="pointer-events-none absolute right-4 top-4 z-[450] hidden flex-col items-end gap-2 md:flex">
        <div className="pointer-events-auto flex items-center gap-2 rounded-2xl border border-white/15 bg-[#07111F]/88 px-3.5 py-2 text-xs shadow-xl backdrop-blur-xl">
          <Gauge className="h-4 w-4 text-[#22D3EE]" />
          <span className="font-semibold text-white">
            {cls ? `${(cls.accuracy * 100).toFixed(2)}% Acc` : "Model Ready"}
          </span>
          <span className="text-slate-500">•</span>
          <span className="text-[#38BDF8]">
            {cls?.roc_auc ? `AUC ${cls.roc_auc.toFixed(4)}` : "ERA5"}
          </span>
          <span className="text-slate-500">•</span>
          <span className="text-slate-300">
            {reg ? `MAE ${reg.mae_mm.toFixed(2)} mm` : ""}
          </span>
          <button
            type="button"
            onClick={() => navigate("/performance")}
            className="ml-1 rounded-lg bg-white/10 px-2 py-0.5 text-[11px] font-medium text-[#22D3EE] transition hover:bg-white/20"
          >
            Details
          </button>
        </div>

        <div className="rounded-xl border border-cyan-500/30 bg-[#07111F]/85 px-3 py-1 text-[11px] text-cyan-200 shadow-lg backdrop-blur-md">
          Historical ERA5 Backtest ({dataset?.historical_period ?? "2010–2025"}) •{" "}
          {health?.trained_cities_count ?? 9} Trained /{" "}
          {availableCities.length} Parquet Cities
        </div>
      </div>

      {/* Top-left floating Google-Maps-style Search & Place Drawer */}
      <div className="pointer-events-none absolute left-3 right-3 top-3 z-[500] flex max-h-[calc(100%-2rem)] flex-col gap-2.5 sm:left-4 sm:right-auto sm:top-4 sm:w-[392px]">
        {/* Search Pill */}
        <div className="pointer-events-auto relative">
          <div className="flex items-center gap-2 rounded-2xl border border-white/15 bg-[#0B1728]/95 px-3.5 py-2.5 shadow-2xl shadow-black/50 backdrop-blur-xl focus-within:border-[#22D3EE]/60">
            <Search className="h-4 w-4 shrink-0 text-[#22D3EE]" />
            <input
              type="text"
              value={searchQuery}
              onFocus={() => setSearchFocused(true)}
              onChange={(e) => {
                setSearchQuery(e.target.value);
                setSearchFocused(true);
              }}
              placeholder="Search Indian cities (Delhi, Mumbai, Pune...)"
              className="w-full bg-transparent text-sm text-[#F8FAFC] placeholder-slate-400 focus:outline-none"
            />
            {searchQuery && (
              <button
                type="button"
                onClick={() => setSearchQuery("")}
                className="rounded-full p-1 text-slate-400 hover:bg-white/10 hover:text-white"
              >
                <X className="h-3.5 w-3.5" />
              </button>
            )}
            <button
              type="button"
              onClick={() => setPanelCollapsed((prev) => !prev)}
              title={panelCollapsed ? "Expand city panel" : "Minimize city panel"}
              className="rounded-lg border border-white/10 bg-white/5 p-1 text-slate-300 hover:text-white"
            >
              {panelCollapsed ? (
                <ChevronDown className="h-4 w-4" />
              ) : (
                <ChevronUp className="h-4 w-4" />
              )}
            </button>
          </div>

          {searchFocused && (
            <div className="mt-1.5 max-h-64 overflow-y-auto rounded-2xl border border-white/15 bg-[#0B1728]/98 p-1.5 shadow-2xl backdrop-blur-xl">
              {searchMatches.length === 0 ? (
                <div className="px-3 py-2 text-xs text-slate-400">
                  No available Parquet cities match "{searchQuery}".
                </div>
              ) : (
                searchMatches.map((loc) => (
                  <button
                    key={loc.name}
                    type="button"
                    onClick={() => handleCityPick(loc.name)}
                    className="flex w-full items-center justify-between rounded-xl px-3 py-2 text-left text-xs transition hover:bg-white/10"
                  >
                    <div className="flex items-center gap-2.5">
                      <MapPin className="h-3.5 w-3.5 text-[#22D3EE]" />
                      <div>
                        <span className="font-semibold text-white">
                          {loc.name}
                        </span>
                        <span className="ml-2 text-[11px] text-slate-400">
                          {loc.region}
                        </span>
                      </div>
                    </div>
                    <span
                      className={`rounded-full px-2 py-0.5 text-[10px] font-medium ${
                        loc.is_trained_city
                          ? "bg-emerald-500/15 text-emerald-300"
                          : "bg-cyan-500/15 text-cyan-300"
                      }`}
                    >
                      {loc.is_trained_city ? "Trained" : "Ready"}
                    </span>
                  </button>
                ))
              )}
            </div>
          )}
        </div>

        {/* Quick City Chips */}
        <div className="pointer-events-auto flex gap-1.5 overflow-x-auto pb-0.5">
          {trainedQuickCities.map((loc) => {
            const active = loc.name === activeLocation?.name;
            return (
              <button
                key={loc.name}
                type="button"
                onClick={() => handleCityPick(loc.name)}
                className={`shrink-0 rounded-full border px-3 py-1 text-[11px] font-medium shadow-md backdrop-blur-md transition ${
                  active
                    ? "border-[#22D3EE] bg-[#22D3EE] text-[#07111F]"
                    : "border-white/15 bg-[#0B1728]/90 text-slate-200 hover:border-[#22D3EE]/50 hover:text-white"
                }`}
              >
                {loc.name}
              </button>
            );
          })}
        </div>

        {/* Google Maps Place & Forecast Drawer */}
        <AnimatePresence>
          {!panelCollapsed && activeLocation && (
            <motion.div
              initial={{ opacity: 0, y: 10 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: 8 }}
              transition={{ duration: 0.2 }}
              className="pointer-events-auto overflow-y-auto rounded-2xl border border-white/15 bg-[#0B1728]/94 p-4 shadow-2xl shadow-black/60 backdrop-blur-xl"
            >
              <div className="flex items-start justify-between gap-2">
                <div>
                  <div className="flex items-center gap-2">
                    <h1 className="text-lg font-bold text-white">
                      {activeLocation.name}
                    </h1>
                    <span
                      className={`rounded-full px-2 py-0.5 text-[10px] font-semibold ${
                        activeLocation.is_trained_city
                          ? "bg-emerald-500/15 text-emerald-300"
                          : "bg-cyan-500/15 text-cyan-300"
                      }`}
                    >
                      {activeLocation.is_trained_city
                        ? "Trained City"
                        : "Parquet Ready"}
                    </span>
                  </div>
                  <p className="text-xs text-slate-400">
                    {activeLocation.region} India •{" "}
                    {activeLocation.latitude.toFixed(2)}°N,{" "}
                    {activeLocation.longitude.toFixed(2)}°E
                  </p>
                </div>
                <button
                  type="button"
                  onClick={() => navigate("/predict")}
                  className="inline-flex items-center gap-1 rounded-lg border border-white/10 bg-white/5 px-2.5 py-1 text-[11px] font-medium text-[#22D3EE] transition hover:bg-white/10"
                >
                  Full Studio
                  <ArrowRight className="h-3 w-3" />
                </button>
              </div>

              {/* Instant Historical Prediction Form */}
              <form
                onSubmit={handleQuickPredict}
                className="mt-3.5 rounded-xl border border-white/10 bg-[#07111F]/80 p-3"
              >
                <div className="flex items-center justify-between text-[11px] text-slate-400">
                  <span className="font-medium text-slate-300">
                    Historical As-Of Date
                  </span>
                  <span>
                    {activeLocation.min_as_of_date}..{activeLocation.max_as_of_date}
                  </span>
                </div>
                <div className="mt-2 flex gap-2">
                  <div className="relative flex-1">
                    <Calendar className="pointer-events-none absolute left-2.5 top-2.5 h-3.5 w-3.5 text-slate-400" />
                    <input
                      type="date"
                      value={asOfDate}
                      min={activeLocation.min_as_of_date ?? undefined}
                      max={activeLocation.max_as_of_date ?? undefined}
                      onChange={(e) => setAsOfDate(e.target.value)}
                      className="w-full rounded-lg border border-slate-700 bg-[#0B1728] py-1.5 pl-8 pr-2 text-xs text-white focus:border-[#22D3EE] focus:outline-none"
                      required
                    />
                  </div>
                  <button
                    type="submit"
                    disabled={predicting}
                    className="inline-flex shrink-0 items-center gap-1.5 rounded-lg bg-gradient-to-r from-[#22D3EE] to-[#38BDF8] px-3 py-1.5 text-xs font-semibold text-[#07111F] transition hover:brightness-110 disabled:opacity-50"
                  >
                    {predicting ? (
                      <Loader2 className="h-3.5 w-3.5 animate-spin" />
                    ) : (
                      <CloudRain className="h-3.5 w-3.5" />
                    )}
                    Predict
                  </button>
                </div>
              </form>

              {predictError && (
                <div className="mt-3 rounded-xl border border-rose-500/35 bg-rose-500/10 p-2.5 text-xs text-rose-200">
                  {predictError}
                </div>
              )}

              {prediction && (
                <div className="mt-3.5 space-y-3 rounded-xl border border-cyan-500/30 bg-gradient-to-br from-[#101F33] to-[#07111F] p-3.5">
                  <div className="flex items-center justify-between text-xs">
                    <span className="font-semibold text-white">
                      Target: {prediction.prediction_date}
                    </span>
                    <span className="rounded bg-cyan-500/15 px-2 py-0.5 text-[10px] font-semibold text-[#22D3EE]">
                      Historical ERA5 Backtest
                    </span>
                  </div>

                  <div className="flex items-center gap-4">
                    <div className="shrink-0 scale-90">
                      <ProbabilityGauge
                        probabilityPct={prediction.rain_probability_pct}
                        thresholdPct={prediction.model_info.decision_threshold * 100}
                        willRain={prediction.will_rain}
                      />
                    </div>
                    <div className="flex-1 space-y-2 text-xs">
                      <div className="rounded-lg border border-white/10 bg-[#07111F]/70 px-3 py-2">
                        <div className="text-[10px] text-slate-400">
                          Predicted Next-Day Rain
                        </div>
                        <div className="font-mono text-base font-bold text-white">
                          {prediction.predicted_rainfall_mm.toFixed(2)} mm{" "}
                          <span className="text-[11px] font-normal text-slate-400">
                            ({prediction.intensity_category})
                          </span>
                        </div>
                      </div>
                      <div className="rounded-lg border border-emerald-500/20 bg-emerald-500/5 px-3 py-2">
                        <div className="flex items-center gap-1 text-[10px] text-emerald-300">
                          <CheckCircle2 className="h-3 w-3" />
                          Actual ERA5 Next-Day
                        </div>
                        <div className="font-mono text-sm font-semibold text-emerald-200">
                          {prediction.actual_next_day_rainfall_mm?.toFixed(2) ?? "N/A"} mm
                        </div>
                      </div>
                    </div>
                  </div>

                  <div className="grid grid-cols-3 gap-2 text-center text-[11px]">
                    <div className="rounded-lg bg-[#07111F]/70 p-2">
                      <Thermometer className="mx-auto h-3.5 w-3.5 text-amber-400" />
                      <div className="mt-1 font-mono text-white">
                        {prediction.observed_as_of_weather.temperature_2m_mean}°C
                      </div>
                    </div>
                    <div className="rounded-lg bg-[#07111F]/70 p-2">
                      <Droplets className="mx-auto h-3.5 w-3.5 text-[#22D3EE]" />
                      <div className="mt-1 font-mono text-white">
                        {prediction.observed_as_of_weather.relative_humidity_2m_mean}%
                      </div>
                    </div>
                    <div className="rounded-lg bg-[#07111F]/70 p-2">
                      <CloudRain className="mx-auto h-3.5 w-3.5 text-[#38BDF8]" />
                      <div className="mt-1 font-mono text-white">
                        {prediction.observed_as_of_weather.precipitation_sum} mm
                      </div>
                    </div>
                  </div>
                </div>
              )}

              {/* Mini Dec 2025 ERA5 Sparkline */}
              {recentHistory && recentHistory.records.length > 0 && (
                <div className="mt-3.5 rounded-xl border border-white/10 bg-[#07111F]/70 p-3">
                  <div className="flex items-center justify-between text-[11px]">
                    <span className="font-medium text-slate-300">
                      Dec 2025 ERA5 Rainfall
                    </span>
                    <span className="font-mono text-[#22D3EE]">
                      {recentHistory.summary.total_precipitation_mm} mm total
                    </span>
                  </div>
                  <div className="mt-2 h-20 w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      <AreaChart data={recentHistory.records}>
                        <defs>
                          <linearGradient id="miniRain" x1="0" y1="0" x2="0" y2="1">
                            <stop offset="5%" stopColor="#22D3EE" stopOpacity={0.5} />
                            <stop offset="95%" stopColor="#22D3EE" stopOpacity={0} />
                          </linearGradient>
                        </defs>
                        <XAxis dataKey="date" hide />
                        <Tooltip
                          contentStyle={{
                            backgroundColor: "#0B1728",
                            borderColor: "#172B45",
                            borderRadius: "8px",
                            fontSize: "11px",
                          }}
                        />
                        <Area
                          type="monotone"
                          dataKey="precipitation_sum"
                          name="Rain (mm)"
                          stroke="#22D3EE"
                          fill="url(#miniRain)"
                          strokeWidth={1.8}
                        />
                      </AreaChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              )}
            </motion.div>
          )}
        </AnimatePresence>
      </div>
    </div>
  );
}
