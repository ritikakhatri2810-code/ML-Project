import { AnimatePresence, motion } from "framer-motion";
import {
  ArrowRight,
  Calendar,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  CloudRain,
  Cpu,
  Droplets,
  Gauge,
  Globe,
  Loader2,
  MapPin,
  Search,
  Thermometer,
  X,
} from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { useNavigate } from "react-router-dom";
import {
  ErrorPanel,
  LoadingPanel,
} from "../components/common/StatusStates";
import { IndiaLeafletMap } from "../components/maps/IndiaLeafletMap";
import { ProbabilityGauge } from "../components/prediction/ProbabilityGauge";
import { weatherApi } from "../services/api";
import type {
  DatasetInfoResponse,
  ForecastResponse,
  HealthResponse,
  HistoricalPredictionResponse,
  LiveMLPredictionResponse,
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
  const [drawerMode, setDrawerMode] = useState<"live" | "historical">("live");

  // Live mode state
  const [liveMl, setLiveMl] = useState<LiveMLPredictionResponse | null>(null);
  const [forecast, setForecast] = useState<ForecastResponse | null>(null);
  const [loadingLive, setLoadingLive] = useState(false);
  const [liveError, setLiveError] = useState<string | null>(null);

  // Historical mode state
  const [asOfDate, setAsOfDate] = useState("2024-07-15");
  const [histPred, setHistPred] =
    useState<HistoricalPredictionResponse | null>(null);
  const [predictingHist, setPredictingHist] = useState(false);
  const [histError, setHistError] = useState<string | null>(null);

  const activeLocation = useMemo(
    () =>
      locations.find((loc) => loc.name === selectedCity) ?? locations[0] ?? null,
    [locations, selectedCity]
  );

  const searchMatches = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    const list = q
      ? locations.filter(
          (loc) =>
            loc.name.toLowerCase().includes(q) ||
            loc.region.toLowerCase().includes(q)
        )
      : locations;
    return list.slice(0, 10);
  }, [locations, searchQuery]);

  const trainedQuickCities = useMemo(
    () => locations.filter((loc) => loc.is_trained_city).slice(0, 6),
    [locations]
  );

  useEffect(() => {
    if (!activeLocation || drawerMode !== "live") return;
    let cancelled = false;
    setLoadingLive(true);
    setLiveError(null);
    Promise.all([
      weatherApi.predictLive({ city: activeLocation.name }),
      weatherApi.getForecast(activeLocation.name, 16),
    ])
      .then(([mlRes, fcRes]) => {
        if (!cancelled) {
          setLiveMl(mlRes);
          setForecast(fcRes);
        }
      })
      .catch((err) => {
        if (!cancelled) {
          setLiveMl(null);
          setForecast(null);
          setLiveError(
            err instanceof Error ? err.message : "Unable to load live forecast."
          );
        }
      })
      .finally(() => {
        if (!cancelled) setLoadingLive(false);
      });
    return () => {
      cancelled = true;
    };
  }, [activeLocation, drawerMode]);

  const handleCityPick = (cityName: string) => {
    onSelectCity(cityName);
    setSearchQuery("");
    setSearchFocused(false);
    setPanelCollapsed(false);
    setHistPred(null);
    setHistError(null);
  };

  const handleHistPredict = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!activeLocation) return;
    setPredictingHist(true);
    setHistError(null);
    try {
      const res = await weatherApi.predictHistorical({
        city: activeLocation.name,
        as_of_date: asOfDate,
      });
      setHistPred(res);
    } catch (err) {
      setHistError(err instanceof Error ? err.message : "Prediction failed.");
    } finally {
      setPredictingHist(false);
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
    <div className="relative h-[calc(100vh-4rem)] min-h-[650px] w-full overflow-hidden bg-[#07111F]">
      <IndiaLeafletMap
        locations={locations}
        selectedCity={activeLocation?.name ?? selectedCity}
        onSelectCity={(city) => {
          handleCityPick(city);
        }}
        onInspectCity={(city) => {
          onSelectCity(city);
          navigate("/predict");
        }}
        defaultLayer="street"
        showAllSupported
        heightClass="h-full w-full"
        bottomLeftOffsetClass="bottom-5 left-4 lg:left-[420px]"
      />

      {/* Top-right floating summary pill */}
      <div className="pointer-events-none absolute right-4 top-4 z-[450] hidden flex-col items-end gap-2 md:flex">
        <div className="pointer-events-auto flex items-center gap-2 rounded-2xl border border-white/15 bg-[#07111F]/90 px-3.5 py-2 text-xs shadow-xl backdrop-blur-xl">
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
            Metrics
          </button>
        </div>

        <div className="rounded-xl border border-cyan-500/30 bg-[#07111F]/85 px-3 py-1 text-[11px] text-cyan-200 shadow-lg backdrop-blur-md">
          100 Supported Cities • {health?.trained_cities_count ?? 9} Trained /{" "}
          {dataset?.available_parquet_cities_count ?? 0} Parquet Ready
        </div>
      </div>

      {/* Top-left floating Google Maps Search & Forecast Drawer */}
      <div className="pointer-events-none absolute left-3 right-3 top-3 z-[500] flex max-h-[calc(100%-2rem)] flex-col gap-2.5 sm:left-4 sm:right-auto sm:top-4 sm:w-[396px]">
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
              placeholder="Search any of 100 Indian cities..."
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
              title={panelCollapsed ? "Expand panel" : "Minimize panel"}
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
                  No cities match &quot;{searchQuery}&quot;.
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
                        <span className="font-semibold text-white">{loc.name}</span>
                        <span className="ml-2 text-[11px] text-slate-400">
                          {loc.region}
                        </span>
                      </div>
                    </div>
                    <span
                      className={`rounded-full px-2 py-0.5 text-[10px] font-medium ${
                        loc.is_trained_city
                          ? "bg-emerald-500/15 text-emerald-300"
                          : loc.has_parquet_data
                            ? "bg-cyan-500/15 text-cyan-300"
                            : "bg-slate-700/60 text-slate-300"
                      }`}
                    >
                      {loc.is_trained_city
                        ? "Trained"
                        : loc.has_parquet_data
                          ? "Parquet"
                          : "Live API"}
                    </span>
                  </button>
                ))
              )}
            </div>
          )}
        </div>

        {/* Quick trained city pills */}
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

        {/* Floating City Weather & Dual-Source Forecast Card */}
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
                  <h1 className="text-lg font-bold text-white">{activeLocation.name}</h1>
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
                  16-Day Studio
                  <ArrowRight className="h-3 w-3" />
                </button>
              </div>

              {/* Mode toggle inside map drawer */}
              <div className="mt-3 grid grid-cols-2 gap-1 rounded-xl border border-white/10 bg-[#07111F] p-1 text-[11px]">
                <button
                  type="button"
                  onClick={() => setDrawerMode("live")}
                  className={`rounded-lg py-1.5 font-semibold transition ${
                    drawerMode === "live"
                      ? "bg-[#22D3EE] text-[#07111F]"
                      : "text-slate-300 hover:text-white"
                  }`}
                >
                  Live &amp; 16-Day
                </button>
                <button
                  type="button"
                  onClick={() => setDrawerMode("historical")}
                  disabled={!activeLocation.has_parquet_data}
                  className={`rounded-lg py-1.5 font-semibold transition disabled:opacity-40 ${
                    drawerMode === "historical"
                      ? "bg-[#22D3EE] text-[#07111F]"
                      : "text-slate-300 hover:text-white"
                  }`}
                >
                  ERA5 Backtest
                </button>
              </div>

              {drawerMode === "live" ? (
                <div className="mt-3 space-y-3">
                  {loadingLive ? (
                    <div className="flex items-center gap-2 rounded-xl border border-white/10 bg-[#07111F]/70 p-4 text-xs text-slate-300">
                      <Loader2 className="h-4 w-4 animate-spin text-[#22D3EE]" />
                      Fetching live XGBoost next-day &amp; 16-day forecast...
                    </div>
                  ) : liveError ? (
                    <div className="rounded-xl border border-rose-500/35 bg-rose-500/10 p-3 text-xs text-rose-200">
                      {liveError}
                    </div>
                  ) : (
                    <>
                      {liveMl && (
                        <div className="rounded-xl border border-cyan-500/30 bg-gradient-to-br from-[#101F33] to-[#07111F] p-3">
                          <div className="flex items-center justify-between text-[11px]">
                            <span className="flex items-center gap-1 font-semibold text-[#22D3EE]">
                              <Cpu className="h-3.5 w-3.5" />
                              XGBoost Next-Day ({liveMl.prediction_date})
                            </span>
                            <span className="font-mono text-white">
                              {liveMl.predicted_rainfall_mm.toFixed(2)} mm
                            </span>
                          </div>
                          <div className="mt-2 flex items-center gap-3">
                            <div className="shrink-0 scale-75">
                              <ProbabilityGauge
                                probabilityPct={liveMl.rain_probability_pct}
                                thresholdPct={liveMl.model_info.decision_threshold * 100}
                                willRain={liveMl.will_rain}
                              />
                            </div>
                            <div className="grid flex-1 grid-cols-3 gap-1.5 text-center text-[10px]">
                              <div className="rounded-lg bg-[#07111F]/80 p-1.5">
                                <Thermometer className="mx-auto h-3 w-3 text-amber-400" />
                                <div className="mt-0.5 font-mono text-white">
                                  {liveMl.observed_as_of_weather.temperature_2m_mean}°C
                                </div>
                              </div>
                              <div className="rounded-lg bg-[#07111F]/80 p-1.5">
                                <Droplets className="mx-auto h-3 w-3 text-[#22D3EE]" />
                                <div className="mt-0.5 font-mono text-white">
                                  {liveMl.observed_as_of_weather.relative_humidity_2m_mean}%
                                </div>
                              </div>
                              <div className="rounded-lg bg-[#07111F]/80 p-1.5">
                                <CloudRain className="mx-auto h-3 w-3 text-[#38BDF8]" />
                                <div className="mt-0.5 font-mono text-white">
                                  {liveMl.observed_as_of_weather.precipitation_sum}mm
                                </div>
                              </div>
                            </div>
                          </div>
                        </div>
                      )}

                      {forecast && (
                        <div className="rounded-xl border border-blue-500/25 bg-[#07111F]/80 p-3">
                          <div className="flex items-center justify-between text-[11px]">
                            <span className="flex items-center gap-1 font-semibold text-[#38BDF8]">
                              <Globe className="h-3.5 w-3.5" />
                              Open-Meteo Upcoming (5 of {forecast.forecast_days}d)
                            </span>
                            <span className="text-[10px] text-slate-400">Provider</span>
                          </div>
                          <div className="mt-2 space-y-1">
                            {forecast.days.slice(0, 5).map((d) => (
                              <div
                                key={d.date}
                                className="flex items-center justify-between rounded-lg bg-[#0B1728] px-2.5 py-1.5 text-[11px]"
                              >
                                <span className="font-mono text-slate-300">{d.date}</span>
                                <span className="truncate px-2 text-slate-400">
                                  {d.weather_condition}
                                </span>
                                <span className="font-mono text-[#22D3EE]">
                                  {d.precipitation_probability_max ?? 0}% •{" "}
                                  {d.precipitation_sum ?? 0}mm
                                </span>
                              </div>
                            ))}
                          </div>
                        </div>
                      )}
                    </>
                  )}
                </div>
              ) : (
                /* Historical ERA5 Backtest form inside drawer */
                <div className="mt-3 space-y-3">
                  <form
                    onSubmit={handleHistPredict}
                    className="rounded-xl border border-white/10 bg-[#07111F]/80 p-3"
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
                        disabled={predictingHist}
                        className="inline-flex shrink-0 items-center gap-1.5 rounded-lg bg-[#22D3EE] px-3 py-1.5 text-xs font-semibold text-[#07111F] disabled:opacity-50"
                      >
                        {predictingHist ? (
                          <Loader2 className="h-3.5 w-3.5 animate-spin" />
                        ) : (
                          <CloudRain className="h-3.5 w-3.5" />
                        )}
                        Predict
                      </button>
                    </div>
                  </form>

                  {histError && (
                    <div className="rounded-xl border border-rose-500/35 bg-rose-500/10 p-2.5 text-xs text-rose-200">
                      {histError}
                    </div>
                  )}

                  {histPred && (
                    <div className="rounded-xl border border-cyan-500/30 bg-[#07111F]/80 p-3 text-xs">
                      <div className="flex items-center justify-between">
                        <span className="font-semibold text-white">
                          Target: {histPred.prediction_date}
                        </span>
                        <span className="font-mono text-[#22D3EE]">
                          {histPred.rain_probability_pct.toFixed(1)}% •{" "}
                          {histPred.predicted_rainfall_mm.toFixed(2)} mm
                        </span>
                      </div>
                      <div className="mt-1.5 flex items-center gap-1 text-[11px] text-emerald-300">
                        <CheckCircle2 className="h-3.5 w-3.5" />
                        Actual ERA5: {histPred.actual_next_day_rainfall_mm?.toFixed(2)} mm
                      </div>
                    </div>
                  )}
                </div>
              )}
            </motion.div>
          )}
        </AnimatePresence>
      </div>
    </div>
  );
}
