import { motion } from "framer-motion";
import { ArrowRight, CloudRain, MapPin } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { useNavigate } from "react-router-dom";
import {
  EmptyState,
  ErrorPanel,
  LoadingPanel,
} from "../components/common/StatusStates";
import { IndiaLeafletMap } from "../components/maps/IndiaLeafletMap";
import { weatherApi } from "../services/api";
import type {
  HistoricalObservationsResponse,
  LocationItem,
} from "../types/weather";

export function IndiaMap({
  locations,
  selectedCity,
  onSelectCity,
  loading,
  error,
  onRetry,
}: {
  locations: LocationItem[];
  selectedCity: string;
  onSelectCity: (city: string) => void;
  loading: boolean;
  error: string | null;
  onRetry: () => void;
}) {
  const navigate = useNavigate();
  const [trainedOnly, setTrainedOnly] = useState(false);
  const [cityHistory, setCityHistory] =
    useState<HistoricalObservationsResponse | null>(null);
  const [loadingHistory, setLoadingHistory] = useState(false);

  const visibleLocations = useMemo(
    () =>
      locations.filter((loc) =>
        trainedOnly ? loc.is_trained_city && loc.has_parquet_data : loc.has_parquet_data
      ),
    [locations, trainedOnly]
  );

  const activeLoc = useMemo(
    () =>
      visibleLocations.find((loc) => loc.name === selectedCity) ??
      visibleLocations[0] ??
      null,
    [visibleLocations, selectedCity]
  );

  useEffect(() => {
    if (!activeLoc) return;
    let cancelled = false;
    setLoadingHistory(true);
    weatherApi
      .getHistory(activeLoc.name, "2025-01-01", "2025-12-31", 365)
      .then((res) => {
        if (!cancelled) setCityHistory(res);
      })
      .catch(() => {
        if (!cancelled) setCityHistory(null);
      })
      .finally(() => {
        if (!cancelled) setLoadingHistory(false);
      });
    return () => {
      cancelled = true;
    };
  }, [activeLoc]);

  if (loading && !locations.length) {
    return <LoadingPanel label="Loading India city coordinates and map..." />;
  }

  if (error && !locations.length) {
    return <ErrorPanel message={error} onRetry={onRetry} />;
  }

  return (
    <motion.div
      initial={{ opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.25 }}
      className="space-y-6"
    >
      <div className="flex flex-col gap-3 sm:flex-row sm:items-end sm:justify-between">
        <div>
          <p className="text-xs font-semibold uppercase tracking-widest text-[#22D3EE]">
            Geospatial City Explorer
          </p>
          <h1 className="mt-1 text-2xl font-bold tracking-tight text-[#F8FAFC]">
            India Historical Coverage Map
          </h1>
          <p className="mt-1 text-sm text-[#94A3B8]">
            Interactive OpenStreetMap / Leaflet view displaying verified Parquet
            cities and 2025 archived ERA5 summaries.
          </p>
        </div>

        <label className="inline-flex cursor-pointer items-center gap-2 rounded-xl border border-slate-700 bg-[#101F33] px-3.5 py-2 text-xs text-slate-200">
          <input
            type="checkbox"
            checked={trainedOnly}
            onChange={(e) => setTrainedOnly(e.target.checked)}
            className="rounded border-slate-600 bg-[#07111F] text-[#22D3EE]"
          />
          Show only 9 trained experiment cities
        </label>
      </div>

      <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
        <div className="xl:col-span-8">
          <IndiaLeafletMap
            locations={visibleLocations}
            selectedCity={activeLoc?.name ?? selectedCity}
            onSelectCity={onSelectCity}
            onInspectCity={(city) => {
              onSelectCity(city);
              navigate("/predict");
            }}
            heightClass="h-[520px]"
          />
        </div>

        <div className="space-y-4 rounded-2xl border border-slate-800/80 bg-[#101F33]/85 p-5 xl:col-span-4">
          {!activeLoc ? (
            <EmptyState
              title="No city selected"
              description="Click a marker on the map to inspect real ERA5 coverage."
            />
          ) : (
            <>
              <div className="flex items-start justify-between gap-2">
                <div>
                  <h2 className="flex items-center gap-2 text-lg font-bold text-[#F8FAFC]">
                    <MapPin className="h-4 w-4 text-[#22D3EE]" />
                    {activeLoc.name}
                  </h2>
                  <p className="text-xs text-[#94A3B8]">
                    {activeLoc.region} • {activeLoc.latitude.toFixed(4)}°N,{" "}
                    {activeLoc.longitude.toFixed(4)}°E
                  </p>
                </div>
                <span
                  className={`rounded-full px-2.5 py-0.5 text-[11px] font-semibold ${
                    activeLoc.is_trained_city
                      ? "border border-emerald-400/40 bg-emerald-500/15 text-emerald-300"
                      : "border border-cyan-400/40 bg-cyan-500/15 text-[#22D3EE]"
                  }`}
                >
                  {activeLoc.is_trained_city ? "Trained" : "Parquet Ready"}
                </span>
              </div>

              <div className="grid grid-cols-2 gap-3 text-xs">
                <div className="rounded-xl border border-slate-800 bg-[#0B1728] p-3">
                  <div className="text-[#94A3B8]">Total Rows</div>
                  <div className="mt-1 font-mono text-base font-bold text-[#F8FAFC]">
                    {activeLoc.rows?.toLocaleString()}
                  </div>
                </div>
                <div className="rounded-xl border border-slate-800 bg-[#0B1728] p-3">
                  <div className="text-[#94A3B8]">Coverage</div>
                  <div className="mt-1 font-mono text-xs font-semibold text-[#F8FAFC]">
                    {activeLoc.min_date} .. {activeLoc.max_date}
                  </div>
                </div>
              </div>

              <div className="rounded-xl border border-slate-800 bg-[#0B1728] p-4">
                <h3 className="text-xs font-semibold uppercase tracking-wider text-[#22D3EE]">
                  2025 Archived ERA5 Summary
                </h3>
                {loadingHistory ? (
                  <p className="mt-2 text-xs text-[#94A3B8]">
                    Loading 2025 observations...
                  </p>
                ) : cityHistory ? (
                  <div className="mt-3 space-y-2 text-xs">
                    <div className="flex justify-between">
                      <span className="text-[#94A3B8]">2025 Total Rainfall</span>
                      <span className="font-mono text-[#F8FAFC]">
                        {cityHistory.summary.total_precipitation_mm} mm
                      </span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-[#94A3B8]">Rainy Days (&gt; 0.1 mm)</span>
                      <span className="font-mono text-[#F8FAFC]">
                        {cityHistory.summary.rainy_days_count} days
                      </span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-[#94A3B8]">Max Daily Rainfall</span>
                      <span className="font-mono text-[#F8FAFC]">
                        {cityHistory.summary.max_daily_precipitation_mm} mm
                      </span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-[#94A3B8]">Mean Temp / Humidity</span>
                      <span className="font-mono text-[#F8FAFC]">
                        {cityHistory.summary.mean_temperature_c}°C /{" "}
                        {cityHistory.summary.mean_humidity_pct}%
                      </span>
                    </div>
                  </div>
                ) : (
                  <p className="mt-2 text-xs text-[#94A3B8]">
                    2025 summary unavailable for this city.
                  </p>
                )}
              </div>

              <button
                type="button"
                onClick={() => {
                  onSelectCity(activeLoc.name);
                  navigate("/predict");
                }}
                className="flex w-full items-center justify-center gap-2 rounded-xl bg-gradient-to-r from-[#22D3EE] to-[#38BDF8] px-4 py-2.5 text-xs font-semibold text-[#07111F] transition hover:brightness-110"
              >
                <CloudRain className="h-4 w-4" />
                Run Prediction for {activeLoc.name}
                <ArrowRight className="h-4 w-4" />
              </button>
            </>
          )}
        </div>
      </div>
    </motion.div>
  );
}
