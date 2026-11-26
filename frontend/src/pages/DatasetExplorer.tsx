import { motion } from "framer-motion";
import { CheckCircle2, Database, FileSpreadsheet, Layers } from "lucide-react";
import { useEffect, useState } from "react";
import {
  EmptyState,
  ErrorPanel,
  LoadingPanel,
} from "../components/common/StatusStates";
import { weatherApi } from "../services/api";
import type {
  DatasetInfoResponse,
  HistoricalObservationsResponse,
} from "../types/weather";

export function DatasetExplorer({
  dataset,
  selectedCity,
  onSelectCity,
  loading,
  error,
  onRetry,
}: {
  dataset: DatasetInfoResponse | null;
  selectedCity: string;
  onSelectCity: (city: string) => void;
  loading: boolean;
  error: string | null;
  onRetry: () => void;
}) {
  const [history, setHistory] = useState<HistoricalObservationsResponse | null>(null);
  const [loadingHist, setLoadingHist] = useState(false);

  useEffect(() => {
    if (!selectedCity) return;
    let cancelled = false;
    setLoadingHist(true);
    weatherApi
      .getHistory(selectedCity, "2025-12-01", "2025-12-31", 31)
      .then((res) => {
        if (!cancelled) setHistory(res);
      })
      .catch(() => {
        if (!cancelled) setHistory(null);
      })
      .finally(() => {
        if (!cancelled) setLoadingHist(false);
      });
    return () => {
      cancelled = true;
    };
  }, [selectedCity]);

  if (loading && !dataset) {
    return <LoadingPanel label="Loading ERA5 dataset metadata..." />;
  }

  if (error && !dataset) {
    return <ErrorPanel message={error} onRetry={onRetry} />;
  }

  if (!dataset) return null;

  return (
    <motion.div
      initial={{ opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.25 }}
      className="space-y-6"
    >
      <div>
        <p className="text-xs font-semibold uppercase tracking-widest text-[#22D3EE]">
          ERA5 Historical Data Archive
        </p>
        <h1 className="mt-1 text-2xl font-bold tracking-tight text-[#F8FAFC]">
          Dataset Explorer
        </h1>
        <p className="mt-1 text-sm text-[#94A3B8]">
          {dataset.data_source} • {dataset.historical_period}
        </p>
      </div>

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <SummaryCard
          label="Trained Cities"
          value={`${dataset.trained_cities_count} Cities`}
          sub={`${dataset.trained_records_count.toLocaleString()} verified training rows`}
        />
        <SummaryCard
          label="Available Parquet Cities"
          value={`${dataset.available_parquet_cities_count} Cities`}
          sub={`${dataset.available_parquet_records_count.toLocaleString()} readable rows`}
        />
        <SummaryCard
          label="Latest Observation Date"
          value={dataset.latest_available_observation_date ?? "Unavailable"}
          sub="Chronological ERA5 archive bound"
        />
        <SummaryCard
          label="Verified Data Quality"
          value={`${dataset.verified_missing_values} Missing`}
          sub={`${dataset.verified_duplicate_records} duplicates (9 trained cities)`}
        />
      </div>

      <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
        <div className="rounded-2xl border border-slate-800/80 bg-[#101F33]/85 p-5 xl:col-span-7">
          <h2 className="flex items-center gap-2 text-base font-semibold text-[#F8FAFC]">
            <Database className="h-4 w-4 text-[#22D3EE]" />
            City-Wise Record Coverage
          </h2>
          <div className="mt-4 max-h-80 overflow-y-auto">
            {dataset.cities.length === 0 ? (
              <EmptyState
                title="No validated Parquet files"
                description="No finalized city Parquet files were found."
              />
            ) : (
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-800 text-[#94A3B8]">
                    <th className="pb-2">City</th>
                    <th className="pb-2">Region</th>
                    <th className="pb-2">Rows</th>
                    <th className="pb-2">Coverage</th>
                    <th className="pb-2">Experiment</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70">
                  {dataset.cities.map((c) => (
                    <tr
                      key={c.city}
                      onClick={() => onSelectCity(c.city)}
                      className={`cursor-pointer transition ${
                        c.city === selectedCity
                          ? "bg-cyan-500/10 text-white"
                          : "text-slate-300 hover:bg-[#0B1728]"
                      }`}
                    >
                      <td className="py-2 font-medium text-[#F8FAFC]">{c.city}</td>
                      <td className="py-2 text-[#94A3B8]">{c.region}</td>
                      <td className="py-2 font-mono">{c.rows.toLocaleString()}</td>
                      <td className="py-2 font-mono">
                        {c.min_date} .. {c.max_date}
                      </td>
                      <td className="py-2">
                        {c.is_trained_city ? (
                          <span className="inline-flex items-center gap-1 rounded bg-emerald-500/15 px-2 py-0.5 text-[10px] font-medium text-emerald-300">
                            <CheckCircle2 className="h-3 w-3" />
                            Trained
                          </span>
                        ) : (
                          <span className="rounded bg-cyan-500/15 px-2 py-0.5 text-[10px] font-medium text-[#22D3EE]">
                            Parquet Ready
                          </span>
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </div>
        </div>

        <div className="rounded-2xl border border-slate-800/80 bg-[#101F33]/85 p-5 xl:col-span-5">
          <h2 className="flex items-center gap-2 text-base font-semibold text-[#F8FAFC]">
            <Layers className="h-4 w-4 text-[#38BDF8]" />
            Raw ERA5 Weather Variables ({dataset.weather_variables.length})
          </h2>
          <div className="mt-4 grid grid-cols-1 gap-2 sm:grid-cols-2">
            {dataset.weather_variables.map((v) => (
              <div
                key={v}
                title={v}
                className="truncate rounded-lg border border-slate-800/80 bg-[#0B1728] px-3 py-2 font-mono text-[11px] text-slate-200"
              >
                {v}
              </div>
            ))}
          </div>
        </div>
      </div>

      <div className="rounded-2xl border border-slate-800/80 bg-[#101F33]/85 p-5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="flex items-center gap-2 text-base font-semibold text-[#F8FAFC]">
              <FileSpreadsheet className="h-4 w-4 text-[#22D3EE]" />
              Recent Historical Observations — {selectedCity} (December 2025)
            </h2>
            <p className="text-xs text-[#94A3B8]">
              Actual archived ERA5 daily records from Parquet via GET /api/history
            </p>
          </div>
          <select
            value={selectedCity}
            onChange={(e) => onSelectCity(e.target.value)}
            className="rounded-xl border border-slate-700 bg-[#07111F] px-3 py-1.5 text-xs text-white focus:border-[#22D3EE] focus:outline-none"
          >
            {dataset.cities.map((c) => (
              <option key={c.city} value={c.city}>
                {c.city}
              </option>
            ))}
          </select>
        </div>

        <div className="mt-4 overflow-x-auto">
          {loadingHist ? (
            <p className="text-xs text-[#94A3B8]">Loading observations...</p>
          ) : history?.records?.length ? (
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-800 text-[#94A3B8]">
                  <th className="pb-2">Date</th>
                  <th className="pb-2">Temp Mean (°C)</th>
                  <th className="pb-2">Humidity (%)</th>
                  <th className="pb-2">Cloud (%)</th>
                  <th className="pb-2">Pressure (hPa)</th>
                  <th className="pb-2">Wind Max (km/h)</th>
                  <th className="pb-2">Precip (mm)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {history.records.slice(-12).map((row) => (
                  <tr key={row.date} className="text-slate-200">
                    <td className="py-2 font-mono">{row.date}</td>
                    <td className="py-2 font-mono">{row.temperature_2m_mean}</td>
                    <td className="py-2 font-mono">{row.relative_humidity_2m_mean}</td>
                    <td className="py-2 font-mono">{row.cloud_cover_mean}</td>
                    <td className="py-2 font-mono">{row.pressure_msl_mean}</td>
                    <td className="py-2 font-mono">{row.wind_speed_10m_max}</td>
                    <td className="py-2 font-mono text-[#22D3EE]">
                      {row.precipitation_sum}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          ) : (
            <EmptyState
              title="Observations unavailable"
              description="Could not load December 2025 ERA5 records for this city."
            />
          )}
        </div>
      </div>
    </motion.div>
  );
}

function SummaryCard({
  label,
  value,
  sub,
}: {
  label: string;
  value: string;
  sub: string;
}) {
  return (
    <div className="rounded-2xl border border-slate-800/80 bg-[#101F33]/85 p-5">
      <div className="text-xs text-[#94A3B8]">{label}</div>
      <div className="mt-2 text-2xl font-bold text-[#F8FAFC]">{value}</div>
      <p className="mt-1 text-xs text-[#94A3B8]">{sub}</p>
    </div>
  );
}
