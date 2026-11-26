import { motion } from "framer-motion";
import { useEffect, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ComposedChart,
  Line,
  Pie,
  PieChart,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import {
  EmptyState,
  ErrorPanel,
  LoadingPanel,
} from "../components/common/StatusStates";
import { weatherApi } from "../services/api";
import type {
  ActualVsPredictedResponse,
  DatasetInfoResponse,
  HistoricalObservationsResponse,
  LocationItem,
  ModelsMetricsResponse,
} from "../types/weather";

export function Analytics({
  locations,
  selectedCity,
  onSelectCity,
  metrics,
  dataset,
  avp,
  loadingCore,
  loadingAvp,
  errorCore,
  errorAvp,
  onRetry,
}: {
  locations: LocationItem[];
  selectedCity: string;
  onSelectCity: (city: string) => void;
  metrics: ModelsMetricsResponse | null;
  dataset: DatasetInfoResponse | null;
  avp: ActualVsPredictedResponse | null;
  loadingCore: boolean;
  loadingAvp: boolean;
  errorCore: string | null;
  errorAvp: string | null;
  onRetry: () => void;
}) {
  const availableCities = locations.filter((loc) => loc.has_parquet_data);
  const [yearWindow, setYearWindow] = useState<string>("2025");
  const [history, setHistory] = useState<HistoricalObservationsResponse | null>(null);
  const [loadingHistory, setLoadingHistory] = useState(false);
  const [historyError, setHistoryError] = useState<string | null>(null);

  useEffect(() => {
    if (!selectedCity) return;
    let cancelled = false;
    setLoadingHistory(true);
    setHistoryError(null);
    weatherApi
      .getHistory(selectedCity, `${yearWindow}-01-01`, `${yearWindow}-12-31`, 366)
      .then((res) => {
        if (!cancelled) setHistory(res);
      })
      .catch((err) => {
        if (!cancelled) {
          setHistoryError(
            err instanceof Error ? err.message : "Unable to load historical observations."
          );
          setHistory(null);
        }
      })
      .finally(() => {
        if (!cancelled) setLoadingHistory(false);
      });
    return () => {
      cancelled = true;
    };
  }, [selectedCity, yearWindow]);

  if (loadingCore && !metrics) {
    return <LoadingPanel label="Loading real ERA5 analytics and model artifacts..." />;
  }

  if (errorCore && !metrics) {
    return <ErrorPanel message={errorCore} onRetry={onRetry} />;
  }

  const classDist = metrics?.classification_report?.test_metrics?.class_distribution;
  const pieData = classDist
    ? [
        { name: "No Rain (0)", value: classDist.no_rain_0, color: "#38BDF8" },
        { name: "Rain (1)", value: classDist.rain_1, color: "#22D3EE" },
      ]
    : [];

  const splitCounts = metrics?.training_metadata?.split_sample_counts;
  const splitData = splitCounts
    ? [
        { split: "Train (2010–2019)", samples: splitCounts.train },
        { split: "Validation (2020–2021)", samples: splitCounts.validation },
        { split: "Test (2022–2025)", samples: splitCounts.test },
      ]
    : [];

  const topFeatures = metrics?.feature_importance?.slice(0, 12) ?? [];
  const cityCoverage = dataset?.cities ?? [];

  return (
    <motion.div
      initial={{ opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.25 }}
      className="space-y-6"
    >
      <div className="flex flex-col gap-4 sm:flex-row sm:items-end sm:justify-between">
        <div>
          <p className="text-xs font-semibold uppercase tracking-widest text-[#22D3EE]">
            Real ERA5 &amp; Evaluation Analytics
          </p>
          <h1 className="mt-1 text-2xl font-bold tracking-tight text-[#F8FAFC]">
            Rainfall &amp; Model Analytics
          </h1>
          <p className="mt-1 text-sm text-[#94A3B8]">
            Every chart below renders directly from archived Parquet observations,
            saved evaluation JSONs, and loaded XGBoost models.
          </p>
        </div>

        <div className="flex flex-wrap gap-2">
          <select
            value={selectedCity}
            onChange={(e) => onSelectCity(e.target.value)}
            className="rounded-xl border border-slate-700 bg-[#101F33] px-3 py-2 text-xs text-[#F8FAFC] focus:border-[#22D3EE] focus:outline-none"
          >
            {availableCities.map((loc) => (
              <option key={loc.name} value={loc.name}>
                {loc.name}
              </option>
            ))}
          </select>
          <select
            value={yearWindow}
            onChange={(e) => setYearWindow(e.target.value)}
            className="rounded-xl border border-slate-700 bg-[#101F33] px-3 py-2 text-xs text-[#F8FAFC] focus:border-[#22D3EE] focus:outline-none"
          >
            {[2025, 2024, 2023, 2022, 2021, 2020, 2019, 2015, 2010].map((yr) => (
              <option key={yr} value={String(yr)}>
                Year {yr}
              </option>
            ))}
          </select>
        </div>
      </div>

      <div className="rounded-2xl border border-slate-800/80 bg-[#101F33]/85 p-5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-base font-semibold text-[#F8FAFC]">
              Historical Daily Precipitation &amp; Mean Temperature — {selectedCity} ({yearWindow})
            </h2>
            <p className="text-xs text-[#94A3B8]">
              {history
                ? `${history.summary.record_count} days • Total ${history.summary.total_precipitation_mm} mm • ${history.summary.rainy_days_count} rainy days`
                : "Actual ERA5 archived observations"}
            </p>
          </div>
        </div>
        <div className="mt-4 h-72 w-full">
          {loadingHistory ? (
            <LoadingPanel label={`Loading ${selectedCity} (${yearWindow}) ERA5 observations...`} />
          ) : historyError ? (
            <ErrorPanel title="Historical Observations Unavailable" message={historyError} />
          ) : history?.records?.length ? (
            <ResponsiveContainer width="100%" height="100%">
              <ComposedChart data={history.records}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="date" stroke="#94A3B8" fontSize={10} minTickGap={24} />
                <YAxis yAxisId="rain" stroke="#22D3EE" fontSize={11} unit=" mm" />
                <YAxis
                  yAxisId="temp"
                  orientation="right"
                  stroke="#FBBF24"
                  fontSize={11}
                  unit=" °C"
                />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "#0B1728",
                    borderColor: "#172B45",
                    borderRadius: "12px",
                    color: "#F8FAFC",
                  }}
                />
                <Bar
                  yAxisId="rain"
                  dataKey="precipitation_sum"
                  name="Precipitation (mm)"
                  fill="#22D3EE"
                />
                <Line
                  yAxisId="temp"
                  type="monotone"
                  dataKey="temperature_2m_mean"
                  name="Mean Temp (°C)"
                  stroke="#FBBF24"
                  dot={false}
                  strokeWidth={1.8}
                />
              </ComposedChart>
            </ResponsiveContainer>
          ) : (
            <EmptyState
              title="No observations returned"
              description="Try another city or historical year between 2010 and 2025."
            />
          )}
        </div>
      </div>

      <div className="grid grid-cols-1 gap-6 xl:grid-cols-2">
        <div className="rounded-2xl border border-slate-800/80 bg-[#101F33]/85 p-5">
          <h2 className="text-base font-semibold text-[#F8FAFC]">
            Actual vs Predicted Rainfall (Held-Out Test Split)
          </h2>
          <p className="text-xs text-[#94A3B8]">
            {avp
              ? `${avp.returned_samples} sampled rows from ${avp.total_test_samples.toLocaleString()} test predictions`
              : "XGBoostRegressor predictions vs ERA5 ground truth"}
          </p>
          <div className="mt-4 h-72 w-full">
            {loadingAvp && !avp ? (
              <LoadingPanel label="Computing test set predictions..." />
            ) : errorAvp && !avp ? (
              <ErrorPanel title="Chart Unavailable" message={errorAvp} onRetry={onRetry} />
            ) : avp?.points?.length ? (
              <ResponsiveContainer width="100%" height="100%">
                <ScatterChart margin={{ top: 10, right: 20, left: 0, bottom: 10 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis
                    type="number"
                    dataKey="actual_mm"
                    name="Actual"
                    unit=" mm"
                    stroke="#94A3B8"
                    fontSize={11}
                  />
                  <YAxis
                    type="number"
                    dataKey="predicted_mm"
                    name="Predicted"
                    unit=" mm"
                    stroke="#94A3B8"
                    fontSize={11}
                  />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "#0B1728",
                      borderColor: "#172B45",
                      borderRadius: "12px",
                      color: "#F8FAFC",
                    }}
                  />
                  <Scatter data={avp.points} fill="#38BDF8" fillOpacity={0.65} />
                </ScatterChart>
              </ResponsiveContainer>
            ) : (
              <EmptyState
                title="Actual vs Predicted unavailable"
                description="Test predictions could not be loaded."
              />
            )}
          </div>
        </div>

        <div className="rounded-2xl border border-slate-800/80 bg-[#101F33]/85 p-5">
          <h2 className="text-base font-semibold text-[#F8FAFC]">
            Top 12 Feature Importances
          </h2>
          <p className="text-xs text-[#94A3B8]">
            Classifier &amp; Regressor gain share
          </p>
          <div className="mt-4 h-72 w-full">
            {topFeatures.length ? (
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={topFeatures}
                  layout="vertical"
                  margin={{ top: 5, right: 20, left: 15, bottom: 5 }}
                >
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis type="number" stroke="#94A3B8" fontSize={11} />
                  <YAxis
                    type="category"
                    dataKey="feature"
                    width={160}
                    stroke="#E2E8F0"
                    fontSize={10}
                  />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "#0B1728",
                      borderColor: "#172B45",
                      borderRadius: "12px",
                      color: "#F8FAFC",
                    }}
                  />
                  <Bar dataKey="classifier_importance" name="Classifier" fill="#22D3EE" />
                  <Bar dataKey="regressor_importance" name="Regressor" fill="#38BDF8" />
                </BarChart>
              </ResponsiveContainer>
            ) : (
              <EmptyState
                title="Feature importances unavailable"
                description="Saved models are required."
              />
            )}
          </div>
        </div>
      </div>

      <div className="grid grid-cols-1 gap-6 xl:grid-cols-3">
        <div className="rounded-2xl border border-slate-800/80 bg-[#101F33]/85 p-5">
          <h2 className="text-base font-semibold text-[#F8FAFC]">
            Test Target Class Distribution
          </h2>
          <p className="text-xs text-[#94A3B8]">
            {classDist
              ? `${classDist.rain_1.toLocaleString()} Rain (${classDist.rain_rate_pct}%) vs ${classDist.no_rain_0.toLocaleString()} No Rain`
              : "Classification class balance"}
          </p>
          <div className="mt-4 h-60 w-full">
            {pieData.length ? (
              <ResponsiveContainer width="100%" height="100%">
                <PieChart>
                  <Pie
                    data={pieData}
                    dataKey="value"
                    nameKey="name"
                    cx="50%"
                    cy="50%"
                    innerRadius={48}
                    outerRadius={80}
                    paddingAngle={4}
                  >
                    {pieData.map((entry) => (
                      <Cell key={entry.name} fill={entry.color} />
                    ))}
                  </Pie>
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "#0B1728",
                      borderColor: "#172B45",
                      borderRadius: "12px",
                      color: "#F8FAFC",
                    }}
                  />
                </PieChart>
              </ResponsiveContainer>
            ) : (
              <EmptyState title="Class distribution unavailable" description="Load metrics." />
            )}
          </div>
        </div>

        <div className="rounded-2xl border border-slate-800/80 bg-[#101F33]/85 p-5">
          <h2 className="text-base font-semibold text-[#F8FAFC]">
            Train / Validation / Test Split
          </h2>
          <p className="text-xs text-[#94A3B8]">
            Chronological sample counts by target_date
          </p>
          <div className="mt-4 h-60 w-full">
            {splitData.length ? (
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={splitData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis dataKey="split" stroke="#94A3B8" fontSize={10} />
                  <YAxis stroke="#94A3B8" fontSize={11} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "#0B1728",
                      borderColor: "#172B45",
                      borderRadius: "12px",
                      color: "#F8FAFC",
                    }}
                  />
                  <Bar dataKey="samples" name="Samples" fill="#22D3EE" radius={[6, 6, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            ) : (
              <EmptyState title="Split metadata unavailable" description="Load metadata." />
            )}
          </div>
        </div>

        <div className="rounded-2xl border border-slate-800/80 bg-[#101F33]/85 p-5">
          <h2 className="text-base font-semibold text-[#F8FAFC]">
            City-Wise Parquet Coverage
          </h2>
          <p className="text-xs text-[#94A3B8]">
            Verified daily records per available city
          </p>
          <div className="mt-4 h-60 w-full">
            {cityCoverage.length ? (
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={cityCoverage}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis dataKey="city" stroke="#94A3B8" fontSize={10} angle={-25} textAnchor="end" height={50} />
                  <YAxis stroke="#94A3B8" fontSize={11} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "#0B1728",
                      borderColor: "#172B45",
                      borderRadius: "12px",
                      color: "#F8FAFC",
                    }}
                  />
                  <Bar dataKey="rows" name="Daily Rows" fill="#38BDF8" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            ) : (
              <EmptyState title="Coverage unavailable" description="No Parquet cities ready." />
            )}
          </div>
        </div>
      </div>
    </motion.div>
  );
}
