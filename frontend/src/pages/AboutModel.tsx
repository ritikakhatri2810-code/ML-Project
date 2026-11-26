import { motion } from "framer-motion";
import { ArrowDown, ArrowRight, AlertCircle, BookOpen, Cpu, Layers } from "lucide-react";
import { useState } from "react";
import {
  ErrorPanel,
  LoadingPanel,
} from "../components/common/StatusStates";
import type { FeaturesSchemaResponse, ModelsMetricsResponse } from "../types/weather";

const PIPELINE_STEPS = [
  {
    title: "Historical ERA5 Data",
    detail: "Open-Meteo ECMWF ERA5 daily reanalysis (2010–2025) stored as per-city Parquet.",
  },
  {
    title: "Data Validation",
    detail: "Schema, chronological continuity, missingness, and zero-duplicate verification.",
  },
  {
    title: "Feature Engineering",
    detail: "City-isolated shift(-1) targets with strictly causal lags and backward rolling windows.",
  },
  {
    title: "69 Features",
    detail: "Precipitation/weather lags (1–14d), rolling stats (3/7/14d), cyclical calendar & coordinates.",
  },
  {
    title: "XGBoost Classifier + Regressor",
    detail: "Histogram-based gradient boosted trees trained on 2010–2019, tuned on 2020–2021.",
  },
  {
    title: "Next-Day Rainfall Prediction",
    detail: "Rain probability (threshold 0.55) + next-day precipitation depth in millimetres.",
  },
];

export function AboutModel({
  featuresSchema,
  metrics,
  loading,
  error,
  onRetry,
}: {
  featuresSchema: FeaturesSchemaResponse | null;
  metrics: ModelsMetricsResponse | null;
  loading: boolean;
  error: string | null;
  onRetry: () => void;
}) {
  const [search, setSearch] = useState("");

  if (loading && !featuresSchema) {
    return <LoadingPanel label="Loading feature schema and pipeline architecture..." />;
  }

  if (error && !featuresSchema) {
    return <ErrorPanel message={error} onRetry={onRetry} />;
  }

  const filtered = (featuresSchema?.features ?? []).filter(
    (f) =>
      f.name.toLowerCase().includes(search.trim().toLowerCase()) ||
      f.category.toLowerCase().includes(search.trim().toLowerCase())
  );

  return (
    <motion.div
      initial={{ opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.25 }}
      className="space-y-6"
    >
      <div>
        <p className="text-xs font-semibold uppercase tracking-widest text-[#22D3EE]">
          Architecture &amp; Methodology
        </p>
        <h1 className="mt-1 text-2xl font-bold tracking-tight text-[#F8FAFC]">
          About the RainCast AI Model
        </h1>
        <p className="mt-1 text-sm text-[#94A3B8]">
          End-to-end leakage-free ML design, target definitions, and honest operational scope.
        </p>
      </div>

      <div className="rounded-2xl border border-slate-800/80 bg-[#101F33]/85 p-6">
        <h2 className="flex items-center gap-2 text-base font-semibold text-[#F8FAFC]">
          <BookOpen className="h-4 w-4 text-[#22D3EE]" />
          Machine Learning Pipeline Architecture
        </h2>

        <div className="mt-5 flex flex-col items-stretch gap-3 xl:flex-row xl:items-center">
          {PIPELINE_STEPS.map((step, idx) => (
            <div key={step.title} className="flex flex-1 flex-col items-center gap-2 xl:flex-row">
              <div className="w-full rounded-xl border border-cyan-500/25 bg-[#0B1728] p-3.5">
                <div className="text-[10px] font-semibold uppercase tracking-wider text-[#22D3EE]">
                  Stage {idx + 1}
                </div>
                <div className="mt-1 text-xs font-bold text-[#F8FAFC]">{step.title}</div>
                <p className="mt-1 text-[11px] leading-relaxed text-[#94A3B8]">
                  {step.detail}
                </p>
              </div>
              {idx < PIPELINE_STEPS.length - 1 && (
                <>
                  <ArrowDown className="h-4 w-4 shrink-0 text-[#38BDF8] xl:hidden" />
                  <ArrowRight className="hidden h-4 w-4 shrink-0 text-[#38BDF8] xl:block" />
                </>
              )}
            </div>
          ))}
        </div>
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="rounded-2xl border border-slate-800/80 bg-[#101F33]/85 p-5">
          <h3 className="flex items-center gap-2 text-sm font-semibold text-[#F8FAFC]">
            <Cpu className="h-4 w-4 text-[#22D3EE]" />
            How the Two-Stage Prediction Works
          </h3>
          <ul className="mt-3 space-y-2.5 text-xs leading-relaxed text-slate-300">
            <li>
              <strong className="text-[#F8FAFC]">1. Classification (XGBClassifier):</strong>{" "}
              Estimates the probability that next-day precipitation exceeds{" "}
              <code className="text-[#22D3EE]">0.1 mm</code>. Class imbalance is
              handled via training-only{" "}
              <code className="text-[#22D3EE]">scale_pos_weight</code>, and the{" "}
              <code className="text-[#22D3EE]">0.55</code> threshold was selected on
              the 2020–2021 validation split.
            </li>
            <li>
              <strong className="text-[#F8FAFC]">2. Regression (XGBRegressor):</strong>{" "}
              Predicts continuous next-day precipitation depth (mm) using squared error
              loss and chronological early stopping.
            </li>
            <li>
              <strong className="text-[#F8FAFC]">3. Zero Data Leakage:</strong>{" "}
              All lags and rolling windows are computed per city using observations
              strictly up to <code className="text-[#22D3EE]">as_of_date</code>; splits
              are strictly chronological by <code className="text-[#22D3EE]">target_date</code>.
            </li>
          </ul>
        </div>

        <div className="rounded-2xl border border-amber-500/30 bg-amber-500/5 p-5">
          <h3 className="flex items-center gap-2 text-sm font-semibold text-amber-200">
            <AlertCircle className="h-4 w-4 text-amber-400" />
            Scope, Limitations &amp; Audit Disclosure
          </h3>
          <ul className="mt-3 space-y-2 text-xs leading-relaxed text-amber-100/90">
            <li>
              <strong>Historical Demonstration Only:</strong> Inference uses archived
              ECMWF ERA5 reanalysis (2010–2025) and is not connected to live weather
              feeds.
            </li>
            <li>
              <strong>City Coverage:</strong> Current models were trained on 9 Indian
              cities (52,596 records). Unseen cities receive{" "}
              <code>city_code = -1</code> until retrained on the completed 100-city
              dataset.
            </li>
            {metrics?.audit_note && (
              <li>
                <strong>Metric Audit (5,703 vs 6,154):</strong> {metrics.audit_note}
              </li>
            )}
          </ul>
        </div>
      </div>

      {featuresSchema && (
        <div className="rounded-2xl border border-slate-800/80 bg-[#101F33]/85 p-5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h2 className="flex items-center gap-2 text-base font-semibold text-[#F8FAFC]">
              <Layers className="h-4 w-4 text-[#38BDF8]" />
              Exact Model Feature Schema ({featuresSchema.feature_count} Features)
            </h2>
            <input
              type="text"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Filter features or category..."
              className="w-56 rounded-lg border border-slate-700 bg-[#07111F] px-3 py-1.5 text-xs text-white placeholder-slate-500 focus:border-[#22D3EE] focus:outline-none"
            />
          </div>

          <div className="mt-4 max-h-80 overflow-y-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-800 text-[#94A3B8]">
                  <th className="pb-2">#</th>
                  <th className="pb-2">Feature</th>
                  <th className="pb-2">Category</th>
                  <th className="pb-2">Description</th>
                  <th className="pb-2">Mean Imp.</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {filtered.map((f) => (
                  <tr key={f.name} className="text-slate-300">
                    <td className="py-2 font-mono text-slate-500">{f.index}</td>
                    <td className="py-2 font-mono text-[#22D3EE]">{f.name}</td>
                    <td className="py-2">{f.category}</td>
                    <td className="py-2 text-[#94A3B8]">{f.description}</td>
                    <td className="py-2 font-mono">{f.mean_importance.toFixed(4)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </motion.div>
  );
}
