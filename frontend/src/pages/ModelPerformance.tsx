import { motion } from "framer-motion";
import { BarChart3, Grid2X2, Image as ImageIcon, Info } from "lucide-react";
import { useState } from "react";
import {
  ErrorPanel,
  LoadingPanel,
} from "../components/common/StatusStates";
import { plotUrl } from "../services/api";
import type { ModelsMetricsResponse } from "../types/weather";

export function ModelPerformance({
  metrics,
  loading,
  error,
  onRetry,
}: {
  metrics: ModelsMetricsResponse | null;
  loading: boolean;
  error: string | null;
  onRetry: () => void;
}) {
  const [showPngs, setShowPngs] = useState(false);

  if (loading && !metrics) {
    return <LoadingPanel label="Loading saved model evaluation reports..." />;
  }

  if (error && !metrics) {
    return <ErrorPanel message={error} onRetry={onRetry} />;
  }

  if (!metrics) return null;

  const clsRep = metrics.classification_report;
  const regRep = metrics.regression_report;
  const testCls = clsRep.test_metrics;
  const testReg = regRep.test_metrics;
  const cm = testCls.confusion_matrix;
  const meta = metrics.training_metadata;
  const config = metrics.training_config;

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
            Held-Out Test Evaluation (2022–2025)
          </p>
          <h1 className="mt-1 text-2xl font-bold tracking-tight text-[#F8FAFC]">
            Model Performance &amp; Baselines
          </h1>
          <p className="mt-1 text-sm text-[#94A3B8]">
            Evaluated on {testCls.samples.toLocaleString()} test samples at
            validation-tuned threshold {clsRep.decision_threshold}.
          </p>
        </div>

        <button
          type="button"
          onClick={() => setShowPngs((prev) => !prev)}
          className="inline-flex items-center gap-2 rounded-xl border border-slate-700 bg-[#101F33] px-3.5 py-2 text-xs font-medium text-slate-200 transition hover:border-[#22D3EE]/50"
        >
          <ImageIcon className="h-4 w-4 text-[#22D3EE]" />
          {showPngs ? "Show Interactive Cards" : "View Saved Report PNGs"}
        </button>
      </div>

      <section className="rounded-2xl border border-slate-800/80 bg-[#101F33]/85 p-6">
        <h2 className="flex items-center gap-2 text-lg font-semibold text-[#F8FAFC]">
          <BarChart3 className="h-5 w-5 text-[#22D3EE]" />
          Model 1: XGBoost Classifier (Rain Occurrence &gt; 0.1 mm)
        </h2>

        <div className="mt-4 grid grid-cols-2 gap-3 sm:grid-cols-4 xl:grid-cols-7">
          <MetricBox label="Accuracy" value={`${(testCls.accuracy * 100).toFixed(2)}%`} hint="Overall correct rate" />
          <MetricBox label="Precision" value={`${(testCls.precision * 100).toFixed(2)}%`} hint="Predicted rain accuracy" />
          <MetricBox label="Recall" value={`${(testCls.recall * 100).toFixed(2)}%`} hint="Rainy days detected" />
          <MetricBox label="F1 Score" value={testCls.f1_score.toFixed(4)} hint="Precision/Recall balance" />
          <MetricBox label="ROC-AUC" value={testCls.roc_auc?.toFixed(4) ?? "—"} hint="Ranking discrimination" />
          <MetricBox label="PR-AUC" value={testCls.pr_auc?.toFixed(4) ?? "—"} hint="Precision-Recall area" />
          <MetricBox label="Brier Score" value={testCls.brier_score.toFixed(4)} hint="Probability calibration" />
        </div>

        <div className="mt-6 grid grid-cols-1 gap-6 xl:grid-cols-12">
          <div className="xl:col-span-7">
            <h3 className="text-sm font-semibold text-slate-200">
              Classification Baseline Comparison (Test Set)
            </h3>
            <div className="mt-3 overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-800 text-[#94A3B8]">
                    <th className="pb-2">Model</th>
                    <th className="pb-2">Accuracy</th>
                    <th className="pb-2">Precision</th>
                    <th className="pb-2">Recall</th>
                    <th className="pb-2">F1</th>
                    <th className="pb-2">ROC-AUC</th>
                    <th className="pb-2">Brier</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70">
                  <tr className="bg-cyan-500/10 font-semibold text-white">
                    <td className="py-2.5 text-[#22D3EE]">XGBClassifier (t=0.55)</td>
                    <td className="py-2.5 font-mono">{testCls.accuracy.toFixed(4)}</td>
                    <td className="py-2.5 font-mono">{testCls.precision.toFixed(4)}</td>
                    <td className="py-2.5 font-mono">{testCls.recall.toFixed(4)}</td>
                    <td className="py-2.5 font-mono">{testCls.f1_score.toFixed(4)}</td>
                    <td className="py-2.5 font-mono">{testCls.roc_auc?.toFixed(4)}</td>
                    <td className="py-2.5 font-mono">{testCls.brier_score.toFixed(4)}</td>
                  </tr>
                  {Object.entries(clsRep.baselines_on_test).map(([name, blk]) => (
                    <tr key={name} className="text-slate-300">
                      <td className="py-2.5">{name}</td>
                      <td className="py-2.5 font-mono">{blk.accuracy.toFixed(4)}</td>
                      <td className="py-2.5 font-mono">{blk.precision.toFixed(4)}</td>
                      <td className="py-2.5 font-mono">{blk.recall.toFixed(4)}</td>
                      <td className="py-2.5 font-mono">{blk.f1_score.toFixed(4)}</td>
                      <td className="py-2.5 font-mono">{blk.roc_auc?.toFixed(4)}</td>
                      <td className="py-2.5 font-mono">{blk.brier_score.toFixed(4)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          <div className="xl:col-span-5">
            <h3 className="flex items-center gap-2 text-sm font-semibold text-slate-200">
              <Grid2X2 className="h-4 w-4 text-[#22D3EE]" />
              Confusion Matrix
            </h3>
            {showPngs && metrics.available_plots.includes("confusion_matrix") ? (
              <img
                src={plotUrl("confusion_matrix")}
                alt="Saved Confusion Matrix"
                className="mt-3 w-full rounded-xl border border-slate-800 bg-white object-contain"
              />
            ) : (
              <div className="mt-3 grid grid-cols-2 gap-3">
                <CmCell label="True Negative" sub="Actual Dry • Pred Dry" value={cm.tn} tone="emerald" />
                <CmCell label="False Positive" sub="Actual Dry • Pred Rain" value={cm.fp} tone="amber" />
                <CmCell label="False Negative" sub="Actual Rain • Pred Dry" value={cm.fn} tone="rose" />
                <CmCell label="True Positive" sub="Actual Rain • Pred Rain" value={cm.tp} tone="cyan" />
              </div>
            )}
          </div>
        </div>
      </section>

      <section className="rounded-2xl border border-slate-800/80 bg-[#101F33]/85 p-6">
        <h2 className="text-lg font-semibold text-[#F8FAFC]">
          Model 2: XGBoost Regressor (Next-Day Precipitation Amount in mm)
        </h2>

        <div className="mt-4 grid grid-cols-2 gap-3 sm:grid-cols-4">
          <MetricBox label="MAE" value={`${testReg.mae_mm.toFixed(4)} mm`} hint="Mean absolute error overall" />
          <MetricBox label="RMSE" value={`${testReg.rmse_mm.toFixed(4)} mm`} hint="Penalizes large heavy-rain errors" />
          <MetricBox label="R² Score" value={testReg.r2_score?.toFixed(4) ?? "—"} hint="Variance explained" />
          <MetricBox
            label="Rainy-Day MAE"
            value={testReg.rainy_day_mae_mm ? `${testReg.rainy_day_mae_mm.toFixed(4)} mm` : "—"}
            hint={`Over ${testReg.rainy_day_samples.toLocaleString()} rainy test samples`}
          />
        </div>

        <div className="mt-6 overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-800 text-[#94A3B8]">
                <th className="pb-2">Model</th>
                <th className="pb-2">MAE (mm)</th>
                <th className="pb-2">RMSE (mm)</th>
                <th className="pb-2">R²</th>
                <th className="pb-2">Rainy-Day MAE (mm)</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              <tr className="bg-cyan-500/10 font-semibold text-white">
                <td className="py-2.5 text-[#22D3EE]">XGBRegressor</td>
                <td className="py-2.5 font-mono">{testReg.mae_mm.toFixed(4)}</td>
                <td className="py-2.5 font-mono">{testReg.rmse_mm.toFixed(4)}</td>
                <td className="py-2.5 font-mono">{testReg.r2_score?.toFixed(4)}</td>
                <td className="py-2.5 font-mono">{testReg.rainy_day_mae_mm?.toFixed(4)}</td>
              </tr>
              {Object.entries(regRep.baselines_on_test).map(([name, blk]) => (
                <tr key={name} className="text-slate-300">
                  <td className="py-2.5">{name}</td>
                  <td className="py-2.5 font-mono">{blk.mae_mm.toFixed(4)}</td>
                  <td className="py-2.5 font-mono">{blk.rmse_mm.toFixed(4)}</td>
                  <td className="py-2.5 font-mono">{blk.r2_score?.toFixed(4)}</td>
                  <td className="py-2.5 font-mono">{blk.rainy_day_mae_mm?.toFixed(4)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="rounded-2xl border border-slate-800/80 bg-[#101F33]/85 p-5">
          <h3 className="text-sm font-semibold text-[#F8FAFC]">
            Architecture &amp; Training Configuration
          </h3>
          <div className="mt-3 grid grid-cols-2 gap-2.5 text-xs">
            <MetricBox label="Features" value={String(metrics.feature_schema.feature_count)} hint="Causal float32 vector" />
            <MetricBox label="Tree Method" value={`${String(config.classifier_params.tree_method)} (n_jobs=${String(config.classifier_params.n_jobs)})`} hint="CPU histogram trees" />
            <MetricBox label="Train / Val / Test" value={`${meta.split_sample_counts?.train.toLocaleString()} / ${meta.split_sample_counts?.validation.toLocaleString()} / ${meta.split_sample_counts?.test.toLocaleString()}`} hint="Chronological target_date split" />
            <MetricBox label="Runtime / Peak RAM" value={`${meta.timings_seconds?.total_pipeline}s / ${meta.peak_memory_mb} MB`} hint="Measured on Intel i7-1355U" />
          </div>
        </div>

        <div className="rounded-2xl border border-amber-500/30 bg-amber-500/5 p-5">
          <h3 className="flex items-center gap-2 text-sm font-semibold text-amber-200">
            <Info className="h-4 w-4 text-amber-400" />
            Data Audit Note: 5,703 vs 6,154 Rainy Test Samples
          </h3>
          <p className="mt-2 text-xs leading-relaxed text-amber-100/90">
            {metrics.audit_note}
          </p>
        </div>
      </div>
    </motion.div>
  );
}

function MetricBox({ label, value, hint }: { label: string; value: string; hint: string }) {
  return (
    <div className="rounded-xl border border-slate-800 bg-[#0B1728] p-3.5">
      <div className="text-[11px] text-[#94A3B8]">{label}</div>
      <div className="mt-1 font-mono text-base font-bold text-[#F8FAFC]">{value}</div>
      <div className="mt-0.5 text-[10px] text-slate-500">{hint}</div>
    </div>
  );
}

function CmCell({
  label,
  sub,
  value,
  tone,
}: {
  label: string;
  sub: string;
  value: number;
  tone: "emerald" | "amber" | "rose" | "cyan";
}) {
  const cls = {
    emerald: "border-emerald-500/35 bg-emerald-500/10 text-emerald-300",
    amber: "border-amber-500/35 bg-amber-500/10 text-amber-300",
    rose: "border-rose-500/35 bg-rose-500/10 text-rose-300",
    cyan: "border-cyan-500/35 bg-cyan-500/10 text-[#22D3EE]",
  }[tone];
  return (
    <div className={`rounded-xl border p-3.5 ${cls}`}>
      <div className="text-xs font-semibold">{label}</div>
      <div className="mt-1.5 font-mono text-xl font-bold text-white">
        {value.toLocaleString()}
      </div>
      <div className="mt-0.5 text-[10px] text-slate-300/80">{sub}</div>
    </div>
  );
}
