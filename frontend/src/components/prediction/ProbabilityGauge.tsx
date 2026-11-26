import { motion } from "framer-motion";

export function ProbabilityGauge({
  probabilityPct,
  thresholdPct,
  willRain,
}: {
  probabilityPct: number;
  thresholdPct: number;
  willRain: boolean;
}) {
  const radius = 56;
  const circumference = 2 * Math.PI * radius;
  const clamped = Math.max(0, Math.min(100, probabilityPct));
  const offset = circumference - (clamped / 100) * circumference;

  return (
    <div className="flex flex-col items-center justify-center">
      <div className="relative flex h-36 w-36 items-center justify-center">
        <svg className="h-36 w-36 -rotate-90" viewBox="0 0 140 140">
          <circle
            cx="70"
            cy="70"
            r={radius}
            fill="none"
            stroke="#172B45"
            strokeWidth="12"
          />
          <motion.circle
            cx="70"
            cy="70"
            r={radius}
            fill="none"
            stroke={willRain ? "#22D3EE" : "#10B981"}
            strokeWidth="12"
            strokeLinecap="round"
            strokeDasharray={circumference}
            initial={{ strokeDashoffset: circumference }}
            animate={{ strokeDashoffset: offset }}
            transition={{ duration: 0.7, ease: "easeOut" }}
          />
        </svg>
        <div className="absolute inset-0 flex flex-col items-center justify-center text-center">
          <span className="text-2xl font-extrabold text-[#F8FAFC]">
            {clamped.toFixed(1)}%
          </span>
          <span
            className={`text-[11px] font-semibold uppercase tracking-wider ${
              willRain ? "text-[#22D3EE]" : "text-emerald-400"
            }`}
          >
            {willRain ? "Rain" : "No Rain"}
          </span>
        </div>
      </div>
      <p className="mt-1 text-[11px] text-[#94A3B8]">
        Decision threshold: <span className="font-mono text-amber-300">{thresholdPct.toFixed(0)}%</span>
      </p>
    </div>
  );
}
