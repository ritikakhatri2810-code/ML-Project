import {
  AlertTriangle,
  CloudOff,
  History,
  Inbox,
  RefreshCw,
} from "lucide-react";

export function HistoricalNoticeBanner({ notice }: { notice: string }) {
  return (
    <div className="flex items-start gap-3 rounded-xl border border-cyan-500/35 bg-cyan-500/10 px-4 py-3 text-sm text-cyan-100">
      <History className="mt-0.5 h-5 w-5 shrink-0 text-[#22D3EE]" />
      <div>
        <span className="mr-2 inline-flex items-center rounded-md border border-cyan-400/40 bg-cyan-400/15 px-2 py-0.5 text-[11px] font-semibold tracking-wider text-[#22D3EE]">
          HISTORICAL ERA5 DEMONSTRATION
        </span>
        <span className="text-xs text-cyan-100/90 sm:text-sm">{notice}</span>
      </div>
    </div>
  );
}

export function ApiOfflineBanner({
  message,
  onRetry,
  retrying = false,
}: {
  message: string;
  onRetry: () => void;
  retrying?: boolean;
}) {
  return (
    <div className="rounded-xl border border-rose-500/35 bg-rose-500/10 p-4 text-rose-100">
      <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <div className="flex items-start gap-3">
          <CloudOff className="mt-0.5 h-5 w-5 shrink-0 text-rose-400" />
          <div className="space-y-1">
            <p className="text-sm font-semibold text-rose-200">Backend API Offline</p>
            <p className="text-xs text-rose-200/80">{message}</p>
            <code className="inline-block rounded bg-[#07111F]/90 px-2 py-1 text-[11px] text-[#38BDF8]">
              .venv/bin/uvicorn backend.main:app --host 127.0.0.1 --port 8000
            </code>
          </div>
        </div>
        <button
          type="button"
          onClick={onRetry}
          disabled={retrying}
          className="inline-flex shrink-0 items-center justify-center gap-2 rounded-lg border border-rose-400/40 bg-rose-500/20 px-3 py-2 text-xs font-medium text-rose-100 transition hover:bg-rose-500/30 disabled:opacity-50"
        >
          <RefreshCw className={`h-3.5 w-3.5 ${retrying ? "animate-spin" : ""}`} />
          {retrying ? "Checking..." : "Retry Connection"}
        </button>
      </div>
    </div>
  );
}

export function LoadingPanel({ label = "Loading RainCast AI data..." }: { label?: string }) {
  return (
    <div className="rounded-2xl border border-slate-800/80 bg-[#101F33]/80 p-6">
      <div className="animate-pulse space-y-4">
        <div className="flex items-center gap-3">
          <div className="h-4 w-4 rounded-full bg-cyan-400/40" />
          <div className="h-4 w-52 rounded bg-slate-800" />
        </div>
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
          <div className="h-24 rounded-xl bg-[#0B1728]" />
          <div className="h-24 rounded-xl bg-[#0B1728]" />
          <div className="h-24 rounded-xl bg-[#0B1728]" />
        </div>
        <div className="h-56 rounded-xl bg-[#0B1728]" />
      </div>
      <p className="mt-4 text-xs text-[#94A3B8]">{label}</p>
    </div>
  );
}

export function ErrorPanel({
  title = "Unable to load data",
  message,
  onRetry,
}: {
  title?: string;
  message: string;
  onRetry?: () => void;
}) {
  return (
    <div className="flex flex-col items-start justify-between gap-4 rounded-2xl border border-rose-500/30 bg-[#101F33]/90 p-6 sm:flex-row sm:items-center">
      <div className="flex items-start gap-3">
        <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-rose-400" />
        <div>
          <h3 className="text-sm font-semibold text-[#F8FAFC]">{title}</h3>
          <p className="mt-1 text-xs text-[#94A3B8]">{message}</p>
        </div>
      </div>
      {onRetry && (
        <button
          type="button"
          onClick={onRetry}
          className="inline-flex items-center gap-2 rounded-lg border border-cyan-500/35 bg-cyan-500/15 px-3 py-2 text-xs font-medium text-cyan-200 transition hover:bg-cyan-500/25"
        >
          <RefreshCw className="h-3.5 w-3.5" />
          Try Again
        </button>
      )}
    </div>
  );
}

export function EmptyState({
  title,
  description,
}: {
  title: string;
  description: string;
}) {
  return (
    <div className="flex flex-col items-center justify-center rounded-2xl border border-dashed border-slate-700/80 bg-[#0B1728]/60 px-6 py-12 text-center">
      <Inbox className="h-10 w-10 text-slate-500" />
      <h3 className="mt-3 text-sm font-semibold text-slate-200">{title}</h3>
      <p className="mt-1 max-w-md text-xs text-[#94A3B8]">{description}</p>
    </div>
  );
}
