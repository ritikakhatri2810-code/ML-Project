import {
  Activity,
  BarChart3,
  BookOpen,
  CloudRain,
  Compass,
  Database,
  Gauge,
  Menu,
  X,
} from "lucide-react";
import { useState } from "react";
import { NavLink } from "react-router-dom";
import type { HealthResponse } from "../../types/weather";

const NAV_LINKS = [
  { to: "/", label: "Explore Map", icon: Compass },
  { to: "/predict", label: "Forecast", icon: CloudRain },
  { to: "/analytics", label: "Analytics", icon: BarChart3 },
  { to: "/performance", label: "Model", icon: Gauge },
  { to: "/dataset", label: "Dataset", icon: Database },
  { to: "/about", label: "Pipeline", icon: BookOpen },
];

export function TopNav({
  health,
  isOffline,
}: {
  health: HealthResponse | null;
  isOffline: boolean;
}) {
  const [mobileOpen, setMobileOpen] = useState(false);

  return (
    <header className="sticky top-0 z-[1000] border-b border-white/10 bg-[#07111F]/85 backdrop-blur-xl">
      <div className="mx-auto flex h-16 max-w-[1600px] items-center justify-between gap-4 px-4 sm:px-6">
        <NavLink to="/" className="flex items-center gap-2.5">
          <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-gradient-to-br from-[#22D3EE] via-[#38BDF8] to-blue-600 shadow-lg shadow-cyan-500/25">
            <CloudRain className="h-5 w-5 text-[#07111F]" />
          </div>
          <div className="leading-tight">
            <span className="text-base font-bold tracking-tight text-white">
              RainCast <span className="text-[#22D3EE]">AI</span>
            </span>
            <span className="block text-[10px] font-medium tracking-wide text-slate-400">
              INDIA WEATHER INTELLIGENCE
            </span>
          </div>
        </NavLink>

        <nav className="hidden items-center gap-1 rounded-2xl border border-white/10 bg-[#0B1728]/90 p-1 lg:flex">
          {NAV_LINKS.map((item) => {
            const Icon = item.icon;
            return (
              <NavLink
                key={item.to}
                to={item.to}
                end={item.to === "/"}
                className={({ isActive }) =>
                  `flex items-center gap-1.5 rounded-xl px-3.5 py-1.5 text-xs font-medium transition ${
                    isActive
                      ? "bg-gradient-to-r from-[#22D3EE]/20 to-[#38BDF8]/20 text-[#22D3EE] shadow-inner shadow-cyan-500/10 ring-1 ring-[#22D3EE]/40"
                      : "text-slate-300 hover:bg-white/5 hover:text-white"
                  }`
                }
              >
                <Icon className="h-3.5 w-3.5" />
                {item.label}
              </NavLink>
            );
          })}
        </nav>

        <div className="flex items-center gap-2.5">
          <div
            className={`hidden items-center gap-2 rounded-full border px-3 py-1.5 text-xs font-medium sm:inline-flex ${
              isOffline
                ? "border-rose-500/35 bg-rose-500/10 text-rose-300"
                : health?.models_loaded
                  ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-300"
                  : "border-amber-500/30 bg-amber-500/10 text-amber-300"
            }`}
          >
            <Activity className="h-3.5 w-3.5" />
            {isOffline
              ? "API Offline"
              : health?.models_loaded
                ? `Live XGBoost • ${health.available_cities_count} Cities`
                : "Models Unavailable"}
          </div>

          <button
            type="button"
            onClick={() => setMobileOpen((prev) => !prev)}
            className="rounded-xl border border-white/10 bg-[#0B1728] p-2 text-slate-200 lg:hidden"
            aria-label="Toggle navigation"
          >
            {mobileOpen ? <X className="h-4 w-4" /> : <Menu className="h-4 w-4" />}
          </button>
        </div>
      </div>

      {mobileOpen && (
        <div className="border-t border-white/10 bg-[#0B1728] px-4 py-3 lg:hidden">
          <div className="grid grid-cols-2 gap-2">
            {NAV_LINKS.map((item) => {
              const Icon = item.icon;
              return (
                <NavLink
                  key={item.to}
                  to={item.to}
                  end={item.to === "/"}
                  onClick={() => setMobileOpen(false)}
                  className={({ isActive }) =>
                    `flex items-center gap-2 rounded-xl border px-3 py-2.5 text-xs font-medium ${
                      isActive
                        ? "border-[#22D3EE]/50 bg-cyan-400/15 text-[#22D3EE]"
                        : "border-white/5 bg-[#101F33]/60 text-slate-300"
                    }`
                  }
                >
                  <Icon className="h-4 w-4" />
                  {item.label}
                </NavLink>
              );
            })}
          </div>
        </div>
      )}
    </header>
  );
}
