import { Menu, Moon, Sun } from "lucide-react";
import { useTheme } from "../contexts/ThemeContext";
import { useHealth } from "../hooks/useApi";

interface HeaderProps {
  onMenuClick?: () => void;
}

export function Header({ onMenuClick }: HeaderProps) {
  const { data: health, isError } = useHealth();
  const { theme, toggleTheme } = useTheme();

  return (
    <header className="sticky top-0 z-30 flex h-16 items-center justify-between border-b border-slate-200/80 dark:border-slate-800/50 bg-white/85 dark:bg-surface-950/80 backdrop-blur-xl px-4 sm:px-8 no-print">
      <div className="flex items-center gap-3">
        {onMenuClick && (
          <button
            type="button"
            onClick={onMenuClick}
            className="lg:hidden rounded-lg p-2 text-slate-600 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-slate-800 transition-colors"
            aria-label="Open navigation menu"
          >
            <Menu size={18} />
          </button>
        )}
        <div>
          <p className="text-[10px] font-bold uppercase tracking-[0.18em] text-slate-400 dark:text-slate-500">
            Explainable Clinical Decision Support
          </p>
          <h2 className="font-display text-sm font-semibold text-slate-800 dark:text-slate-200 mt-0.5">
            MediXAI Workspace
          </h2>
        </div>
      </div>

      <div className="flex items-center gap-2.5 sm:gap-3">
        {/* API Status */}
        <div
          className="flex items-center gap-2 rounded-full border border-slate-200 dark:border-slate-700/50 bg-slate-100/80 dark:bg-slate-800/40 px-3 py-1.5"
          title={health ? `API ${health.api_version} (${health.environment})` : "API unavailable"}
        >
          <span
            className={`h-2 w-2 rounded-full ${
              health
                ? "bg-accent-500 shadow-[0_0_6px_rgba(16,185,129,0.5)]"
                : isError
                ? "bg-red-400"
                : "bg-slate-400"
            }`}
          />
          <span className="text-[11px] font-semibold text-slate-600 dark:text-slate-400">
            {health ? "API Connected" : isError ? "API Offline" : "Checking..."}
          </span>
        </div>

        {/* Light / Dark Theme Toggle */}
        <button
          type="button"
          onClick={toggleTheme}
          aria-label={`Switch to ${theme === "dark" ? "light" : "dark"} mode`}
          title={`Switch to ${theme === "dark" ? "light" : "dark"} mode`}
          className="flex h-8 w-8 items-center justify-center rounded-full border border-slate-200 dark:border-slate-700/50 bg-slate-100/80 dark:bg-slate-800/40 text-slate-600 dark:text-slate-300 hover:border-accent-500/40 hover:text-accent-600 dark:hover:text-accent-400 transition-colors"
        >
          {theme === "dark" ? <Sun size={15} /> : <Moon size={15} />}
        </button>

        {/* Demo clinician indicator (RBAC seam) */}
        <div
          className="hidden sm:flex items-center gap-2 rounded-full border border-accent-500/25 bg-accent-500/10 px-3 py-1"
          title="Demo Doctor role active (RBAC seam for Milestone 1)"
        >
          <span className="flex h-5 w-5 items-center justify-center rounded-full bg-accent-500/20 text-[10px] font-bold text-accent-700 dark:text-accent-300">
            DR
          </span>
          <span className="text-[11px] font-semibold text-accent-700 dark:text-accent-300">
            Dr. Demo
          </span>
        </div>
      </div>
    </header>
  );
}
