import { NavLink, useLocation } from "react-router-dom";
import {
  Activity,
  BarChart3,
  Brain,
  ClipboardList,
  LayoutDashboard,
  Lock,
  Settings,
  Shield,
  Stethoscope,
  X,
  type LucideIcon,
} from "lucide-react";
import { cn } from "../lib/utils";

const iconMap: Record<string, LucideIcon> = {
  LayoutDashboard,
  Stethoscope,
  Brain,
  ClipboardList,
  BarChart3,
  Settings,
};

const navItems = [
  { to: "/", label: "Dashboard", icon: "LayoutDashboard" },
  { to: "/specialties", label: "Specialties", icon: "Stethoscope" },
  { to: "/predict", label: "Prediction Workspace", icon: "Brain" },
  { to: "/history", label: "Assessment History", icon: "ClipboardList" },
  { to: "/models", label: "Model Performance", icon: "BarChart3" },
  { to: "/system", label: "System & Architecture", icon: "Settings" },
];

const plannedItems = [
  { label: "Feedback Verification" },
  { label: "Model Retraining & Admin" },
];

interface SidebarProps {
  mobileOpen?: boolean;
  onClose?: () => void;
}

export function Sidebar({ mobileOpen = false, onClose }: SidebarProps) {
  const location = useLocation();

  return (
    <>
      {mobileOpen && (
        <div
          className="fixed inset-0 z-30 bg-slate-950/60 backdrop-blur-sm lg:hidden"
          onClick={onClose}
          aria-hidden="true"
        />
      )}

      <aside
        className={cn(
          "fixed left-0 top-0 bottom-0 z-40 flex w-[260px] flex-col border-r transition-transform duration-200",
          "bg-white/95 border-slate-200/80 dark:bg-surface-950/95 dark:border-slate-800/60 backdrop-blur-xl",
          mobileOpen ? "translate-x-0" : "-translate-x-full lg:translate-x-0"
        )}
      >
        {/* Brand */}
        <div className="flex items-center justify-between px-6 py-6 border-b border-slate-200/70 dark:border-slate-800/50">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-accent-500/15 border border-accent-500/30">
              <Activity size={20} className="text-accent-600 dark:text-accent-400" />
            </div>
            <div>
              <h1 className="font-display text-[15px] font-bold text-slate-900 dark:text-white tracking-tight">
                MediXAI
              </h1>
              <p className="text-[11px] text-slate-500 font-medium">
                Asthra Foundation
              </p>
            </div>
          </div>

          {onClose && (
            <button
              type="button"
              onClick={onClose}
              className="lg:hidden rounded-lg p-1.5 text-slate-500 hover:bg-slate-100 dark:hover:bg-slate-800"
              aria-label="Close navigation menu"
            >
              <X size={18} />
            </button>
          )}
        </div>

        {/* Navigation */}
        <nav aria-label="Primary navigation" className="flex-1 overflow-y-auto px-3 py-4 space-y-1">
          <p className="px-3 pb-2 text-[10px] font-bold uppercase tracking-[0.2em] text-slate-400 dark:text-slate-600">
            Clinical Workspace
          </p>
          {navItems.map(({ to, label, icon }) => {
            const Icon = iconMap[icon] ?? LayoutDashboard;
            const isActive =
              to === "/"
                ? location.pathname === "/"
                : location.pathname.startsWith(to);
            return (
              <NavLink
                key={to}
                to={to}
                onClick={onClose}
                className={cn(
                  "flex items-center gap-3 rounded-xl px-3 py-2.5 text-[13px] font-medium transition-all duration-200",
                  isActive
                    ? "bg-accent-500/10 text-accent-700 dark:text-accent-400 border border-accent-500/25"
                    : "text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-200 hover:bg-slate-100 dark:hover:bg-slate-800/50 border border-transparent"
                )}
              >
                <Icon size={17} />
                <span>{label}</span>
              </NavLink>
            );
          })}

          <div className="pt-5">
            <p className="px-3 pb-2 text-[10px] font-bold uppercase tracking-[0.2em] text-slate-400 dark:text-slate-600">
              Future Milestones
            </p>
            <div className="space-y-1">
              {plannedItems.map((item) => (
                <div
                  key={item.label}
                  className="flex items-center justify-between rounded-xl px-3 py-2 text-[12px] text-slate-400 dark:text-slate-600 cursor-not-allowed"
                  title="Planned in later milestone — not yet implemented"
                >
                  <span className="flex items-center gap-2.5 truncate">
                    <Lock size={13} className="shrink-0" />
                    <span className="truncate">{item.label}</span>
                  </span>
                  <span className="rounded-full bg-slate-100 dark:bg-slate-800/80 border border-slate-200 dark:border-slate-700/60 px-2 py-0.5 text-[9px] font-semibold uppercase tracking-wider text-slate-500">
                    Planned
                  </span>
                </div>
              ))}
            </div>
          </div>
        </nav>

        {/* Footer */}
        <div className="mx-4 mb-5 rounded-xl border border-slate-200 dark:border-slate-800/60 bg-slate-50 dark:bg-slate-900/50 p-4">
          <div className="flex items-center gap-2 text-xs font-semibold text-slate-700 dark:text-slate-300">
            <Shield size={13} className="text-accent-600 dark:text-accent-500" />
            Human-led by design
          </div>
          <p className="mt-1.5 text-[11px] leading-relaxed text-slate-500">
            All AI outputs require physician review. Experimental decision support only.
          </p>
        </div>
      </aside>
    </>
  );
}
