import { Link, NavLink, useLocation, useNavigate } from "react-router-dom";
import {
  Activity,
  BarChart3,
  ClipboardList,
  ClipboardPlus,
  LayoutDashboard,
  Lock,
  LogOut,
  Settings,
  ShieldCheck,
  Stethoscope,
  X,
  type LucideIcon,
} from "lucide-react";
import { getSpecialtyMeta, NAV_LINKS, PLANNED_MILESTONES } from "../lib/constants";
import { useAuth } from "../contexts/AuthContext";
import { cn } from "../lib/utils";

const iconMap: Record<string, LucideIcon> = {
  LayoutDashboard,
  Stethoscope,
  Activity,
  ClipboardList,
  ClipboardPlus,
  BarChart3,
  Settings,
};

interface SidebarProps {
  mobileOpen?: boolean;
  onClose?: () => void;
}

export function Sidebar({ mobileOpen = false, onClose }: SidebarProps) {
  const location = useLocation();
  const navigate = useNavigate();
  const { isAuthenticated, isAdmin, isDoctor, isAssistant, activeDepartment, logout } = useAuth();

  const deptLabel = activeDepartment ? getSpecialtyMeta(activeDepartment).label : null;

  const visibleLinks = isAdmin
    ? NAV_LINKS.filter((item) => item.to === "/system")
    : isAssistant
    ? [
        {
          to: activeDepartment ? `/intake/${activeDepartment}` : "/intake",
          label: deptLabel ? `${deptLabel} Patient Intake` : "Patient Intake",
          icon: "ClipboardPlus",
        },
      ]
    : isDoctor && activeDepartment
    ? NAV_LINKS.filter((item) => item.to !== "/specialties").map((item) => {
        if (item.to === "/predict") {
          return {
            ...item,
            to: `/predict/${activeDepartment}`,
            label: `${deptLabel} Workspace`,
          };
        }
        if (item.to === "/models") {
          return {
            ...item,
            to: `/models/${activeDepartment}`,
            label: `${deptLabel} Model Info`,
          };
        }
        return item;
      })
    : NAV_LINKS;

  return (
    <>
      {mobileOpen && (
        <div
          className="fixed inset-0 z-30 bg-black/70 backdrop-blur-sm lg:hidden"
          onClick={onClose}
          aria-hidden="true"
        />
      )}

      <aside
        className={cn(
          "fixed left-0 top-0 bottom-0 z-40 flex w-[248px] flex-col border-r border-border bg-card transition-transform duration-200",
          mobileOpen ? "translate-x-0" : "-translate-x-full lg:translate-x-0"
        )}
      >
        {/* Brand */}
        <div className="flex h-14 items-center justify-between px-5 border-b border-border">
          <Link to="/" className="flex items-center gap-2.5 group" title="Return to MediXAI Landing Page">
            <div className="flex h-8 w-8 items-center justify-center rounded-lg border border-border bg-muted text-foreground group-hover:border-zinc-500 transition-colors">
              <Activity size={16} strokeWidth={2} />
            </div>
            <div className="leading-none">
              <span className="font-display text-sm font-semibold text-foreground tracking-tight block">
                MediXAI
              </span>
              <span className="text-[10px] text-muted-foreground mt-0.5 block">
                {isAdmin
                  ? "Admin Governance"
                  : isAssistant && deptLabel
                  ? `${deptLabel} Intake`
                  : deptLabel
                  ? `${deptLabel} Department`
                  : "Clinical Workspace"}
              </span>
            </div>
          </Link>

          {onClose && (
            <button
              type="button"
              onClick={onClose}
              className="lg:hidden rounded-md p-1.5 text-muted-foreground hover:bg-muted hover:text-foreground"
              aria-label="Close navigation menu"
            >
              <X size={16} />
            </button>
          )}
        </div>

        {/* Navigation */}
        <nav aria-label="Primary navigation" className="flex-1 overflow-y-auto px-3 py-4 space-y-1">
          <p className="px-2.5 pb-1.5 text-[10px] font-medium uppercase tracking-[0.14em] text-muted-foreground">
            {isAdmin
              ? "Shared Tools"
              : isAssistant
              ? "Patient Intake"
              : deptLabel
              ? `${deptLabel} Workspace`
              : "Workspace"}
          </p>
          {visibleLinks.map(({ to, label, icon }) => {
            const Icon = iconMap[icon] ?? LayoutDashboard;
            const isActive =
              to === "/dashboard"
                ? location.pathname === "/dashboard"
                : location.pathname.startsWith(to);
            return (
              <NavLink
                key={to}
                to={to}
                onClick={onClose}
                className={cn(
                  "flex items-center justify-between rounded-lg px-2.5 py-2 text-[13px] transition-colors",
                  isActive
                    ? "bg-muted text-foreground font-medium"
                    : "text-muted-foreground hover:text-foreground hover:bg-muted/60"
                )}
              >
                <span className="flex items-center gap-2.5 truncate">
                  <Icon size={15} strokeWidth={1.75} className="shrink-0" />
                  <span className="truncate">{label}</span>
                </span>
                {isActive && <span className="h-1.5 w-1.5 rounded-full bg-accent-500 shrink-0" />}
              </NavLink>
            );
          })}

          {(isAdmin || !isAuthenticated) && (
            <div className="pt-5">
              <p className="px-2.5 pb-1.5 text-[10px] font-medium uppercase tracking-[0.14em] text-muted-foreground">
                Governance & Admin
              </p>
              <div className="space-y-1">
                {isAdmin ? (
                  <>
                    <NavLink
                      to="/admin"
                      onClick={onClose}
                      className={({ isActive }) =>
                        cn(
                          "flex items-center justify-between rounded-lg px-2.5 py-2 text-[13px] transition-colors",
                          isActive
                            ? "bg-muted text-foreground font-medium"
                            : "text-muted-foreground hover:text-foreground hover:bg-muted/60"
                        )
                      }
                    >
                      <span className="flex items-center gap-2.5 truncate">
                        <ShieldCheck size={15} strokeWidth={1.75} className="shrink-0 text-emerald-400" />
                        <span className="truncate">Admin Review & Doctors</span>
                      </span>
                    </NavLink>

                    {PLANNED_MILESTONES.map((item) => (
                      <div
                        key={item.label}
                        className="flex items-center justify-between rounded-lg px-2.5 py-1.5 text-[12px] text-muted-foreground/70 cursor-not-allowed"
                        title="Planned in a future phase — not yet active"
                      >
                        <span className="flex items-center gap-2 truncate">
                          <Lock size={12} strokeWidth={1.75} className="shrink-0" />
                          <span className="truncate">{item.label}</span>
                        </span>
                        <span className="rounded border border-border bg-background px-1.5 py-0.5 text-[9px] font-mono uppercase text-muted-foreground">
                          Planned
                        </span>
                      </div>
                    ))}
                  </>
                ) : (
                  <Link
                    to="/login?portal=admin"
                    onClick={onClose}
                    className="flex items-center justify-between rounded-lg px-2.5 py-1.5 text-[12px] text-muted-foreground hover:text-foreground hover:bg-muted/60 transition-colors"
                  >
                    <span className="flex items-center gap-2 truncate">
                      <Lock size={12} strokeWidth={1.75} className="shrink-0" />
                      <span className="truncate">Admin Governance Login</span>
                    </span>
                  </Link>
                )}
              </div>
            </div>
          )}
        </nav>

        {/* Sign Out & Governance Footer */}
        <div className="mx-3 mb-4 space-y-2.5">
          {isAuthenticated && (
            <button
              type="button"
              onClick={() => {
                const portal = isAdmin ? "admin" : "doctor";
                logout();
                onClose?.();
                navigate(`/login?portal=${portal}`, { replace: true });
              }}
              className="flex w-full items-center gap-2 rounded-lg border border-border bg-background px-3 py-2 text-xs text-muted-foreground hover:text-foreground hover:bg-muted transition-colors"
            >
              <LogOut size={13} className="shrink-0" />
              <span>Sign Out</span>
            </button>
          )}
          <div className="rounded-lg border border-border bg-background p-3.5">
            <div className="flex items-center gap-2 text-xs font-medium text-foreground">
              <ShieldCheck size={14} className="text-accent-500 shrink-0" />
              <span>Human-led by design</span>
            </div>
            <p className="mt-1 text-[11px] leading-relaxed text-muted-foreground">
              AI outputs require clinician review. Experimental decision support only.
            </p>
          </div>
        </div>
      </aside>
    </>
  );
}
