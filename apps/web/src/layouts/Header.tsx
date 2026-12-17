import { Link, useLocation, useNavigate } from "react-router-dom";
import { LogOut, Menu, Moon, Plus, ShieldCheck, Sun } from "lucide-react";
import { useTheme } from "../contexts/ThemeContext";
import { useAuth } from "../contexts/AuthContext";
import { useHealth } from "../hooks/useApi";

interface HeaderProps {
  onMenuClick?: () => void;
}

function getRouteSectionTitle(pathname: string): string {
  if (pathname.startsWith("/intake")) return "Patient Intake";
  if (pathname.startsWith("/specialties")) return "Specialties";
  if (pathname.startsWith("/predict")) return "Prediction Workspace";
  if (pathname.startsWith("/results")) return "Assessment Report";
  if (pathname.startsWith("/history")) return "Assessment History";
  if (pathname.startsWith("/models")) return "Model Performance";
  if (pathname.startsWith("/system")) return "System Architecture";
  if (pathname.startsWith("/admin")) return "Admin Governance";
  return "Overview";
}

export function Header({ onMenuClick }: HeaderProps) {
  const { data: health, isError } = useHealth();
  const { theme, toggleTheme } = useTheme();
  const {
    user,
    isAuthenticated,
    isAdmin,
    isDoctor,
    isAssistant,
    activeDepartment,
    needsDepartmentConfirmation,
    logout,
  } = useAuth();
  const navigate = useNavigate();
  const { pathname } = useLocation();
  const sectionTitle = getRouteSectionTitle(pathname);

  const initials = (user?.name ?? "Guest")
    .split(/\s+/)
    .slice(0, 2)
    .map((part: string) => part[0]?.toUpperCase() ?? "")
    .join("");

  const homeTarget = isAdmin
    ? "/admin"
    : isAssistant
    ? activeDepartment
      ? `/intake/${activeDepartment}`
      : "/intake"
    : activeDepartment
    ? `/predict/${activeDepartment}`
    : "/dashboard";
  const newAssessmentTarget = activeDepartment
    ? `/predict/${activeDepartment}`
    : "/predict/cardiology";

  return (
    <header className="sticky top-0 z-30 flex h-14 items-center justify-between border-b border-border bg-card/95 backdrop-blur-sm px-4 sm:px-8 no-print">
      <div className="flex items-center gap-3 min-w-0">
        {onMenuClick && (
          <button
            type="button"
            onClick={onMenuClick}
            className="lg:hidden rounded-lg p-1.5 text-muted-foreground hover:bg-muted hover:text-foreground transition-colors"
            aria-label="Open navigation menu"
          >
            <Menu size={18} />
          </button>
        )}
        <div className="flex items-center gap-2 text-xs truncate">
          <Link to={homeTarget} className="text-muted-foreground hover:text-foreground transition-colors hidden sm:inline">
            {isAdmin ? "Admin Governance" : "Clinical Workspace"}
          </Link>
          <span className="text-muted-foreground/50 hidden sm:inline">/</span>
          <span className="font-medium text-foreground truncate">{sectionTitle}</span>
        </div>
      </div>

      <div className="flex items-center gap-2 sm:gap-2.5">
        {/* Live API Status */}
        <div
          className="flex items-center gap-2 rounded-full border border-border bg-background px-2.5 py-1"
          title={health ? `API ${health.api_version} (${health.environment})` : "API unavailable"}
        >
          <span
            className={`h-1.5 w-1.5 rounded-full ${
              health
                ? "bg-accent-500"
                : isError
                ? "bg-red-500"
                : "bg-zinc-400"
            }`}
          />
          <span className="text-[11px] font-medium text-muted-foreground">
            {health ? "API Connected" : isError ? "API Offline" : "Checking..."}
          </span>
        </div>

        {/* Light / Dark Theme Toggle */}
        <button
          type="button"
          onClick={toggleTheme}
          aria-label={`Switch to ${theme === "dark" ? "light" : "dark"} mode`}
          title={`Switch to ${theme === "dark" ? "light" : "dark"} mode`}
          className="flex h-8 w-8 items-center justify-center rounded-lg border border-border bg-background text-muted-foreground hover:text-foreground hover:bg-muted transition-colors"
        >
          {theme === "dark" ? <Sun size={14} /> : <Moon size={14} />}
        </button>

        {/* Active DB Authenticated User Chip */}
        {isAuthenticated && user ? (
          <div className="flex items-center gap-1.5">
            {isAdmin && !pathname.startsWith("/admin") && (
              <Link
                to="/admin"
                className="hidden sm:inline-flex items-center gap-1.5 rounded-full border border-emerald-500/35 bg-emerald-950/30 px-2.5 py-1 text-[11px] font-medium text-emerald-300 hover:bg-emerald-900/40"
              >
                <ShieldCheck size={12} />
                <span>Admin</span>
              </Link>
            )}
            <div
              className="hidden md:flex items-center gap-2 rounded-full border border-border bg-background px-2.5 py-1"
              title={`${user.email} (${user.role}${activeDepartment ? ` · ${activeDepartment}` : ""})`}
            >
              <span className="flex h-4 w-4 items-center justify-center rounded-full bg-muted text-[9px] font-mono font-semibold text-foreground">
                {initials}
              </span>
              <span className="text-[11px] font-medium text-foreground">{user.name}</span>
              <span className="rounded border border-border px-1 text-[9px] font-mono uppercase text-muted-foreground">
                {isAssistant
                  ? `${activeDepartment ?? "dept"} assistant`
                  : isDoctor && activeDepartment
                  ? activeDepartment
                  : user.role}
              </span>
            </div>
            <button
              type="button"
              onClick={() => {
                const portal = isAdmin ? "admin" : "doctor";
                logout();
                navigate(`/login?portal=${portal}`, { replace: true });
              }}
              aria-label="Sign out"
              title="Sign out"
              className="flex h-8 w-8 items-center justify-center rounded-lg border border-border bg-background text-muted-foreground hover:text-foreground hover:bg-muted transition-colors"
            >
              <LogOut size={14} />
            </button>
          </div>
        ) : (
          <Link to="/login" className="btn-secondary py-1.5 px-3 text-[11px]">
            Sign In
          </Link>
        )}

        {!isAdmin && !isAssistant && !needsDepartmentConfirmation && !pathname.startsWith("/predict") && (
          <Link to={newAssessmentTarget} className="btn-primary hidden sm:inline-flex py-1.5 px-3">
            <Plus size={13} />
            New Assessment
          </Link>
        )}
      </div>
    </header>
  );
}
