import { Link, useLocation } from "react-router-dom";
import { Menu, Moon, Plus, Sun } from "lucide-react";
import { useTheme } from "../contexts/ThemeContext";
import { useHealth } from "../hooks/useApi";

interface HeaderProps {
  onMenuClick?: () => void;
}

function getRouteSectionTitle(pathname: string): string {
  if (pathname.startsWith("/specialties")) return "Specialties";
  if (pathname.startsWith("/predict")) return "Prediction Workspace";
  if (pathname.startsWith("/results")) return "Assessment Report";
  if (pathname.startsWith("/history")) return "Assessment History";
  if (pathname.startsWith("/models")) return "Model Performance";
  if (pathname.startsWith("/system")) return "System Architecture";
  return "Overview";
}

export function Header({ onMenuClick }: HeaderProps) {
  const { data: health, isError } = useHealth();
  const { theme, toggleTheme } = useTheme();
  const { pathname } = useLocation();
  const sectionTitle = getRouteSectionTitle(pathname);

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
          <Link to="/dashboard" className="text-muted-foreground hover:text-foreground transition-colors hidden sm:inline">
            Clinical Workspace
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

        {/* Clinician RBAC seam chip */}
        <div
          className="hidden md:flex items-center gap-2 rounded-full border border-border bg-background px-2.5 py-1"
          title="Demo Doctor role active (RBAC seam)"
        >
          <span className="flex h-4 w-4 items-center justify-center rounded-full bg-muted text-[9px] font-mono font-semibold text-foreground">
            DD
          </span>
          <span className="text-[11px] font-medium text-muted-foreground">Dr. Demo</span>
        </div>

        {!pathname.startsWith("/predict") && (
          <Link to="/predict/cardiology" className="btn-primary hidden sm:inline-flex py-1.5 px-3">
            <Plus size={13} />
            New Assessment
          </Link>
        )}
      </div>
    </header>
  );
}
