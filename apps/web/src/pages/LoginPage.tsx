import { useEffect, useState } from "react";
import { Link, useLocation, useNavigate, useSearchParams } from "react-router-dom";
import {
  Activity,
  ArrowLeft,
  Loader2,
  Lock,
  ShieldCheck,
  Stethoscope,
} from "lucide-react";
import { useAuth } from "../contexts/AuthContext";
import { useDemoAccounts } from "../hooks/useApi";
import { PasswordInput } from "../components/common/PasswordInput";
import type { DemoAccountInfo, UserData } from "../api/types";

function resolvePostLoginPath(loggedIn: UserData, fromPath?: string): string {
  if (loggedIn.role === "admin") {
    return "/admin";
  }
  const activeDept = loggedIn.department?.trim().toLowerCase();
  if (loggedIn.role === "assistant") {
    return activeDept ? `/intake/${activeDept}` : "/intake";
  }
  if (loggedIn.department_confirmed === false) {
    return "/setup-department";
  }
  if (!activeDept) {
    return "/dashboard";
  }
  if (
    fromPath &&
    !fromPath.startsWith("/admin") &&
    !fromPath.startsWith("/setup-department") &&
    !fromPath.startsWith("/intake") &&
    (!fromPath.startsWith("/predict/") || fromPath === `/predict/${activeDept}`)
  ) {
    return fromPath;
  }
  return `/predict/${activeDept}`;
}

export function LoginPage() {
  const {
    login,
    user,
    isAuthenticated,
    isAdmin,
    isAssistant,
    activeDepartment,
    needsDepartmentConfirmation,
  } = useAuth();
  const navigate = useNavigate();
  const location = useLocation();
  const [searchParams] = useSearchParams();
  const { data: demoPayload } = useDemoAccounts();

  const portalParam = searchParams.get("portal");
  const initialPortal: "doctor" | "admin" = portalParam === "admin" ? "admin" : "doctor";

  const [portalHint, setPortalHint] = useState<"doctor" | "admin">(initialPortal);
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    setPortalHint(initialPortal);
  }, [initialPortal]);

  useEffect(() => {
    if (isAuthenticated && user) {
      if (isAdmin) {
        navigate("/admin", { replace: true });
        return;
      }
      if (isAssistant) {
        navigate(activeDepartment ? `/intake/${activeDepartment}` : "/intake", {
          replace: true,
        });
        return;
      }
      if (needsDepartmentConfirmation) {
        navigate("/setup-department", { replace: true });
        return;
      }
      const fallback = activeDepartment ? `/predict/${activeDepartment}` : "/dashboard";
      const fromPath = (location.state as { from?: string } | null)?.from;
      const target =
        fromPath &&
        !fromPath.startsWith("/admin") &&
        !fromPath.startsWith("/setup-department") &&
        !fromPath.startsWith("/intake") &&
        (!fromPath.startsWith("/predict/") ||
          (activeDepartment ? fromPath === `/predict/${activeDepartment}` : false))
          ? fromPath
          : fallback;
      navigate(target, { replace: true });
    }
  }, [
    isAuthenticated,
    user,
    isAdmin,
    isAssistant,
    activeDepartment,
    needsDepartmentConfirmation,
    navigate,
    location.state,
  ]);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    setIsSubmitting(true);
    try {
      const loggedIn = await login(email, password);
      const fromPath = (location.state as { from?: string } | null)?.from;
      navigate(resolvePostLoginPath(loggedIn, fromPath), { replace: true });
    } catch (err) {
      setError(err instanceof Error ? err.message : "Authentication failed.");
    } finally {
      setIsSubmitting(false);
    }
  };

  const fillDemoAccount = (acc: DemoAccountInfo) => {
    setError(null);
    setPortalHint(acc.role === "admin" ? "admin" : "doctor");
    setEmail(acc.email);
    setPassword(acc.password);
  };

  const demoAccounts = demoPayload?.demo_mode ? demoPayload.accounts : [];

  return (
    <div className="min-h-screen bg-background text-foreground flex flex-col">
      <header className="border-b border-border bg-background/95 px-4 sm:px-8 h-14 flex items-center justify-between">
        <Link to="/" className="flex items-center gap-2.5">
          <div className="flex h-8 w-8 items-center justify-center rounded-lg border border-border bg-card text-foreground">
            <Activity size={16} strokeWidth={2} />
          </div>
          <span className="font-display text-sm font-semibold tracking-tight">MediXAI</span>
        </Link>

        <Link
          to="/"
          className="inline-flex items-center gap-1.5 text-xs font-medium text-muted-foreground hover:text-foreground transition-colors"
        >
          <ArrowLeft size={13} />
          Back to Home
        </Link>
      </header>

      <main className="flex-1 flex items-center justify-center p-4 sm:p-8">
        <div className="w-full max-w-md space-y-5">
          {/* Portal Switcher Banner */}
          <div className="grid grid-cols-2 gap-1.5 rounded-xl border border-border bg-card p-1">
            <button
              type="button"
              onClick={() => setPortalHint("doctor")}
              className={`flex items-center justify-center gap-2 rounded-lg py-2 px-3 text-xs font-medium transition-colors ${
                portalHint === "doctor"
                  ? "bg-muted text-foreground border border-border"
                  : "text-muted-foreground hover:text-foreground"
              }`}
            >
              <Stethoscope size={14} />
              <span>Doctor Portal</span>
            </button>
            <button
              type="button"
              onClick={() => setPortalHint("admin")}
              className={`flex items-center justify-center gap-2 rounded-lg py-2 px-3 text-xs font-medium transition-colors ${
                portalHint === "admin"
                  ? "bg-muted text-foreground border border-border"
                  : "text-muted-foreground hover:text-foreground"
              }`}
            >
              <ShieldCheck size={14} />
              <span>Admin Governance</span>
            </button>
          </div>

          <div className="surface-card p-6 space-y-5">
            <div className="flex items-start justify-between gap-3">
              <div>
                <h1 className="font-display text-xl font-semibold text-foreground">
                  {portalHint === "admin" ? "Admin Portal Sign In" : "Doctor Portal Sign In"}
                </h1>
                <p className="mt-1 text-xs text-muted-foreground">
                  {portalHint === "admin"
                    ? "Sign in with Administrator credentials to provision doctors, review clinician feedback, and manage governance queues."
                    : "Sign in with your administrator-provisioned clinician credentials to open your department workspace."}
                </p>
              </div>
              <Lock size={16} className="text-muted-foreground shrink-0 mt-1" />
            </div>

            {error && (
              <div
                role="alert"
                className="rounded-lg border border-red-500/40 bg-red-950/30 px-3 py-2 text-xs text-red-200"
              >
                {error}
              </div>
            )}

            <form onSubmit={handleSubmit} className="space-y-3.5">
              <div>
                <label htmlFor="auth-email" className="block text-xs font-medium mb-1">
                  Email Address
                </label>
                <input
                  id="auth-email"
                  type="email"
                  required
                  value={email}
                  onChange={(e) => setEmail(e.target.value)}
                  placeholder={
                    portalHint === "admin"
                      ? "admin@medixai.local"
                      : "cardiology.demo@medixai.local"
                  }
                  className="clinical-input"
                />
              </div>

              <div>
                <label htmlFor="auth-password" className="block text-xs font-medium mb-1">
                  Password
                </label>
                <PasswordInput
                  id="auth-password"
                  required
                  minLength={6}
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  placeholder="••••••••"
                  className="clinical-input"
                />
              </div>

              <button
                type="submit"
                disabled={isSubmitting}
                className="btn-primary w-full justify-center py-2.5 text-xs font-semibold"
              >
                {isSubmitting ? (
                  <>
                    <Loader2 size={14} className="animate-spin" />
                    Authenticating...
                  </>
                ) : (
                  "Sign In to Workspace"
                )}
              </button>
            </form>

            <p className="text-[11px] text-muted-foreground">
              Clinician accounts are created and assigned to departments by your system administrator.
            </p>

            {/* Labeled Department Demo Accounts (Demo Mode Only) */}
            {demoPayload?.demo_mode && demoAccounts.length > 0 && (
              <div
                className="pt-4 border-t border-border space-y-2.5"
                data-testid="demo-accounts-panel"
              >
                <div className="flex items-center justify-between">
                  <p className="text-[11px] font-mono uppercase tracking-wider text-muted-foreground">
                    Demo Accounts (Development Mode)
                  </p>
                  <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-muted text-muted-foreground">
                    Demo Only
                  </span>
                </div>
                <div className="space-y-2">
                  {demoAccounts.map((acc) => (
                    <div
                      key={acc.email}
                      className="rounded-lg border border-border bg-muted/40 p-2.5 flex items-center justify-between gap-2.5"
                    >
                      <div className="min-w-0">
                        <div className="flex items-center gap-2">
                          <span className="text-xs font-medium text-foreground">
                            {acc.label}
                          </span>
                          <span className="text-[10px] font-mono px-1.5 py-0.5 rounded border border-border bg-card text-muted-foreground uppercase">
                            {acc.department ?? "admin"}
                          </span>
                        </div>
                        <p className="text-[11px] font-mono text-muted-foreground truncate mt-0.5">
                          {acc.email} / {acc.password}
                        </p>
                      </div>
                      <button
                        type="button"
                        onClick={() => fillDemoAccount(acc)}
                        className="btn-secondary shrink-0 px-2.5 py-1.5 text-[11px]"
                      >
                        Use Account
                      </button>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        </div>
      </main>
    </div>
  );
}
