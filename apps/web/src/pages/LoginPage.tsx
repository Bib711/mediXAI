import { useEffect, useState } from "react";
import { Link, useLocation, useNavigate, useSearchParams } from "react-router-dom";
import { Activity, ArrowLeft, Loader2, Lock, ShieldCheck, Stethoscope, UserPlus } from "lucide-react";
import { useAuth } from "../contexts/AuthContext";

export function LoginPage() {
  const { login, registerAndLogin, isAuthenticated, isAdmin } = useAuth();
  const navigate = useNavigate();
  const location = useLocation();
  const [searchParams] = useSearchParams();

  const portalParam = searchParams.get("portal");
  const initialPortal: "doctor" | "admin" = portalParam === "admin" ? "admin" : "doctor";

  const [mode, setMode] = useState<"login" | "register">("login");
  const [portalHint, setPortalHint] = useState<"doctor" | "admin">(initialPortal);
  const [name, setName] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [department, setDepartment] = useState("");
  const [registerRole, setRegisterRole] = useState<"doctor" | "admin">(initialPortal);
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    setPortalHint(initialPortal);
    setRegisterRole(initialPortal);
  }, [initialPortal]);

  useEffect(() => {
    if (isAuthenticated) {
      const target =
        (location.state as { from?: string } | null)?.from ??
        (isAdmin ? "/admin" : "/dashboard");
      navigate(target, { replace: true });
    }
  }, [isAuthenticated, isAdmin, navigate, location.state]);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    setIsSubmitting(true);
    try {
      const loggedIn =
        mode === "login"
          ? await login(email, password)
          : await registerAndLogin({
              name: name.trim(),
              email: email.trim(),
              password,
              role: registerRole,
              department: department.trim() || undefined,
            });
      const fallbackPath = loggedIn.role === "admin" ? "/admin" : "/dashboard";
      const fromPath = (location.state as { from?: string } | null)?.from;
      const target =
        fromPath && !(fromPath.startsWith("/admin") && loggedIn.role !== "admin")
          ? fromPath
          : fallbackPath;
      navigate(target, { replace: true });
    } catch (err) {
      setError(err instanceof Error ? err.message : "Authentication failed.");
    } finally {
      setIsSubmitting(false);
    }
  };

  const fillSeedCredentials = (targetRole: "doctor" | "admin") => {
    setError(null);
    setMode("login");
    setPortalHint(targetRole);
    if (targetRole === "admin") {
      setEmail("admin@medixai.local");
      setPassword("admin123");
    } else {
      setEmail("demo@medixai.local");
      setPassword("demo123");
    }
  };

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
              onClick={() => {
                setPortalHint("doctor");
                setRegisterRole("doctor");
              }}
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
              onClick={() => {
                setPortalHint("admin");
                setRegisterRole("admin");
              }}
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
                  {mode === "login"
                    ? portalHint === "admin"
                      ? "Admin Portal Sign In"
                      : "Doctor Portal Sign In"
                    : "Create Local Account"}
                </h1>
                <p className="mt-1 text-xs text-muted-foreground">
                  {portalHint === "admin"
                    ? "Sign in with Admin credentials to inspect de-identified clinician reviews, approve training data, and view registered model metadata."
                    : "Sign in with Clinician credentials to manage patients across Cardiology and Pulmonology."}
                </p>
              </div>
              <Lock size={16} className="text-muted-foreground shrink-0 mt-1" />
            </div>

            <div className="flex border-b border-border text-xs">
              <button
                type="button"
                onClick={() => {
                  setMode("login");
                  setError(null);
                }}
                className={`pb-2.5 px-3 font-medium border-b-2 transition-colors ${
                  mode === "login"
                    ? "border-foreground text-foreground"
                    : "border-transparent text-muted-foreground hover:text-foreground"
                }`}
              >
                Sign In
              </button>
              <button
                type="button"
                onClick={() => {
                  setMode("register");
                  setError(null);
                }}
                className={`pb-2.5 px-3 font-medium border-b-2 transition-colors inline-flex items-center gap-1.5 ${
                  mode === "register"
                    ? "border-foreground text-foreground"
                    : "border-transparent text-muted-foreground hover:text-foreground"
                }`}
              >
                <UserPlus size={12} />
                Create Account
              </button>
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
              {mode === "register" && (
                <div>
                  <label htmlFor="auth-name" className="block text-xs font-medium mb-1">
                    Full Name
                  </label>
                  <input
                    id="auth-name"
                    type="text"
                    required
                    value={name}
                    onChange={(e) => setName(e.target.value)}
                    placeholder="Dr. Priya Nair"
                    className="clinical-input"
                  />
                </div>
              )}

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
                  placeholder={portalHint === "admin" ? "admin@medixai.local" : "demo@medixai.local"}
                  className="clinical-input"
                />
              </div>

              <div>
                <label htmlFor="auth-password" className="block text-xs font-medium mb-1">
                  Password
                </label>
                <input
                  id="auth-password"
                  type="password"
                  required
                  minLength={6}
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  placeholder="••••••••"
                  className="clinical-input"
                />
              </div>

              {mode === "register" && (
                <div className="grid grid-cols-2 gap-3">
                  <div>
                    <label htmlFor="auth-role" className="block text-xs font-medium mb-1">
                      Account Role
                    </label>
                    <select
                      id="auth-role"
                      value={registerRole}
                      onChange={(e) => setRegisterRole(e.target.value as "doctor" | "admin")}
                      className="clinical-input"
                    >
                      <option value="doctor">Doctor</option>
                      <option value="admin">Admin</option>
                    </select>
                  </div>
                  <div>
                    <label htmlFor="auth-dept" className="block text-xs font-medium mb-1">
                      Department
                    </label>
                    <input
                      id="auth-dept"
                      type="text"
                      value={department}
                      onChange={(e) => setDepartment(e.target.value)}
                      placeholder="Cardiology"
                      className="clinical-input"
                    />
                  </div>
                </div>
              )}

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
                ) : mode === "login" ? (
                  "Sign In to Workspace"
                ) : (
                  "Register & Sign In"
                )}
              </button>
            </form>

            {/* Quick Local DB Seeded Credentials */}
            <div className="pt-3 border-t border-border space-y-2">
              <p className="text-[11px] font-mono uppercase tracking-wider text-muted-foreground">
                Quick Local Credentials
              </p>
              <div className="grid grid-cols-2 gap-2">
                <button
                  type="button"
                  onClick={() => fillSeedCredentials("doctor")}
                  className="btn-secondary justify-center py-1.5 text-[11px]"
                >
                  Fill Doctor Demo
                </button>
                <button
                  type="button"
                  onClick={() => fillSeedCredentials("admin")}
                  className="btn-secondary justify-center py-1.5 text-[11px]"
                >
                  Fill Admin Demo
                </button>
              </div>
              <p className="text-[10px] font-mono text-muted-foreground leading-relaxed">
                Doctor: demo@medixai.local / demo123 · Admin: admin@medixai.local / admin123
              </p>
            </div>
          </div>
        </div>
      </main>
    </div>
  );
}
