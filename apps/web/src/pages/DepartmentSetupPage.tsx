import { useEffect, useState } from "react";
import { Navigate, useNavigate } from "react-router-dom";
import { Activity, CheckCircle2, Loader2, LogOut, ShieldCheck, Stethoscope } from "lucide-react";
import { useAuth } from "../contexts/AuthContext";

function formatDepartmentName(value: string): string {
  const cleaned = value.trim();
  if (!cleaned) return "";
  return cleaned.charAt(0).toUpperCase() + cleaned.slice(1).toLowerCase();
}

const DEPARTMENT_DESCRIPTIONS: Record<string, string> = {
  cardiology: "Tabular UCI clinical risk scoring, 12-lead ECG screening, medical report extraction, and SHAP explanations.",
  pulmonology: "Chest X-ray multi-finding screening, Grad-CAM/LIME visualizations, and clinician review.",
  osteology: "Limb & joint X-ray screening (Fracture, Knee OA KL 0–4, Bone Tumor), Grad-CAM/LIME explanations, and clinician review.",
};

export function DepartmentSetupPage() {
  const {
    user,
    isAuthenticated,
    isAdmin,
    activeDepartment,
    authorizedDepartments,
    needsDepartmentConfirmation,
    isLoadingSession,
    confirmDepartment,
    logout,
  } = useAuth();
  const navigate = useNavigate();

  const options =
    authorizedDepartments.length > 0
      ? authorizedDepartments
      : activeDepartment
      ? [activeDepartment]
      : [];

  const [selectedDept, setSelectedDept] = useState<string>(
    activeDepartment ?? options[0] ?? ""
  );
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (options.length === 1) {
      setSelectedDept(options[0]);
    } else if (!selectedDept && options.length > 0) {
      setSelectedDept(activeDepartment ?? options[0]);
    }
  }, [options, activeDepartment, selectedDept]);

  if (isLoadingSession) {
    return null;
  }
  if (!isAuthenticated || !user) {
    return <Navigate to="/login?portal=doctor" replace />;
  }
  if (isAdmin) {
    return <Navigate to="/admin" replace />;
  }
  if (!needsDepartmentConfirmation && activeDepartment) {
    return <Navigate to={`/predict/${activeDepartment}`} replace />;
  }

  const singleAuthorized = options.length === 1;

  const handleConfirm = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!selectedDept) {
      setError("Please select an authorized department to continue.");
      return;
    }
    setError(null);
    setIsSubmitting(true);
    try {
      const updated = await confirmDepartment(selectedDept);
      const nextDept = updated.department?.trim().toLowerCase() ?? selectedDept;
      navigate(`/predict/${nextDept}`, { replace: true });
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to confirm department.");
    } finally {
      setIsSubmitting(false);
    }
  };

  return (
    <div className="min-h-screen bg-background text-foreground flex flex-col">
      <header className="border-b border-border bg-background/95 px-4 sm:px-8 h-14 flex items-center justify-between">
        <div className="flex items-center gap-2.5">
          <div className="flex h-8 w-8 items-center justify-center rounded-lg border border-border bg-card text-foreground">
            <Activity size={16} strokeWidth={2} />
          </div>
          <span className="font-display text-sm font-semibold tracking-tight">MediXAI</span>
        </div>

        <button
          type="button"
          onClick={() => {
            logout();
            navigate("/login?portal=doctor", { replace: true });
          }}
          className="inline-flex items-center gap-1.5 text-xs font-medium text-muted-foreground hover:text-foreground transition-colors"
        >
          <LogOut size={13} />
          Sign Out
        </button>
      </header>

      <main className="flex-1 flex items-center justify-center p-4 sm:p-8">
        <div className="w-full max-w-lg surface-card p-6 space-y-5">
          <div className="flex items-start justify-between gap-3">
            <div>
              <span className="inline-flex items-center gap-1.5 text-[11px] font-mono uppercase tracking-wider text-muted-foreground">
                <ShieldCheck size={12} />
                First-Sign-In Department Setup
              </span>
              <h1 className="mt-1 font-display text-xl font-semibold text-foreground">
                {singleAuthorized
                  ? "Confirm Your Assigned Department"
                  : "Select Your Active Clinical Department"}
              </h1>
              <p className="mt-1 text-xs text-muted-foreground">
                Signed in as <span className="font-medium text-foreground">{user.name}</span> (
                {user.email}
                {user.registration_number ? ` · Reg # ${user.registration_number}` : ""}).
                {singleAuthorized
                  ? " Your administrator pre-assigned your account to the department below."
                  : " Your administrator authorized multiple departments for your account. Choose your active department for this workspace."}
              </p>
            </div>
            <Stethoscope size={18} className="text-muted-foreground shrink-0 mt-1" />
          </div>

          {error && (
            <div
              role="alert"
              className="rounded-lg border border-red-500/40 bg-red-950/30 px-3 py-2 text-xs text-red-200"
            >
              {error}
            </div>
          )}

          {options.length === 0 ? (
            <div className="rounded-lg border border-amber-500/40 bg-amber-950/30 p-4 text-xs text-amber-200">
              No active clinical departments are authorized for your account. Please contact your
              system administrator.
            </div>
          ) : (
            <form onSubmit={handleConfirm} className="space-y-4">
              <div className="space-y-2.5" role="radiogroup" aria-label="Authorized clinical departments">
                {options.map((dept) => {
                  const isSelected = selectedDept === dept;
                  return (
                    <label
                      key={dept}
                      className={`flex items-start gap-3 rounded-xl border p-3.5 cursor-pointer transition-colors ${
                        isSelected
                          ? "border-foreground bg-muted/60"
                          : "border-border bg-card hover:bg-muted/30"
                      }`}
                    >
                      <input
                        type="radio"
                        name="department"
                        value={dept}
                        checked={isSelected}
                        onChange={() => setSelectedDept(dept)}
                        className="mt-0.5 accent-foreground"
                      />
                      <div className="min-w-0 flex-1">
                        <div className="flex items-center gap-2">
                          <span className="text-sm font-semibold text-foreground">
                            {formatDepartmentName(dept)}
                          </span>
                          {dept === activeDepartment && (
                            <span className="text-[10px] font-mono px-1.5 py-0.5 rounded border border-border bg-card text-muted-foreground">
                              Primary Assignment
                            </span>
                          )}
                        </div>
                        <p className="mt-0.5 text-xs text-muted-foreground">
                          {DEPARTMENT_DESCRIPTIONS[dept] ??
                            `Access ${formatDepartmentName(dept)} patient screening and assessments.`}
                        </p>
                      </div>
                      {isSelected && <CheckCircle2 size={16} className="text-foreground shrink-0 mt-0.5" />}
                    </label>
                  );
                })}
              </div>

              <button
                type="submit"
                disabled={isSubmitting || !selectedDept}
                className="btn-primary w-full justify-center py-2.5 text-xs font-semibold"
              >
                {isSubmitting ? (
                  <>
                    <Loader2 size={14} className="animate-spin" />
                    Confirming Department...
                  </>
                ) : (
                  `Confirm & Open ${formatDepartmentName(selectedDept)} Workspace`
                )}
              </button>
            </form>
          )}
        </div>
      </main>
    </div>
  );
}
