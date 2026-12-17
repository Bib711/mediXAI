import { Link, useNavigate } from "react-router-dom";
import { motion } from "framer-motion";
import {
  Activity,
  ArrowRight,
  CheckCircle2,
  ClipboardList,
  Clock,
  Database,
  Plus,
  Server,
  Stethoscope,
  Users,
} from "lucide-react";
import {
  useAssessments,
  useHealth,
  usePatients,
  useSpecialties,
} from "../hooks/useApi";
import { EmptyState } from "../components/common/EmptyState";
import { ErrorState } from "../components/common/ErrorState";
import { LoadingState } from "../components/common/LoadingState";
import { DisclaimerBanner } from "../components/common/DisclaimerBanner";
import { SpecialtyIcon } from "../components/common/SpecialtyIcon";
import { useAuth } from "../contexts/AuthContext";
import { formatDate, formatProbability, normalizeUnitProbability } from "../lib/utils";
import { getSpecialtyMeta } from "../lib/constants";

export function DashboardPage() {
  const navigate = useNavigate();
  const { isDoctor, activeDepartment } = useAuth();
  const {
    data: health,
    isLoading: healthLoading,
    isError: healthError,
    error: healthErr,
    refetch: refetchHealth,
  } = useHealth();
  const { data: specialties } = useSpecialties();
  const { data: patientsData } = usePatients();
  const { data: assessmentsData } = useAssessments(
    isDoctor && activeDepartment ? activeDepartment : undefined
  );

  const scopedSpecialties =
    isDoctor && activeDepartment
      ? (specialties ?? []).filter((s) => s.name === activeDepartment)
      : specialties ?? [];
  const activeSpecs = scopedSpecialties.filter((s) => s.status === "active");
  const activeSpecialties = activeSpecs.length;
  const totalSpecialties = scopedSpecialties.length || (isDoctor && activeDepartment ? 1 : 4);
  const workspacePath = activeDepartment
    ? `/predict/${activeDepartment}`
    : "/predict/cardiology";
  const activeDeptLabel = activeDepartment
    ? getSpecialtyMeta(activeDepartment).label
    : "Cardiology";
  const activeModelSummary =
    activeSpecs[0]?.model_type && activeSpecs[0]?.model_version
      ? `${getSpecialtyMeta(activeSpecs[0].name).label} ${activeSpecs[0].model_type} v${activeSpecs[0].model_version}`
      : "Registry loaded";
  const patientCount = patientsData?.total ?? 0;
  const assessments = assessmentsData?.assessments ?? [];
  const assessmentCount = assessmentsData?.total ?? 0;

  return (
    <div className="space-y-7">
      {/* Compact Header Row */}
      <motion.div
        initial={{ opacity: 0, y: 6 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.25 }}
        className="flex flex-col sm:flex-row sm:items-end justify-between gap-4 pb-5 border-b border-border"
      >
        <div>
          <h1 className="font-display text-2xl sm:text-3xl font-semibold text-foreground tracking-tight">
            Clinical Overview
          </h1>
          <p className="mt-1 text-sm text-muted-foreground">
            Live diagnostic module status, persisted patient assessments, and inference health.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          {!(isDoctor && activeDepartment) && (
            <Link to="/specialties" className="btn-secondary">
              <Stethoscope size={14} />
              Explore Specialties
            </Link>
          )}
          <Link to={workspacePath} className="btn-primary">
            <Plus size={14} />
            New Prediction
          </Link>
        </div>
      </motion.div>

      {/* 4-Column Hairline-Divided KPI Strip */}
      <section aria-label="Workspace telemetry" className="surface-card overflow-hidden">
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-px bg-border">
          <div className="bg-card p-5">
            <div className="flex items-center justify-between text-xs text-muted-foreground">
              <span>Active Models</span>
              <span className="h-2 w-2 rounded-full bg-accent-500" />
            </div>
            <p className="mt-2 stat-value">
              {activeSpecialties}
              <span className="text-base font-normal text-muted-foreground">/{totalSpecialties}</span>
            </p>
            <p className="mt-1 text-[11px] font-mono text-muted-foreground truncate">
              {activeModelSummary}
            </p>
          </div>

          <div className="bg-card p-5">
            <div className="flex items-center justify-between text-xs text-muted-foreground">
              <span>Registered Patients</span>
              <Users size={14} />
            </div>
            <p className="mt-2 stat-value">{patientCount}</p>
            <p className="mt-1 text-[11px] text-muted-foreground">Pseudonymous PAT records</p>
          </div>

          <div className="bg-card p-5">
            <div className="flex items-center justify-between text-xs text-muted-foreground">
              <span>Persisted Assessments</span>
              <ClipboardList size={14} />
            </div>
            <p className="mt-2 stat-value">{assessmentCount}</p>
            <p className="mt-1 text-[11px] text-muted-foreground">With SHAP attributions</p>
          </div>

          <div className="bg-card p-5">
            <div className="flex items-center justify-between text-xs text-muted-foreground">
              <span>API Contract</span>
              <Activity size={14} className={health ? "text-accent-500" : ""} />
            </div>
            <p className="mt-2 stat-value font-mono uppercase">
              {health ? health.api_version : "—"}
            </p>
            <p className="mt-1 text-[11px] text-muted-foreground">
              {health ? "OpenAPI synced" : "Checking backend"}
            </p>
          </div>
        </div>
      </section>

      {/* Infrastructure Contract Status Strip */}
      <section className="space-y-3">
        <div className="flex items-center justify-between">
          <h2 className="text-xs font-mono uppercase tracking-wider text-muted-foreground">
            System Infrastructure
          </h2>
          {health && (
            <span className="inline-flex items-center gap-1.5 rounded-full bg-emerald-500/10 border border-emerald-500/25 px-2.5 py-0.5 text-[11px] font-medium text-emerald-600 dark:text-emerald-400">
              <span className="h-1.5 w-1.5 rounded-full bg-emerald-500" />
              API connected
            </span>
          )}
        </div>

        {healthLoading ? (
          <LoadingState text="Checking FastAPI health endpoint..." />
        ) : healthError ? (
          <ErrorState
            title="FastAPI Service Unavailable"
            message={
              healthErr?.message ||
              "Start the FastAPI server on port 8000 to connect this workspace."
            }
            onRetry={() => refetchHealth()}
          />
        ) : health ? (
          <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
            <div className="surface-card px-5 py-4 flex items-center justify-between gap-3">
              <div>
                <div className="flex items-center gap-1.5 text-[11px] text-muted-foreground">
                  <Server size={13} />
                  <span>Service</span>
                </div>
                <strong className="mt-1 block font-mono text-sm font-semibold text-foreground">
                  {health.service}
                </strong>
              </div>
              <span className="text-[11px] font-mono text-emerald-600 dark:text-emerald-400">
                Operational
              </span>
            </div>

            <div className="surface-card px-5 py-4 flex items-center justify-between gap-3">
              <div>
                <div className="flex items-center gap-1.5 text-[11px] text-muted-foreground">
                  <Activity size={13} />
                  <span>Environment</span>
                </div>
                <strong className="mt-1 block font-mono text-sm font-semibold text-foreground capitalize">
                  {health.environment}
                </strong>
              </div>
              <span className="text-[11px] text-muted-foreground">Modular monolith</span>
            </div>

            <div className="surface-card px-5 py-4 flex items-center justify-between gap-3">
              <div>
                <div className="flex items-center gap-1.5 text-[11px] text-muted-foreground">
                  <Database size={13} />
                  <span>Persistence</span>
                </div>
                <strong className="mt-1 block font-mono text-sm font-semibold text-foreground">
                  SQLite · {health.api_version}
                </strong>
              </div>
              <span className="text-[11px] text-muted-foreground">Async repository</span>
            </div>
          </div>
        ) : null}
      </section>

      {/* Recent Clinical Assessments */}
      <section className="space-y-3">
        <div className="flex items-center justify-between">
          <h2 className="text-xs font-mono uppercase tracking-wider text-muted-foreground">
            Recent Clinical Assessments
          </h2>
          {assessments.length > 0 && (
            <Link
              to="/history"
              className="text-xs font-medium text-muted-foreground hover:text-foreground inline-flex items-center gap-1 transition-colors"
            >
              View all <ArrowRight size={12} />
            </Link>
          )}
        </div>

        {assessments.length === 0 ? (
          <EmptyState
            title="No clinical activity yet"
            action={
              <Link to={workspacePath} className="btn-primary">
                Run First {activeDeptLabel} Assessment
              </Link>
            }
          >
            Patient records, assessment predictions, SHAP explanations, and doctor feedback
            will appear here only as real assessments are submitted and saved.
          </EmptyState>
        ) : (
          <div className="surface-card overflow-hidden">
            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse">
                <thead>
                  <tr className="border-b border-border bg-muted/40 text-[11px] font-mono uppercase tracking-wider text-muted-foreground">
                    <th className="px-5 py-3 font-medium">Patient</th>
                    <th className="px-5 py-3 font-medium">Specialty</th>
                    <th className="px-5 py-3 font-medium">Outcome</th>
                    <th className="px-5 py-3 font-medium">Probability</th>
                    <th className="px-5 py-3 font-medium">Clinician Review</th>
                    <th className="px-5 py-3 font-medium text-right">Recorded</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-border text-sm">
                  {assessments.slice(0, 6).map((a) => {
                    const meta = getSpecialtyMeta(a.specialty);
                    const isPos =
                      a.prediction_class === 1 ||
                      (a.prediction.toLowerCase().includes("detected") &&
                        !a.prediction.toLowerCase().includes("no "));
                    const pct = normalizeUnitProbability(a.probability ?? 0) * 100;
                    return (
                      <tr
                        key={a.assessment_id}
                        onClick={() => navigate(`/results/${a.assessment_id}`)}
                        className="cursor-pointer hover:bg-muted/50 transition-colors"
                      >
                        <td className="px-5 py-3.5">
                          <p className="font-medium text-foreground">
                            {a.patient_name ?? "Patient"}
                          </p>
                          <p className="text-[11px] font-mono text-muted-foreground">
                            {a.patient_code ?? a.patient_id.slice(0, 8)}
                          </p>
                        </td>
                        <td className="px-5 py-3.5">
                          <span className="inline-flex items-center gap-2 text-xs text-foreground">
                            <SpecialtyIcon
                              name={meta.iconName}
                              size={14}
                              className={meta.badgeTextClass}
                            />
                            {meta.label}
                          </span>
                        </td>
                        <td className="px-5 py-3.5">
                          <span
                            className={`inline-flex items-center gap-1.5 text-xs font-medium ${
                              isPos
                                ? "text-red-600 dark:text-red-400"
                                : "text-emerald-600 dark:text-emerald-400"
                            }`}
                          >
                            <span
                              className={`h-1.5 w-1.5 rounded-full ${
                                isPos ? "bg-red-500" : "bg-emerald-500"
                              }`}
                            />
                            {a.prediction}
                          </span>
                        </td>
                        <td className="px-5 py-3.5">
                          <div className="flex items-center gap-2.5">
                            <div className="w-16 h-1.5 rounded-full bg-muted overflow-hidden hidden sm:block">
                              <div
                                style={{ width: `${pct}%` }}
                                className={`h-full rounded-full ${
                                  isPos ? "bg-red-500" : "bg-emerald-500"
                                }`}
                              />
                            </div>
                            <span className="font-mono text-xs text-foreground tabular-nums">
                              {formatProbability(a.probability)}
                            </span>
                          </div>
                        </td>
                        <td className="px-5 py-3.5">
                          {a.has_feedback ? (
                            <span className="inline-flex items-center gap-1 rounded-full bg-emerald-500/10 border border-emerald-500/25 px-2.5 py-0.5 text-[10px] font-mono font-semibold capitalize text-emerald-600 dark:text-emerald-400">
                              <CheckCircle2 size={10} /> {a.feedback_decision ?? "Submitted"}
                            </span>
                          ) : (
                            <span className="inline-flex items-center gap-1 rounded-full border border-border bg-background px-2.5 py-0.5 text-[10px] font-mono text-muted-foreground">
                              <Clock size={10} /> Pending
                            </span>
                          )}
                        </td>
                        <td className="px-5 py-3.5 text-right text-xs font-mono text-muted-foreground whitespace-nowrap">
                          {formatDate(a.created_at ?? undefined)}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </section>

      <DisclaimerBanner />
    </div>
  );
}
