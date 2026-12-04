import { Link, useNavigate } from "react-router-dom";
import { motion } from "framer-motion";
import {
  Activity,
  ArrowRight,
  Brain,
  ClipboardList,
  Database,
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
import { formatDate, formatProbability } from "../lib/utils";
import { getSpecialtyMeta } from "../lib/constants";

export function DashboardPage() {
  const navigate = useNavigate();
  const { data: health, isLoading: healthLoading, isError: healthError, error: healthErr, refetch: refetchHealth } = useHealth();
  const { data: specialties } = useSpecialties();
  const { data: patientsData } = usePatients();
  const { data: assessmentsData } = useAssessments();

  const activeSpecialties = (specialties ?? []).filter((s) => s.status === "active").length;
  const totalSpecialties = (specialties ?? []).length || 4;
  const patientCount = patientsData?.total ?? 0;
  const assessments = assessmentsData?.assessments ?? [];
  const assessmentCount = assessmentsData?.total ?? 0;

  return (
    <div className="space-y-8">
      {/* Hero Banner */}
      <motion.section
        initial={{ opacity: 0, y: 10 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.35 }}
        className="glass-card relative overflow-hidden p-8 sm:p-10"
      >
        <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-8">
          <div className="max-w-xl">
            <p className="text-[10px] font-bold uppercase tracking-[0.22em] text-accent-600 dark:text-accent-400">
              Clinical Decision Support Foundation
            </p>
            <h1 className="mt-2 font-display text-3xl sm:text-4xl font-bold text-slate-900 dark:text-white tracking-tight">
              Explainable AI built for human-led clinical review.
            </h1>
            <p className="mt-3 text-sm leading-relaxed text-slate-600 dark:text-slate-400">
              Review structured patient parameters, run validated specialty models, inspect
              SHAP feature attributions, and capture clinician feedback without hiding uncertainty.
            </p>
            <div className="mt-6 flex flex-wrap gap-3">
              <Link
                to="/predict/cardiology"
                className="inline-flex items-center gap-2 rounded-xl bg-accent-600 hover:bg-accent-700 px-5 py-2.5 text-sm font-bold text-white transition-all shadow-sm hover:shadow-glow"
              >
                <Brain size={16} />
                New Prediction
                <ArrowRight size={15} />
              </Link>
              <Link
                to="/specialties"
                className="inline-flex items-center gap-2 rounded-xl border border-slate-200 dark:border-slate-700/60 bg-white dark:bg-slate-800/50 px-5 py-2.5 text-sm font-semibold text-slate-700 dark:text-slate-200 hover:bg-slate-50 dark:hover:bg-slate-800 transition-colors"
              >
                <Stethoscope size={16} />
                Explore Specialties
              </Link>
            </div>
          </div>

          {/* Subtle clean status summary block */}
          <div className="grid grid-cols-2 gap-3 shrink-0 lg:w-72">
            <div className="rounded-xl border border-slate-200 dark:border-slate-700/50 bg-slate-50/80 dark:bg-slate-900/50 p-4">
              <div className="flex items-center gap-1.5 text-[10px] font-bold uppercase tracking-wider text-slate-500">
                <Stethoscope size={12} className="text-accent-500" /> Active Models
              </div>
              <p className="mt-2 stat-value">
                {activeSpecialties}
                <span className="text-sm font-normal text-slate-400">/{totalSpecialties}</span>
              </p>
            </div>

            <div className="rounded-xl border border-slate-200 dark:border-slate-700/50 bg-slate-50/80 dark:bg-slate-900/50 p-4">
              <div className="flex items-center gap-1.5 text-[10px] font-bold uppercase tracking-wider text-slate-500">
                <Users size={12} className="text-blue-500" /> Patients
              </div>
              <p className="mt-2 stat-value">{patientCount}</p>
            </div>

            <div className="rounded-xl border border-slate-200 dark:border-slate-700/50 bg-slate-50/80 dark:bg-slate-900/50 p-4 col-span-2">
              <div className="flex items-center gap-1.5 text-[10px] font-bold uppercase tracking-wider text-slate-500">
                <ClipboardList size={12} className="text-purple-500" /> Persisted Assessments
              </div>
              <p className="mt-2 stat-value">{assessmentCount}</p>
            </div>
          </div>
        </div>
      </motion.section>

      {/* Infrastructure Health */}
      <section className="space-y-4">
        <div className="flex items-center justify-between">
          <div>
            <p className="text-[10px] font-bold uppercase tracking-[0.2em] text-slate-500">
              System Infrastructure
            </p>
            <h2 className="font-display text-lg font-bold text-slate-900 dark:text-slate-100 mt-0.5">
              Backend Contract Status
            </h2>
          </div>
          {health && (
            <span className="inline-flex items-center gap-1.5 rounded-full bg-accent-500/10 border border-accent-500/25 px-3 py-1 text-xs font-semibold text-accent-700 dark:text-accent-300">
              <span className="h-2 w-2 rounded-full bg-accent-500" />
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
            <div className="glass-card p-5">
              <div className="flex items-center gap-2 text-xs text-slate-500">
                <Server size={14} className="text-accent-500" />
                <span>Service</span>
              </div>
              <strong className="mt-2 block font-display text-lg font-bold text-slate-900 dark:text-slate-100">
                {health.service}
              </strong>
              <span className="text-xs text-slate-500">Health contract verified</span>
            </div>

            <div className="glass-card p-5">
              <div className="flex items-center gap-2 text-xs text-slate-500">
                <Activity size={14} className="text-blue-500" />
                <span>Environment</span>
              </div>
              <strong className="mt-2 block font-display text-lg font-bold text-slate-900 dark:text-slate-100 capitalize">
                {health.environment}
              </strong>
              <span className="text-xs text-slate-500">Modular monolith backend</span>
            </div>

            <div className="glass-card p-5">
              <div className="flex items-center gap-2 text-xs text-slate-500">
                <Database size={14} className="text-purple-500" />
                <span>API Contract Version</span>
              </div>
              <strong className="mt-2 block font-display text-lg font-bold text-slate-900 dark:text-slate-100">
                {health.api_version}
              </strong>
              <span className="text-xs text-slate-500">SQLite + Repository layer</span>
            </div>
          </div>
        ) : null}
      </section>

      {/* Recent Clinical Activity */}
      <section className="space-y-4">
        <div className="flex items-center justify-between">
          <div>
            <p className="text-[10px] font-bold uppercase tracking-[0.2em] text-slate-500">
              Clinical Activity
            </p>
            <h2 className="font-display text-lg font-bold text-slate-900 dark:text-slate-100 mt-0.5">
              Recent Assessments
            </h2>
          </div>
          {assessments.length > 0 && (
            <Link
              to="/history"
              className="text-xs font-semibold text-accent-600 dark:text-accent-400 hover:underline flex items-center gap-1"
            >
              View all <ArrowRight size={13} />
            </Link>
          )}
        </div>

        {assessments.length === 0 ? (
          <EmptyState
            title="No clinical activity yet"
            action={
              <Link
                to="/predict/cardiology"
                className="inline-flex items-center gap-2 rounded-xl bg-accent-600 hover:bg-accent-700 px-4 py-2 text-xs font-bold text-white transition-colors"
              >
                Run First Cardiology Assessment
              </Link>
            }
          >
            Patient records, assessment predictions, SHAP explanations, and doctor feedback
            will appear here only as real assessments are submitted and saved.
          </EmptyState>
        ) : (
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            {assessments.slice(0, 4).map((a) => {
              const meta = getSpecialtyMeta(a.specialty);
              return (
                <button
                  key={a.assessment_id}
                  type="button"
                  onClick={() => navigate(`/results/${a.assessment_id}`)}
                  className="glass-card-hover p-5 text-left"
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-xs font-semibold text-slate-500">
                      {meta.icon} {meta.label}
                      {a.patient_code ? ` · ${a.patient_code}` : ""}
                    </span>
                    <span className="text-[11px] font-mono text-slate-500">
                      {formatProbability(a.probability)}
                    </span>
                  </div>
                  <p className="mt-2 font-display text-base font-bold text-slate-900 dark:text-slate-100">
                    {a.prediction}
                  </p>
                  <div className="mt-3 flex items-center justify-between text-[11px] text-slate-500">
                    <span>{a.patient_name ?? "Patient"}</span>
                    <span>{formatDate(a.created_at ?? undefined)}</span>
                  </div>
                </button>
              );
            })}
          </div>
        )}
      </section>

      <DisclaimerBanner />
    </div>
  );
}
