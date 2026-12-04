import { useMemo, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { AlertTriangle, CheckCircle2, Clock, Plus, Search } from "lucide-react";
import { useAssessments } from "../hooks/useApi";
import { PageHeader } from "../components/common/PageHeader";
import { LoadingState } from "../components/common/LoadingState";
import { ErrorState } from "../components/common/ErrorState";
import { EmptyState } from "../components/common/EmptyState";
import { DataTable, type Column } from "../components/common/DataTable";
import { formatDate, formatProbability } from "../lib/utils";
import { getSpecialtyMeta } from "../lib/constants";
import type { AssessmentListItem } from "../api/types";

export function HistoryPage() {
  const navigate = useNavigate();
  const [specialtyFilter, setSpecialtyFilter] = useState<string>("");
  const [query, setQuery] = useState("");

  const { data, isLoading, isError, error, refetch } = useAssessments(
    specialtyFilter || undefined
  );

  const filtered = useMemo(() => {
    const items = data?.assessments ?? [];
    if (!query.trim()) return items;
    const q = query.trim().toLowerCase();
    return items.filter(
      (a) =>
        (a.patient_name ?? "").toLowerCase().includes(q) ||
        (a.patient_code ?? "").toLowerCase().includes(q) ||
        a.prediction.toLowerCase().includes(q) ||
        a.assessment_id.toLowerCase().includes(q)
    );
  }, [data?.assessments, query]);

  const columns: Column<AssessmentListItem>[] = [
    {
      key: "patient",
      header: "Patient",
      render: (row) => (
        <div>
          <p className="font-semibold text-slate-900 dark:text-slate-100">
            {row.patient_name ?? "Patient"}
          </p>
          <p className="text-[11px] font-mono text-slate-500">
            {row.patient_code ?? row.patient_id.slice(0, 8)}
          </p>
        </div>
      ),
    },
    {
      key: "specialty",
      header: "Specialty",
      render: (row) => {
        const meta = getSpecialtyMeta(row.specialty);
        return (
          <span className="inline-flex items-center gap-1.5 text-xs font-medium text-slate-700 dark:text-slate-300">
            <span>{meta.icon}</span>
            <span>{meta.label}</span>
          </span>
        );
      },
    },
    {
      key: "prediction",
      header: "Outcome",
      render: (row) => {
        const isPos =
          row.prediction_class === 1 ||
          (row.prediction.toLowerCase().includes("detected") &&
            !row.prediction.toLowerCase().includes("no "));
        return (
          <span
            className={`font-semibold text-xs ${
              isPos
                ? "text-red-700 dark:text-red-300"
                : "text-accent-700 dark:text-accent-300"
            }`}
          >
            {row.prediction}
          </span>
        );
      },
    },
    {
      key: "probability",
      header: "Probability",
      render: (row) => (
        <div className="flex items-center gap-2">
          <span className="font-mono text-xs font-semibold text-slate-800 dark:text-slate-200">
            {formatProbability(row.probability)}
          </span>
          {row.low_confidence_flag && (
            <span
              className="inline-flex items-center gap-1 rounded-full bg-amber-500/10 border border-amber-500/25 px-2 py-0.5 text-[10px] font-bold text-amber-700 dark:text-amber-300"
              title="Low predicted probability flag"
            >
              <AlertTriangle size={10} /> Flagged
            </span>
          )}
        </div>
      ),
    },
    {
      key: "feedback",
      header: "Clinician Review",
      render: (row) =>
        row.has_feedback ? (
          <span className="inline-flex items-center gap-1 rounded-full bg-accent-500/10 border border-accent-500/25 px-2.5 py-0.5 text-[10px] font-bold capitalize text-accent-700 dark:text-accent-300">
            <CheckCircle2 size={11} /> {row.feedback_decision ?? "Submitted"}
          </span>
        ) : (
          <span className="inline-flex items-center gap-1 rounded-full bg-slate-100 dark:bg-slate-800 border border-slate-200 dark:border-slate-700 px-2.5 py-0.5 text-[10px] font-semibold text-slate-500">
            <Clock size={11} /> Awaiting Review
          </span>
        ),
    },
    {
      key: "date",
      header: "Recorded",
      render: (row) => (
        <span className="text-xs text-slate-500 whitespace-nowrap">
          {formatDate(row.created_at ?? undefined)}
        </span>
      ),
    },
  ];

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="Audit & Clinical Records"
        title="Assessment History"
        description="Persisted predictions linked to patient records, SHAP explanations, and clinician feedback status."
        action={
          <Link
            to="/predict/cardiology"
            className="inline-flex items-center gap-1.5 rounded-xl bg-accent-600 hover:bg-accent-700 px-4 py-2.5 text-xs font-bold text-white transition-colors"
          >
            <Plus size={14} /> New Assessment
          </Link>
        }
      />

      {/* Filters */}
      <div className="glass-card p-4 flex flex-col sm:flex-row gap-3">
        <div className="relative flex-1">
          <Search size={15} className="absolute left-3.5 top-1/2 -translate-y-1/2 text-slate-400" />
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Filter by patient name, code, outcome, or ID..."
            aria-label="Filter assessments"
            className="clinical-input pl-10"
          />
        </div>
        <select
          value={specialtyFilter}
          onChange={(e) => setSpecialtyFilter(e.target.value)}
          aria-label="Filter by specialty"
          className="clinical-input sm:w-48"
        >
          <option value="">All Specialties</option>
          <option value="cardiology">Cardiology</option>
          <option value="neurology">Neurology</option>
          <option value="pulmonology">Pulmonology</option>
          <option value="osteology">Osteology</option>
        </select>
      </div>

      {isLoading ? (
        <LoadingState text="Loading assessment history..." />
      ) : isError ? (
        <ErrorState
          title="Could not load assessment history"
          message={error.message}
          onRetry={() => refetch()}
        />
      ) : filtered.length === 0 ? (
        <EmptyState
          title="No matching assessments"
          action={
            <Link
              to="/predict/cardiology"
              className="inline-flex items-center gap-2 rounded-xl bg-accent-600 hover:bg-accent-700 px-4 py-2 text-xs font-bold text-white transition-colors"
            >
              Run Cardiology Assessment
            </Link>
          }
        >
          No persisted assessments match the active filter yet. Run a prediction in the
          workspace to populate the clinical record.
        </EmptyState>
      ) : (
        <DataTable
          columns={columns}
          data={filtered}
          keyExtractor={(r) => r.assessment_id}
          onRowClick={(r) => navigate(`/results/${r.assessment_id}`)}
        />
      )}
    </div>
  );
}
