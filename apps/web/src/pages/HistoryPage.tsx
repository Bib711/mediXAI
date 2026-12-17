import { useMemo, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { AlertTriangle, CheckCircle2, Clock, Plus, Search } from "lucide-react";
import { useAuth } from "../contexts/AuthContext";
import { useAssessments, useSpecialties } from "../hooks/useApi";
import { PageHeader } from "../components/common/PageHeader";
import { LoadingState } from "../components/common/LoadingState";
import { ErrorState } from "../components/common/ErrorState";
import { EmptyState } from "../components/common/EmptyState";
import { DataTable, type Column } from "../components/common/DataTable";
import { SpecialtyIcon } from "../components/common/SpecialtyIcon";
import { formatDate, formatProbability } from "../lib/utils";
import { getSpecialtyMeta, SPECIALTY_META } from "../lib/constants";
import type { AssessmentListItem } from "../api/types";

export function HistoryPage() {
  const navigate = useNavigate();
  const { isDoctor, activeDepartment } = useAuth();
  const [specialtyFilter, setSpecialtyFilter] = useState<string>("");
  const [query, setQuery] = useState("");

  const effectiveSpecialtyFilter =
    isDoctor && activeDepartment ? activeDepartment : specialtyFilter || undefined;

  const { data: specialtiesData } = useSpecialties();
  const { data, isLoading, isError, error, refetch } = useAssessments(
    effectiveSpecialtyFilter
  );

  const targetWorkspace = activeDepartment
    ? `/predict/${activeDepartment}`
    : "/predict/cardiology";
  const targetLabel = activeDepartment
    ? getSpecialtyMeta(activeDepartment).label
    : "Cardiology";

  const specialtyOptions = useMemo(() => {
    if (isDoctor && activeDepartment) {
      return [
        {
          name: activeDepartment,
          label: getSpecialtyMeta(activeDepartment).label,
        },
      ];
    }
    if (specialtiesData && specialtiesData.length > 0) {
      return specialtiesData.map((s) => ({
        name: s.name,
        label: s.display_name ?? getSpecialtyMeta(s.name).label,
      }));
    }
    return Object.entries(SPECIALTY_META).map(([name, m]) => ({
      name,
      label: m.label,
    }));
  }, [specialtiesData, isDoctor, activeDepartment]);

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
          <p className="font-medium text-foreground">{row.patient_name ?? "Patient"}</p>
          <p className="text-[11px] font-mono text-muted-foreground">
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
          <span className="inline-flex items-center gap-2 text-xs font-medium text-foreground">
            <SpecialtyIcon name={meta.iconName} size={14} className={meta.badgeTextClass} />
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
            className={`inline-flex items-center gap-1.5 font-medium text-xs ${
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
          <span className="font-mono text-xs font-semibold text-foreground tabular-nums">
            {formatProbability(row.probability)}
          </span>
          {row.low_confidence_flag && (
            <span
              className="inline-flex items-center gap-1 rounded-full bg-amber-500/10 border border-amber-500/25 px-2 py-0.5 text-[10px] font-mono font-semibold text-amber-600 dark:text-amber-300"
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
          <span className="inline-flex items-center gap-1 rounded-full bg-emerald-500/10 border border-emerald-500/25 px-2.5 py-0.5 text-[10px] font-mono font-semibold capitalize text-emerald-600 dark:text-emerald-400">
            <CheckCircle2 size={10} /> {row.feedback_decision ?? "Submitted"}
          </span>
        ) : (
          <span className="inline-flex items-center gap-1 rounded-full border border-border bg-background px-2.5 py-0.5 text-[10px] font-mono text-muted-foreground">
            <Clock size={10} /> Awaiting Review
          </span>
        ),
    },
    {
      key: "date",
      header: "Recorded",
      render: (row) => (
        <span className="text-xs font-mono text-muted-foreground whitespace-nowrap">
          {formatDate(row.created_at ?? undefined)}
        </span>
      ),
    },
  ];

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="Audit & Clinical Records"
        title={isDoctor && activeDepartment ? `${targetLabel} Assessment History` : "Assessment History"}
        description={
          isDoctor && activeDepartment
            ? `Persisted ${targetLabel} predictions linked to patient records, explanations, and clinician feedback status.`
            : "Persisted predictions linked to patient records, SHAP explanations, and clinician feedback status."
        }
        action={
          <Link to={targetWorkspace} className="btn-primary">
            <Plus size={14} /> New Assessment
          </Link>
        }
      />

      {/* Filters */}
      <div className="surface-card p-3.5 flex flex-col sm:flex-row gap-3 items-center">
        <div className="relative flex-1 w-full">
          <Search size={14} className="absolute left-3 top-1/2 -translate-y-1/2 text-muted-foreground" />
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Filter by patient name, code, outcome, or ID..."
            aria-label="Filter assessments"
            className="clinical-input pl-9"
          />
        </div>
        {isDoctor && activeDepartment ? (
          <div className="rounded-lg border border-border bg-muted px-3 py-2 text-xs font-mono text-foreground whitespace-nowrap">
            Department: {targetLabel}
          </div>
        ) : (
          <select
            value={specialtyFilter}
            onChange={(e) => setSpecialtyFilter(e.target.value)}
            aria-label="Filter by specialty"
            className="clinical-input sm:w-52"
          >
            <option value="">All Specialties</option>
            {specialtyOptions.map((opt) => (
              <option key={opt.name} value={opt.name}>
                {opt.label}
              </option>
            ))}
          </select>
        )}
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
            <Link to={targetWorkspace} className="btn-primary">
              Run {targetLabel} Assessment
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
