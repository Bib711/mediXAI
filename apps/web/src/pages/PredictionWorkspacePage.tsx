import { useEffect, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import {
  Activity,
  ArrowRight,
  CheckCircle2,
  FileText,
  Loader2,
  Lock,
  Sparkles,
} from "lucide-react";
import {
  useCreatePrediction,
  useGenerateReport,
  useSpecialties,
  useSpecialtyMetadata,
  useSpecialtySchema,
} from "../hooks/useApi";
import { LoadingState } from "../components/common/LoadingState";
import { ErrorState } from "../components/common/ErrorState";
import { EmptyState } from "../components/common/EmptyState";
import { SpecialtyIcon } from "../components/common/SpecialtyIcon";
import { PatientSelector } from "../components/patient/PatientSelector";
import { SchemaForm } from "../components/prediction/SchemaForm";
import { PredictionResultCard } from "../components/prediction/PredictionResultCard";
import { ExplanationView } from "../components/prediction/ExplanationView";
import { FeedbackForm } from "../components/prediction/FeedbackForm";
import { getSpecialtyMeta } from "../lib/constants";
import type { Patient, PredictionResponseData } from "../api/types";

export function PredictionWorkspacePage() {
  const { specialty: routeSpecialty } = useParams<{ specialty?: string }>();
  const navigate = useNavigate();

  const { data: specialties, isLoading: loadingSpecs } = useSpecialties();
  const allSpecialties = specialties ?? [];
  const activeSpecialties = allSpecialties.filter((s) => s.status === "active");
  const firstActiveName = activeSpecialties[0]?.name ?? "";

  const [selectedSpecialty, setSelectedSpecialty] = useState<string>(
    routeSpecialty ?? "cardiology"
  );
  const [selectedPatient, setSelectedPatient] = useState<Patient | null>(null);
  const [latestResult, setLatestResult] = useState<{
    data: PredictionResponseData;
    processingTime?: number | null;
    cached?: boolean;
  } | null>(null);

  useEffect(() => {
    if (routeSpecialty) {
      setSelectedSpecialty(routeSpecialty);
    } else if (
      firstActiveName &&
      !activeSpecialties.some((s) => s.name === selectedSpecialty)
    ) {
      setSelectedSpecialty(firstActiveName);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [routeSpecialty, firstActiveName]);

  const {
    data: schema,
    isLoading: loadingSchema,
    isError: schemaError,
    error: schemaErr,
    refetch: refetchSchema,
  } = useSpecialtySchema(selectedSpecialty);

  const { data: metadata } = useSpecialtyMetadata(selectedSpecialty);

  const createPrediction = useCreatePrediction();
  const generateReport = useGenerateReport();

  const specialtyMeta = getSpecialtyMeta(selectedSpecialty);

  const handleSubmit = async (formData: Record<string, unknown>) => {
    if (!selectedPatient) return;
    setLatestResult(null);
    try {
      const res = await createPrediction.mutateAsync({
        specialty: selectedSpecialty,
        body: {
          patient_id: selectedPatient.patient_id,
          specialty: selectedSpecialty,
          input_data: formData,
        },
      });
      setLatestResult({
        data: res.data,
        processingTime: res.meta?.processing_time_ms,
        cached: res.meta?.cached,
      });
    } catch {
      // Displayed via createPrediction.error
    }
  };

  return (
    <div className="space-y-6">
      {/* Top Row: Title + Compact Specialty Selector Tabs */}
      <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4 pb-5 border-b border-border">
        <div>
          <h1 className="font-display text-2xl sm:text-3xl font-semibold text-foreground tracking-tight">
            Prediction Workspace
          </h1>
          <p className="mt-1 text-sm text-muted-foreground">
            Schema-driven assessment with real-time SHAP feature attribution and clinician sign-off.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-1.5 rounded-lg border border-border bg-card p-1">
          {loadingSpecs ? (
            <span className="px-3 py-1.5 text-xs text-muted-foreground">Loading modules...</span>
          ) : allSpecialties.length === 0 ? (
            <span className="px-3 py-1.5 text-xs text-amber-600 dark:text-amber-400">
              No specialty modules discovered
            </span>
          ) : (
            allSpecialties.map((spec) => {
              const meta = getSpecialtyMeta(spec.name);
              const isActive = spec.status === "active";
              const isSelected = spec.name === selectedSpecialty;

              if (!isActive) {
                return (
                  <span
                    key={spec.name}
                    title={`${spec.display_name ?? meta.label} — planned in next phase`}
                    className="inline-flex items-center gap-1.5 rounded-md px-2.5 py-1.5 text-xs text-muted-foreground/60 cursor-not-allowed"
                  >
                    <Lock size={11} />
                    <span>{spec.display_name ?? meta.label}</span>
                  </span>
                );
              }

              return (
                <button
                  key={spec.name}
                  type="button"
                  onClick={() => {
                    setSelectedSpecialty(spec.name);
                    setLatestResult(null);
                    navigate(`/predict/${spec.name}`, { replace: true });
                  }}
                  className={`inline-flex items-center gap-2 rounded-md px-3 py-1.5 text-xs font-medium transition-colors ${
                    isSelected
                      ? "bg-muted text-foreground border border-border"
                      : "text-muted-foreground hover:text-foreground"
                  }`}
                >
                  <span className="h-1.5 w-1.5 rounded-full bg-accent-500" />
                  <span>{spec.display_name ?? meta.label}</span>
                </button>
              );
            })
          )}
        </div>
      </div>

      {/* 12-Column Split Clinical Workspace */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-6 items-start">
        {/* Left Column (7 cols): Patient Intake + Dynamic Schema Form */}
        <div className="xl:col-span-7 space-y-5">
          <PatientSelector
            selectedPatient={selectedPatient}
            onSelect={setSelectedPatient}
          />

          <div className="surface-card p-5 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-2 pb-3.5 border-b border-border">
              <div className="flex items-center gap-2.5">
                <div
                  className={`flex h-8 w-8 items-center justify-center rounded-lg border ${specialtyMeta.badgeBgClass} ${specialtyMeta.badgeTextClass}`}
                >
                  <SpecialtyIcon name={specialtyMeta.iconName} size={15} />
                </div>
                <div>
                  <h2 className="text-xs font-semibold uppercase tracking-wider text-foreground">
                    Step 2 · {specialtyMeta.label} Clinical Parameters
                  </h2>
                  <p className="text-[11px] text-muted-foreground">
                    {schema?.description ?? "Generated dynamically from backend Pydantic schema."}
                  </p>
                </div>
              </div>

              {!selectedPatient ? (
                <span className="text-[11px] font-mono text-amber-600 dark:text-amber-400">
                  Select a patient above first
                </span>
              ) : metadata ? (
                <span className="text-[11px] font-mono text-muted-foreground">
                  {metadata.model_type} · v{metadata.model_version}
                </span>
              ) : null}
            </div>

            {loadingSchema ? (
              <LoadingState text={`Loading ${specialtyMeta.label} JSON Schema...`} />
            ) : schemaError ? (
              <ErrorState
                title="Unable to load prediction schema"
                message={schemaErr?.message || "Specialty schema could not be loaded."}
                onRetry={() => refetchSchema()}
              />
            ) : !schema ? (
              <EmptyState title="No input schema available">
                This specialty has not registered an input schema yet.
              </EmptyState>
            ) : (
              <SchemaForm
                key={selectedSpecialty}
                schema={schema}
                onSubmit={handleSubmit}
                isLoading={createPrediction.isPending}
                disabled={!selectedPatient}
              />
            )}

            {createPrediction.isError && (
              <ErrorState
                title="Prediction Request Failed"
                message={createPrediction.error.message}
              />
            )}
          </div>
        </div>

        {/* Right Column (5 cols): Sticky Live Result, SHAP Analysis, Report & HITL Review */}
        <div className="xl:col-span-5 xl:sticky xl:top-20 space-y-5">
          {!latestResult ? (
            <div className="surface-card p-6 space-y-5">
              <div className="flex items-center justify-between border-b border-border pb-3.5">
                <div className="flex items-center gap-2 text-xs font-mono uppercase tracking-wider text-muted-foreground">
                  <Sparkles size={14} />
                  <span>Live Assessment & XAI Output</span>
                </div>
                <span className="rounded border border-border bg-background px-2 py-0.5 text-[10px] font-mono text-muted-foreground">
                  Awaiting input
                </span>
              </div>

              <div className="space-y-2">
                <h3 className="font-display text-base font-semibold text-foreground">
                  Ready for {specialtyMeta.label} evaluation
                </h3>
                <p className="text-xs leading-relaxed text-muted-foreground">
                  Select or register a patient on the left and submit the clinical parameters to run
                  model inference and compute SHAP feature attributions.
                </p>
              </div>

              <div className="rounded-lg border border-border bg-background p-4 space-y-2.5 text-xs">
                <div className="flex items-center justify-between">
                  <span className="text-muted-foreground">Selected Patient</span>
                  <span className="font-mono font-medium text-foreground">
                    {selectedPatient ? `${selectedPatient.name} (${selectedPatient.patient_code})` : "None selected"}
                  </span>
                </div>
                <div className="flex items-center justify-between">
                  <span className="text-muted-foreground">Model Pipeline</span>
                  <span className="font-mono text-foreground">
                    {metadata ? `${metadata.model_type} v${metadata.model_version}` : specialtyMeta.label}
                  </span>
                </div>
                <div className="flex items-center justify-between">
                  <span className="text-muted-foreground">Explainability</span>
                  <span className="font-mono text-foreground">
                    {metadata ? `${metadata.xai_method.toUpperCase()} TreeExplainer` : "SHAP"}
                  </span>
                </div>
              </div>
            </div>
          ) : (
            <div className="space-y-5">
              <div className="surface-card p-4 flex flex-wrap items-center justify-between gap-3">
                <div className="flex items-center gap-2">
                  <CheckCircle2 size={16} className="text-accent-500" />
                  <span className="text-sm font-semibold text-foreground">
                    Assessment Complete
                  </span>
                  {latestResult.cached && (
                    <span className="rounded-full bg-blue-500/10 border border-blue-500/25 px-2 py-0.5 text-[10px] font-mono text-blue-600 dark:text-blue-300">
                      Duplicate Guard
                    </span>
                  )}
                </div>

                <div className="flex flex-wrap items-center gap-2">
                  <button
                    type="button"
                    onClick={() => generateReport.mutate(latestResult.data.assessment_id)}
                    disabled={generateReport.isPending}
                    className="btn-secondary py-1.5 px-3"
                  >
                    {generateReport.isPending ? (
                      <Loader2 size={13} className="animate-spin" />
                    ) : (
                      <FileText size={13} />
                    )}
                    {generateReport.isSuccess ? "Report Saved" : "Save Report"}
                  </button>

                  <Link
                    to={`/results/${latestResult.data.assessment_id}`}
                    className="btn-primary py-1.5 px-3"
                  >
                    Full Report <ArrowRight size={12} />
                  </Link>
                </div>
              </div>

              <PredictionResultCard
                prediction={latestResult.data.prediction}
                specialty={latestResult.data.specialty}
                assessmentId={latestResult.data.assessment_id}
                modelVersion={latestResult.data.model_version}
                processingTime={latestResult.processingTime}
                inputSummary={latestResult.data.input_summary}
                timestamp={latestResult.data.timestamp}
              />

              <ExplanationView explanation={latestResult.data.explanation} />

              <FeedbackForm assessmentId={latestResult.data.assessment_id} />
            </div>
          )}
        </div>
      </div>

      {/* Subtle footer status row */}
      {metadata && (
        <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] font-mono text-muted-foreground pt-2 border-t border-border">
          <span className="inline-flex items-center gap-1.5">
            <Activity size={12} className="text-accent-500" />
            Model: {metadata.model_type} v{metadata.model_version} ·{" "}
            {schema ? `${Object.keys(schema.properties ?? {}).length} schema features` : metadata.xai_method.toUpperCase()}
          </span>
          <span>
            Dataset: {metadata.dataset_name} ({metadata.dataset_size} records)
          </span>
        </div>
      )}
    </div>
  );
}
