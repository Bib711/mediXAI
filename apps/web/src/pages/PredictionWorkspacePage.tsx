import { useEffect, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { ArrowRight, CheckCircle2, FileText, Loader2, Stethoscope } from "lucide-react";
import {
  useCreatePrediction,
  useGenerateReport,
  useSpecialties,
  useSpecialtySchema,
} from "../hooks/useApi";
import { PageHeader } from "../components/common/PageHeader";
import { LoadingState } from "../components/common/LoadingState";
import { ErrorState } from "../components/common/ErrorState";
import { EmptyState } from "../components/common/EmptyState";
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
  const activeSpecialties = (specialties ?? []).filter((s) => s.status === "active");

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
    } else if (activeSpecialties.length > 0 && !activeSpecialties.some((s) => s.name === selectedSpecialty)) {
      setSelectedSpecialty(activeSpecialties[0].name);
    }
  }, [routeSpecialty, activeSpecialties, selectedSpecialty]);

  const {
    data: schema,
    isLoading: loadingSchema,
    isError: schemaError,
    error: schemaErr,
    refetch: refetchSchema,
  } = useSpecialtySchema(selectedSpecialty);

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
      <PageHeader
        eyebrow="Schema-Driven Assessment"
        title="Clinical Prediction Workspace"
        description="Forms are dynamically generated from the backend Pydantic JSON Schema for the selected specialty. Select a patient and submit clinical parameters to run inference and SHAP attribution."
      />

      {/* Active Specialty Selector */}
      <div className="glass-card p-4 flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2 text-xs font-semibold text-slate-600 dark:text-slate-300">
          <Stethoscope size={15} className="text-accent-500" />
          <span>Active Specialty:</span>
        </div>

        <div className="flex flex-wrap gap-2">
          {loadingSpecs ? (
            <span className="text-xs text-slate-500">Loading...</span>
          ) : activeSpecialties.length === 0 ? (
            <span className="text-xs text-amber-600 dark:text-amber-400">
              No active specialty modules registered.
            </span>
          ) : (
            activeSpecialties.map((spec) => {
              const meta = getSpecialtyMeta(spec.name);
              const isSelected = spec.name === selectedSpecialty;
              return (
                <button
                  key={spec.name}
                  type="button"
                  onClick={() => {
                    setSelectedSpecialty(spec.name);
                    setLatestResult(null);
                    navigate(`/predict/${spec.name}`, { replace: true });
                  }}
                  className={`inline-flex items-center gap-2 rounded-xl border px-3.5 py-2 text-xs font-bold transition-colors ${
                    isSelected
                      ? "border-accent-500 bg-accent-500/15 text-accent-700 dark:text-accent-300"
                      : "border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-800/40 text-slate-600 dark:text-slate-400"
                  }`}
                >
                  <span>{meta.icon}</span>
                  <span>{spec.display_name ?? meta.label}</span>
                </button>
              );
            })
          )}
        </div>
      </div>

      {/* Step 1: Patient Selector */}
      <PatientSelector
        selectedPatient={selectedPatient}
        onSelect={setSelectedPatient}
      />

      {/* Step 2: Schema-Driven Clinical Input Form */}
      <div className="glass-card p-6 space-y-5">
        <div className="flex flex-wrap items-center justify-between gap-2 pb-4 border-b border-slate-200 dark:border-slate-700/40">
          <div>
            <h3 className="text-xs font-bold uppercase tracking-wider text-slate-700 dark:text-slate-300">
              Step 2 · Enter {specialtyMeta.label} Clinical Data
            </h3>
            <p className="text-[11px] text-slate-500 mt-0.5">
              {schema?.description ?? "Generated dynamically from backend input schema."}
            </p>
          </div>
          {!selectedPatient && (
            <span className="text-xs font-semibold text-amber-600 dark:text-amber-400">
              Select or register a patient above before submitting
            </span>
          )}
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

      {/* Step 3: Live Output + Explanation + Feedback */}
      {latestResult && (
        <section className="space-y-6 pt-2">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-2">
              <CheckCircle2 size={18} className="text-accent-600 dark:text-accent-400" />
              <h2 className="font-display text-lg font-bold text-slate-900 dark:text-slate-100">
                Assessment Complete
              </h2>
              {latestResult.cached && (
                <span className="rounded-full bg-blue-500/10 border border-blue-500/25 px-2.5 py-0.5 text-[10px] font-bold text-blue-600 dark:text-blue-300">
                  Duplicate Guard Returned Existing Assessment
                </span>
              )}
            </div>

            <div className="flex flex-wrap items-center gap-2.5">
              <button
                type="button"
                onClick={() => generateReport.mutate(latestResult.data.assessment_id)}
                disabled={generateReport.isPending}
                className="inline-flex items-center gap-1.5 rounded-xl border border-slate-200 dark:border-slate-700/60 bg-white dark:bg-slate-800/50 px-3.5 py-2 text-xs font-semibold text-slate-700 dark:text-slate-200 hover:bg-slate-50 dark:hover:bg-slate-800 transition-colors"
              >
                {generateReport.isPending ? (
                  <Loader2 size={14} className="animate-spin" />
                ) : (
                  <FileText size={14} />
                )}
                {generateReport.isSuccess ? "Report Record Saved" : "Generate Clinical Report"}
              </button>

              <Link
                to={`/results/${latestResult.data.assessment_id}`}
                className="inline-flex items-center gap-1.5 rounded-xl bg-accent-600 hover:bg-accent-700 px-3.5 py-2 text-xs font-bold text-white transition-colors"
              >
                Open Assessment Page <ArrowRight size={13} />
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
        </section>
      )}
    </div>
  );
}
