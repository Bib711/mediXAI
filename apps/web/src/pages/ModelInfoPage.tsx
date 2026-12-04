import { useState } from "react";
import { useParams } from "react-router-dom";
import { useSpecialties, useSpecialtyMetadata } from "../hooks/useApi";
import { PageHeader } from "../components/common/PageHeader";
import { LoadingState } from "../components/common/LoadingState";
import { ErrorState } from "../components/common/ErrorState";
import { EmptyState } from "../components/common/EmptyState";
import { ModelInfoCard } from "../components/model/ModelInfoCard";
import { getSpecialtyMeta } from "../lib/constants";

export function ModelInfoPage() {
  const { specialty: routeSpecialty } = useParams<{ specialty?: string }>();
  const { data: specialties } = useSpecialties();
  const activeModels = (specialties ?? []).filter((s) => s.status === "active");

  const [selected, setSelected] = useState<string>(routeSpecialty ?? "cardiology");
  const { data: metadata, isLoading, isError, error, refetch } = useSpecialtyMetadata(selected);

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="Model Performance & Transparency"
        title="Model Artifacts & Evaluation"
        description="Versioned evaluation metrics, dataset provenance, preprocessing pipeline, artifact hashes, and known limitations loaded directly from serialized model metadata."
      />

      {activeModels.length > 0 && (
        <div className="flex flex-wrap gap-2">
          {activeModels.map((spec) => {
            const meta = getSpecialtyMeta(spec.name);
            return (
              <button
                key={spec.name}
                type="button"
                onClick={() => setSelected(spec.name)}
                className={`inline-flex items-center gap-2 rounded-xl border px-4 py-2 text-xs font-bold transition-colors ${
                  selected === spec.name
                    ? "border-accent-500 bg-accent-500/15 text-accent-700 dark:text-accent-300"
                    : "border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-800/40 text-slate-600 dark:text-slate-400"
                }`}
              >
                <span>{meta.icon}</span>
                <span>{spec.display_name ?? meta.label}</span>
              </button>
            );
          })}
        </div>
      )}

      {isLoading ? (
        <LoadingState text="Loading model metadata and evaluation artifacts..." />
      ) : isError ? (
        <ErrorState
          title="Model Metadata Unavailable"
          message={error.message}
          onRetry={() => refetch()}
        />
      ) : !metadata ? (
        <EmptyState title="No model metadata found">
          No trained artifact metadata is available for this specialty yet.
        </EmptyState>
      ) : (
        <ModelInfoCard metadata={metadata} />
      )}
    </div>
  );
}
