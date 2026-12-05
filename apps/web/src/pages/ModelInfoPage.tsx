import { useEffect, useState } from "react";
import { useParams } from "react-router-dom";
import { useSpecialties, useSpecialtyMetadata } from "../hooks/useApi";
import { PageHeader } from "../components/common/PageHeader";
import { LoadingState } from "../components/common/LoadingState";
import { ErrorState } from "../components/common/ErrorState";
import { EmptyState } from "../components/common/EmptyState";
import { SpecialtyIcon } from "../components/common/SpecialtyIcon";
import { ModelInfoCard } from "../components/model/ModelInfoCard";
import { getSpecialtyMeta } from "../lib/constants";

export function ModelInfoPage() {
  const { specialty: routeSpecialty } = useParams<{ specialty?: string }>();
  const { data: specialties } = useSpecialties();
  const activeModels = (specialties ?? []).filter((s) => s.status === "active");

  const [selected, setSelected] = useState<string>(routeSpecialty ?? "cardiology");

  useEffect(() => {
    if (routeSpecialty) {
      setSelected(routeSpecialty);
    }
  }, [routeSpecialty]);

  const { data: metadata, isLoading, isError, error, refetch } = useSpecialtyMetadata(selected);

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="Model Performance & Transparency"
        title="Model Artifacts & Evaluation"
        description="Versioned evaluation metrics, dataset provenance, preprocessing pipeline, artifact hashes, and known limitations loaded directly from serialized model metadata."
      />

      {activeModels.length > 0 && (
        <div className="inline-flex flex-wrap gap-1.5 rounded-lg border border-border bg-card p-1">
          {activeModels.map((spec) => {
            const meta = getSpecialtyMeta(spec.name);
            const isSelected = selected === spec.name;
            return (
              <button
                key={spec.name}
                type="button"
                onClick={() => setSelected(spec.name)}
                className={`inline-flex items-center gap-2 rounded-md px-3 py-1.5 text-xs font-medium transition-colors ${
                  isSelected
                    ? "bg-muted text-foreground border border-border"
                    : "text-muted-foreground hover:text-foreground"
                }`}
              >
                <SpecialtyIcon name={meta.iconName} size={14} className={meta.badgeTextClass} />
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
