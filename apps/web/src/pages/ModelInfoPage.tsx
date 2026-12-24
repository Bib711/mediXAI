import { useEffect, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { Lock } from "lucide-react";
import { useAuth } from "../contexts/AuthContext";
import { useCardiologyEcgMetadata, useSpecialties, useSpecialtyMetadata } from "../hooks/useApi";
import { EcgModelInfoSection } from "../components/cardiology/EcgModelInfoSection";
import { PageHeader } from "../components/common/PageHeader";
import { LoadingState } from "../components/common/LoadingState";
import { ErrorState } from "../components/common/ErrorState";
import { EmptyState } from "../components/common/EmptyState";
import { SpecialtyIcon } from "../components/common/SpecialtyIcon";
import { ModelInfoCard } from "../components/model/ModelInfoCard";
import { getSpecialtyMeta } from "../lib/constants";

export function ModelInfoPage() {
  const { specialty: routeSpecialty } = useParams<{ specialty?: string }>();
  const { isDoctor, isAssistant, activeDepartment } = useAuth();
  const { data: specialties } = useSpecialties();

  const normalizedRoute = routeSpecialty?.trim().toLowerCase();
  const isDepartmentBlocked = Boolean(
    isDoctor && activeDepartment && normalizedRoute && normalizedRoute !== activeDepartment
  );

  const activeModels = (specialties ?? []).filter(
    (s) => s.status === "active" && (!(isDoctor && activeDepartment) || s.name === activeDepartment)
  );

  const [selected, setSelected] = useState<string>(
    normalizedRoute ?? activeDepartment ?? "cardiology"
  );

  useEffect(() => {
    if (normalizedRoute) {
      setSelected(normalizedRoute);
    } else if (isDoctor && activeDepartment) {
      setSelected(activeDepartment);
    }
  }, [normalizedRoute, isDoctor, activeDepartment]);

  const { data: metadata, isLoading, isError, error, refetch } = useSpecialtyMetadata(
    selected,
    !isDepartmentBlocked && !isAssistant
  );
  const { data: ecgMetadata } = useCardiologyEcgMetadata(
    selected === "cardiology" && !isDepartmentBlocked && !isAssistant
  );

  if (isAssistant) {
    return (
      <div className="max-w-lg mx-auto surface-card p-6 space-y-3 my-8">
        <div className="flex items-center gap-2.5 text-amber-400">
          <Lock size={18} />
          <h2 className="text-sm font-semibold text-foreground">
            Clinical Model Pages Restricted
          </h2>
        </div>
        <p className="text-xs text-muted-foreground leading-relaxed">
          Department assistant accounts handle Patient Intake only and do not access clinical
          prediction models or evaluation metrics.
        </p>
        <div className="pt-1">
          <Link
            to={activeDepartment ? `/intake/${activeDepartment}` : "/intake"}
            className="btn-primary text-xs px-3.5 py-2"
          >
            Return to Patient Intake
          </Link>
        </div>
      </div>
    );
  }

  if (isDepartmentBlocked && activeDepartment) {
    const activeLabel = getSpecialtyMeta(activeDepartment).label;
    return (
      <div className="max-w-lg mx-auto surface-card p-6 space-y-3 my-8">
        <div className="flex items-center gap-2.5 text-red-400">
          <Lock size={18} />
          <h2 className="text-sm font-semibold text-foreground">
            Model Evidence Restricted to {activeLabel}
          </h2>
        </div>
        <p className="text-xs text-muted-foreground leading-relaxed">
          Your signed-in account can only inspect model evidence for your active{" "}
          <span className="font-semibold text-foreground">{activeLabel}</span> department.
        </p>
        <div className="pt-1">
          <Link to={`/models/${activeDepartment}`} className="btn-primary text-xs px-3.5 py-2">
            View {activeLabel} Model Info
          </Link>
        </div>
      </div>
    );
  }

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
        <div className="space-y-8">
          <ModelInfoCard metadata={metadata} />
          {selected === "cardiology" && ecgMetadata && (
            <EcgModelInfoSection metadata={ecgMetadata} />
          )}
        </div>
      )}
    </div>
  );
}
