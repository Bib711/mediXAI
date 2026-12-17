import { useSpecialties } from "../hooks/useApi";
import { useAuth } from "../contexts/AuthContext";
import { PageHeader } from "../components/common/PageHeader";
import { LoadingState } from "../components/common/LoadingState";
import { ErrorState } from "../components/common/ErrorState";
import { SpecialtyCard } from "../components/specialties/SpecialtyCard";
import type { SpecialtyInfo } from "../api/types";

const FALLBACK_DEPARTMENTS: SpecialtyInfo[] = [
  { name: "neurology", display_name: "Neurology", modality: "Brain MRI analysis", status: "planned", description: "Planned module for neurological MRI classification and Grad-CAM heatmaps." },
  { name: "cardiology", display_name: "Cardiology", modality: "Structured clinical data", status: "planned", description: "Cardiovascular heart disease prediction with SHAP explanations." },
  { name: "pulmonology", display_name: "Pulmonology", modality: "Chest X-ray analysis", status: "planned", description: "Planned module for respiratory imaging and Grad-CAM heatmaps." },
  { name: "osteology", display_name: "Osteology", modality: "Bone and joint analysis", status: "not_configured", description: "Target condition and dataset pending selection." },
];

export function SpecialtySelectionPage() {
  const { isDoctor, activeDepartment } = useAuth();
  const { data: specialties, isLoading, isError, error, refetch } = useSpecialties();

  const baseItems =
    specialties && specialties.length > 0 ? specialties : FALLBACK_DEPARTMENTS;
  const items =
    isDoctor && activeDepartment
      ? baseItems.filter((s) => s.name === activeDepartment)
      : baseItems;

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="Specialty Registry"
        title="Four departments. One shared contract."
        description="Every department implements the SpecialtyModule contract (input schema, fitted preprocessing, inference, XAI explanation, and artifact metadata). New specialties register without rewriting routes or shared UI."
      />

      {isLoading ? (
        <LoadingState text="Discovering registered specialties from backend..." />
      ) : isError ? (
        <ErrorState
          title="Could not load live specialty registry"
          message={`${error.message} Showing static planned departments below.`}
          onRetry={() => refetch()}
        />
      ) : null}

      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        {items.map((specialty) => (
          <SpecialtyCard key={specialty.name} specialty={specialty} />
        ))}
      </div>
    </div>
  );
}
