/** App-wide constants and single source of truth for navigation & specialty UI metadata. */

export const APP_NAME = "MediXAI";
export const APP_SUBTITLE = "Clinical Decision Support";
export const API_VERSION = "v1";

export type SpecialtyIconName = "heart" | "brain" | "lungs" | "bone" | "microscope";

/** Specialty definitions — single source of truth for icons, labels, and fallback descriptions. */
export const SPECIALTY_META: Record<
  string,
  {
    label: string;
    iconName: SpecialtyIconName;
    badgeTextClass: string;
    badgeBgClass: string;
    description: string;
    modality: string;
  }
> = {
  cardiology: {
    label: "Cardiology",
    iconName: "heart",
    badgeTextClass: "text-red-500 dark:text-red-400",
    badgeBgClass: "bg-red-500/10 border-red-500/20",
    description: "Coronary risk stratification using clinical parameters and SHAP attribution.",
    modality: "Clinical / Tabular",
  },
  neurology: {
    label: "Neurology",
    iconName: "brain",
    badgeTextClass: "text-purple-500 dark:text-purple-400",
    badgeBgClass: "bg-purple-500/10 border-purple-500/20",
    description: "Brain MRI tumor & neurological imaging classification (planned).",
    modality: "Brain MRI / Imaging",
  },
  pulmonology: {
    label: "Pulmonology",
    iconName: "lungs",
    badgeTextClass: "text-blue-500 dark:text-blue-400",
    badgeBgClass: "bg-blue-500/10 border-blue-500/20",
    description: "Thoracic pathology screening via chest radiograph imaging (planned).",
    modality: "Chest X-ray / Imaging",
  },
  osteology: {
    label: "Osteology",
    iconName: "bone",
    badgeTextClass: "text-amber-500 dark:text-amber-400",
    badgeBgClass: "bg-amber-500/10 border-amber-500/20",
    description:
      "Limb & joint X-ray research demo for fracture detection, knee OA (KL 0–4), and bone tumor screening with Grad-CAM & LIME.",
    modality: "Limb & Joint X-ray",
  },
};

export function getSpecialtyMeta(name: string) {
  return (
    SPECIALTY_META[name] ?? {
      label: name.charAt(0).toUpperCase() + name.slice(1),
      iconName: "microscope" as SpecialtyIconName,
      badgeTextClass: "text-emerald-600 dark:text-emerald-400",
      badgeBgClass: "bg-emerald-500/10 border-emerald-500/20",
      description: "Registered specialty module.",
      modality: "Clinical",
    }
  );
}

/** Shared sidebar navigation links (single source of truth). */
export const NAV_LINKS = [
  { to: "/dashboard", label: "Overview", icon: "LayoutDashboard" },
  { to: "/specialties", label: "Specialties", icon: "Stethoscope" },
  { to: "/predict", label: "Prediction Workspace", icon: "Activity" },
  { to: "/history", label: "Assessment History", icon: "ClipboardList" },
  { to: "/models", label: "Model Performance", icon: "BarChart3" },
  { to: "/system", label: "System Architecture", icon: "Settings" },
] as const;

export const PLANNED_MILESTONES = [
  { label: "Model Retraining Execution" },
] as const;
