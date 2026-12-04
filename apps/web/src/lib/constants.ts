/** App-wide constants for scalability. */

export const APP_NAME = "MediXAI";
export const APP_SUBTITLE = "Asthra Foundation";
export const API_VERSION = "v1";

/** Specialty definitions — single source of truth for the frontend.
 *  New specialties auto-discovered from backend; this provides UI metadata. */
export const SPECIALTY_META: Record<
  string,
  { label: string; icon: string; color: string; bgClass: string; description: string; modality: string }
> = {
  cardiology: {
    label: "Cardiology",
    icon: "🫀",
    color: "text-red-400",
    bgClass: "bg-red-500/10 border-red-500/20",
    description: "Heart disease risk prediction using clinical parameters and ECG data.",
    modality: "Clinical / Tabular",
  },
  neurology: {
    label: "Neurology",
    icon: "🧠",
    color: "text-purple-400",
    bgClass: "bg-purple-500/10 border-purple-500/20",
    description: "Brain disorder analysis using MRI imaging and clinical data.",
    modality: "MRI / Imaging",
  },
  pulmonology: {
    label: "Pulmonology",
    icon: "🫁",
    color: "text-blue-400",
    bgClass: "bg-blue-500/10 border-blue-500/20",
    description: "Lung condition assessment using chest X-ray analysis.",
    modality: "X-ray / Imaging",
  },
  osteology: {
    label: "Osteology",
    icon: "🦴",
    color: "text-amber-400",
    bgClass: "bg-amber-500/10 border-amber-500/20",
    description: "Bone density and fracture risk assessment from imaging.",
    modality: "X-ray / Imaging",
  },
};

/** Get specialty metadata with fallback for unknown specialties. */
export function getSpecialtyMeta(name: string) {
  return (
    SPECIALTY_META[name] ?? {
      label: name.charAt(0).toUpperCase() + name.slice(1),
      icon: "🔬",
      color: "text-accent-400",
      bgClass: "bg-accent-500/10 border-accent-500/20",
      description: "Specialty module.",
      modality: "Clinical",
    }
  );
}

/** Navigation links. */
export const NAV_LINKS = [
  { to: "/", label: "Dashboard", icon: "LayoutDashboard" },
  { to: "/specialties", label: "Specialties", icon: "Stethoscope" },
  { to: "/predict", label: "New Prediction", icon: "Brain" },
  { to: "/history", label: "History", icon: "ClipboardList" },
  { to: "/models", label: "Model Info", icon: "BarChart3" },
  { to: "/system", label: "System", icon: "Settings" },
] as const;
