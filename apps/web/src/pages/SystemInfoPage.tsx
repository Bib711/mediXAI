import { CheckCircle2, Clock, Lock } from "lucide-react";
import { useHealth } from "../hooks/useApi";
import { PageHeader } from "../components/common/PageHeader";

const featureMatrix = [
  { id: 1, name: "Multi-Specialty Disease Prediction", status: "Active (Cardiology)", note: "Registry + contract active; 3 departments planned." },
  { id: 2, name: "Medical Image Analysis", status: "Seam Ready", note: "Input schema supports file upload widget; MRI/X-ray models planned." },
  { id: 3, name: "Tabular Clinical Data Analysis", status: "Implemented", note: "Cardiology pipeline using UCI Cleveland clinical attributes." },
  { id: 4, name: "Explainable AI (XAI)", status: "Implemented", note: "Real SHAP TreeExplainer attributions computed per prediction." },
  { id: 5, name: "Visual Heatmap Generation", status: "Seam Ready", note: "Explanation contract & UI include heatmap slot for Grad-CAM." },
  { id: 6, name: "Human-in-the-Loop Learning", status: "Thin Slice", note: "Accept/Reject/Correct feedback captured as pending verification." },
  { id: 7, name: "Model Performance Monitoring", status: "Static Artifacts", note: "Model Info page displays held-out metrics, ROC, confusion matrix, SHAP." },
  { id: 8, name: "Secure AI Processing & Data Isolation", status: "Seam + Audit DB", note: "Pseudonymous patient codes, audit log table, RBAC user dependency." },
  { id: 9, name: "Probability Display & Low-Probability Flag", status: "Implemented", note: "Uncalibrated probabilities displayed with configurable threshold flag." },
  { id: 10, name: "Centralized Clinical Dashboard", status: "Doctor View Active", note: "Landing page, overview, workspace, results, history, and model info." },
];

export function SystemInfoPage() {
  const { data: health } = useHealth();

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="Architecture & Scope Transparency"
        title="Modular Monolith Foundation"
        description="Honest feature boundary map aligned with the SRS architecture and foundation specification. Planned capabilities are clearly separated from implemented features."
      />

      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        <article className="surface-card p-6 space-y-3">
          <h3 className="font-display text-base font-semibold text-foreground">
            Implemented Architecture Boundaries
          </h3>
          <ul className="space-y-2.5 text-xs text-muted-foreground">
            <li className="flex items-start gap-2">
              <CheckCircle2 size={14} className="mt-0.5 text-accent-500 shrink-0" />
              <span>
                Versioned FastAPI backend (<code className="font-mono text-foreground">/api/v1</code>) with X-Request-ID traceability and standard error envelope.
              </span>
            </li>
            <li className="flex items-start gap-2">
              <CheckCircle2 size={14} className="mt-0.5 text-accent-500 shrink-0" />
              <span>
                11-table SRS SQLite schema via SQLAlchemy async repositories (swappable to PostgreSQL by config).
              </span>
            </li>
            <li className="flex items-start gap-2">
              <CheckCircle2 size={14} className="mt-0.5 text-accent-500 shrink-0" />
              <span>
                Pluggable <code className="font-mono text-foreground">SpecialtyModule</code> contract + schema-driven React workspace.
              </span>
            </li>
            <li className="flex items-start gap-2">
              <CheckCircle2 size={14} className="mt-0.5 text-accent-500 shrink-0" />
              <span>
                Offline scikit-learn training isolated from inference; fitted preprocessing serialized with model.
              </span>
            </li>
          </ul>
        </article>

        <article className="surface-card p-6 space-y-3">
          <h3 className="font-display text-base font-semibold text-foreground">
            Deferred / Planned Seams
          </h3>
          <ul className="space-y-2.5 text-xs text-muted-foreground">
            <li className="flex items-start gap-2">
              <Lock size={14} className="mt-0.5 shrink-0" />
              <span>Neurology (Brain MRI) module; Pulmonology (Chest X-ray), Cardiology (RF + 12-lead ECG), and Osteology (Fracture, Knee OA, Bone Tumor) research modules are active.</span>
            </li>
            <li className="flex items-start gap-2">
              <Lock size={14} className="mt-0.5 shrink-0" />
              <span>Admin verification workflow, retraining pipeline execution, and model promotion UI.</span>
            </li>
            <li className="flex items-start gap-2">
              <Lock size={14} className="mt-0.5 shrink-0" />
              <span>Full JWT/OAuth2 authentication enforcement (demo role seam active; auth routes available).</span>
            </li>
            <li className="flex items-start gap-2">
              <Clock size={14} className="mt-0.5 text-blue-500 shrink-0" />
              <span>
                API Status: {health ? `${health.service} (${health.environment})` : "Checking..."}
              </span>
            </li>
          </ul>
        </article>
      </div>

      {/* Feature Matrix */}
      <div className="surface-card overflow-hidden">
        <div className="px-6 py-4 border-b border-border bg-muted/30">
          <h3 className="text-[11px] font-mono font-semibold uppercase tracking-wider text-muted-foreground">
            Required Platform Features Status
          </h3>
        </div>
        <div className="divide-y divide-border">
          {featureMatrix.map((f) => (
            <div
              key={f.id}
              className="px-6 py-3.5 flex flex-col sm:flex-row sm:items-center justify-between gap-2 text-xs"
            >
              <div>
                <span className="font-mono text-muted-foreground mr-2">
                  #{f.id.toString().padStart(2, "0")}
                </span>
                <strong className="font-medium text-foreground">{f.name}</strong>
                <p className="text-muted-foreground mt-0.5 sm:ml-7">{f.note}</p>
              </div>
              <span className="self-start sm:self-center shrink-0 rounded-full border border-border bg-background px-2.5 py-0.5 text-[11px] font-mono text-foreground">
                {f.status}
              </span>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
