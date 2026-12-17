import { Link } from "react-router-dom";
import { motion } from "framer-motion";
import {
  Activity,
  ArrowRight,
  BarChart3,
  CheckCircle2,
  ClipboardCheck,
  FileText,
  Lock,
  Moon,
  ShieldCheck,
  Sun,
} from "lucide-react";
import { useTheme } from "../contexts/ThemeContext";
import { useSpecialties, useSpecialtyMetadata } from "../hooks/useApi";
import { SpecialtyIcon } from "../components/common/SpecialtyIcon";
import { getSpecialtyMeta } from "../lib/constants";
import type { SpecialtyInfo } from "../api/types";

const FALLBACK_SPECIALTIES: SpecialtyInfo[] = [
  {
    name: "cardiology",
    display_name: "Cardiology",
    modality: "Clinical / Tabular",
    status: "active",
    description: "Coronary risk stratification & per-patient SHAP clinical attribution.",
  },
  {
    name: "neurology",
    display_name: "Neurology",
    modality: "Brain MRI / Imaging",
    status: "planned",
    description: "Brain tumor & MRI classification with Grad-CAM spatial overlays.",
  },
  {
    name: "pulmonology",
    display_name: "Pulmonology",
    modality: "Chest X-ray / Imaging",
    status: "planned",
    description: "Thoracic pathology screening from chest radiographs.",
  },
  {
    name: "osteology",
    display_name: "Osteology",
    modality: "X-ray / Imaging",
    status: "not_configured",
    description: "Musculoskeletal & bone density assessment (target pending).",
  },
];

const SAMPLE_SHAP_PREVIEW = [
  { label: "Thalassemia", value: 0.109, width: "92%" },
  { label: "Chest Pain Type", value: 0.081, width: "68%" },
  { label: "Major Vessels", value: 0.075, width: "63%" },
];

const SAMPLE_PULMONOLOGY_PREVIEW = [
  { label: "Pulmonary Fibrosis", value: 0.886, width: "89%" },
  { label: "Pneumonia Pattern", value: 0.362, width: "36%" },
  { label: "Pleural Thickening", value: 0.345, width: "35%" },
];

const PIPELINE_STEPS = [
  {
    step: "STEP 01",
    title: "Schema Intake",
    description:
      "Dynamic forms generated directly from backend Pydantic JSON Schema with strict clinical range checks and unit normalization.",
    icon: FileText,
  },
  {
    step: "STEP 02",
    title: "Uncalibrated Probability + SHAP",
    description:
      "Deterministic scikit-learn inference paired with exact TreeExplainer feature attribution vectors and low-probability threshold flags.",
    icon: BarChart3,
  },
  {
    step: "STEP 03",
    title: "Physician HITL & PDF Report",
    description:
      "Human-in-the-loop clinician sign-off stored as pending verification alongside clean two-page printable assessment reports.",
    icon: ClipboardCheck,
  },
];

export function LandingPage() {
  const { theme, toggleTheme } = useTheme();
  const { data: liveSpecialties } = useSpecialties();
  const { data: cardioMeta } = useSpecialtyMetadata(
    "cardiology",
    !liveSpecialties || liveSpecialties.some((s) => s.name === "cardiology")
  );

  const specialties =
    liveSpecialties && liveSpecialties.length > 0 ? liveSpecialties : FALLBACK_SPECIALTIES;
  const pulmActive = specialties.some((s) => s.name === "pulmonology" && s.status === "active");
  const { data: pulmMeta } = useSpecialtyMetadata("pulmonology", pulmActive);

  const accuracyPct = cardioMeta?.metrics?.accuracy
    ? `${(cardioMeta.metrics.accuracy * 100).toFixed(1)}%`
    : "91.8%";
  const rocAuc = cardioMeta?.metrics?.roc_auc
    ? cardioMeta.metrics.roc_auc.toFixed(4)
    : "0.9578";
  const datasetSize = cardioMeta?.dataset_size ?? 303;
  const datasetLabel = cardioMeta?.dataset_name
    ? `${cardioMeta.dataset_name} samples`
    : "UCI Cleveland samples";
  const modelVersion = cardioMeta?.model_version ?? "1.0.0";
  const modelType = cardioMeta?.model_type ?? "RandomForestClassifier";

  const pulmMacroAuroc = pulmMeta?.metrics?.macro_auroc
    ? pulmMeta.metrics.macro_auroc.toFixed(4)
    : "0.8409";
  const pulmMicroAuroc = pulmMeta?.metrics?.micro_auroc
    ? pulmMeta.metrics.micro_auroc.toFixed(4)
    : "0.8699";
  const pulmFindingCount = pulmMeta?.metrics?.evaluated_class_count
    ? Math.round(pulmMeta.metrics.evaluated_class_count)
    : 14;
  const pulmModelVersion = pulmMeta?.model_version ?? "joint15-tbx11k-tb-only";
  const pulmModelType = (pulmMeta?.model_type ?? "PyTorch DenseNet121").replace(
    /\s*\([^)]*\)\s*$/,
    ""
  );

  return (
    <div className="min-h-screen bg-background text-foreground flex flex-col">
      {/* Sticky Top Navbar */}
      <header className="sticky top-0 z-40 border-b border-border bg-background/95 backdrop-blur-sm">
        <div className="mx-auto flex h-14 max-w-7xl items-center justify-between px-4 sm:px-8">
          <Link to="/" className="flex items-center gap-2.5">
            <div className="flex h-8 w-8 items-center justify-center rounded-lg border border-border bg-card text-foreground">
              <Activity size={16} strokeWidth={2} />
            </div>
            <span className="font-display text-sm font-semibold tracking-tight text-foreground">
              MediXAI
            </span>
          </Link>

          <nav aria-label="Landing navigation" className="hidden md:flex items-center gap-7 text-xs font-medium text-muted-foreground">
            <a href="#capabilities" className="hover:text-foreground transition-colors">
              Capabilities
            </a>
            <a href="#specialties" className="hover:text-foreground transition-colors">
              Specialties
            </a>
            <Link to="/models" className="hover:text-foreground transition-colors">
              Model Evidence
            </Link>
            <Link to="/system" className="hover:text-foreground transition-colors">
              Architecture
            </Link>
          </nav>

          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={toggleTheme}
              aria-label={`Switch to ${theme === "dark" ? "light" : "dark"} mode`}
              title={`Switch to ${theme === "dark" ? "light" : "dark"} mode`}
              className="flex h-8 w-8 items-center justify-center rounded-lg border border-border bg-card text-muted-foreground hover:text-foreground hover:bg-muted transition-colors"
            >
              {theme === "dark" ? <Sun size={14} /> : <Moon size={14} />}
            </button>
            <Link to="/login?portal=doctor" className="btn-secondary inline-flex py-1.5 px-3">
              Doctor Portal
            </Link>
            <Link to="/login?portal=admin" className="btn-secondary hidden sm:inline-flex py-1.5 px-3">
              Admin Login
            </Link>
          </div>
        </div>
      </header>

      <main className="flex-1">
        {/* Asymmetric Split Hero */}
        <section className="border-b border-border">
          <div className="mx-auto max-w-7xl px-4 sm:px-8 py-14 sm:py-20 lg:py-24 grid grid-cols-1 lg:grid-cols-12 gap-10 lg:gap-12 items-center">
            <motion.div
              initial={{ opacity: 0, y: 10 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.3 }}
              className="lg:col-span-6 space-y-6"
            >
              <div className="inline-flex items-center gap-2 rounded-full border border-border bg-card px-3 py-1 text-[11px] font-mono text-muted-foreground">
                <span className="h-1.5 w-1.5 rounded-full bg-accent-500" />
                CDSS · EXPLAINABLE CLINICAL INTELLIGENCE
              </div>

              <h1 className="font-display text-4xl sm:text-5xl font-semibold tracking-tight leading-[1.08] text-foreground">
                Clinical AI that explains every signal.
              </h1>

              <p className="max-w-[54ch] text-sm sm:text-base leading-relaxed text-muted-foreground">
                Multi-specialty clinical decision support built strictly for physician review —
                pairing uncalibrated class probability estimates with feature-level SHAP attributions
                and structured human-in-the-loop audit trails.
              </p>

              <div className="flex flex-wrap items-center gap-3 pt-1">
                <Link to="/models/cardiology" className="btn-secondary px-5 py-2.5 text-xs">
                  Explore Model Evidence
                </Link>
              </div>
            </motion.div>

            {/* Right: Real Provenance & XAI Evidence Preview Cards */}
            <motion.div
              initial={{ opacity: 0, y: 12 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.35, delay: 0.06 }}
              className="lg:col-span-6 space-y-4"
            >
              <div className="surface-card overflow-hidden">
                <div className="flex flex-wrap items-center justify-between gap-2 px-5 py-3.5 border-b border-border bg-muted/30">
                  <div className="flex items-center gap-2 text-xs font-mono text-foreground">
                    <span className="h-2 w-2 rounded-full bg-accent-500" />
                    <span>Cardiology · {modelType} v{modelVersion}</span>
                  </div>
                  <span className="inline-flex items-center gap-1.5 rounded-md border border-border bg-background px-2 py-0.5 text-[10px] font-mono text-muted-foreground">
                    <ShieldCheck size={11} className="text-accent-500" />
                    Physician Review Required
                  </span>
                </div>

                {/* Hairline-divided verified model metrics */}
                <div className="grid grid-cols-3 divide-x divide-border border-b border-border">
                  <div className="p-4 sm:p-5">
                    <p className="font-display text-xl sm:text-2xl font-semibold text-foreground tabular-nums">
                      {accuracyPct}
                    </p>
                    <p className="mt-1 text-[11px] font-mono text-muted-foreground">
                      Held-out Accuracy
                    </p>
                  </div>
                  <div className="p-4 sm:p-5">
                    <p className="font-display text-xl sm:text-2xl font-semibold text-foreground tabular-nums">
                      {rocAuc}
                    </p>
                    <p className="mt-1 text-[11px] font-mono text-muted-foreground">ROC AUC</p>
                  </div>
                  <div className="p-4 sm:p-5">
                    <p className="font-display text-xl sm:text-2xl font-semibold text-foreground tabular-nums">
                      {datasetSize}
                    </p>
                    <p className="mt-1 text-[11px] font-mono text-muted-foreground truncate">
                      {datasetLabel}
                    </p>
                  </div>
                </div>

                {/* Sample SHAP Preview */}
                <div className="p-5 space-y-3.5">
                  <div className="flex items-center justify-between text-[10px] font-mono uppercase tracking-wider text-muted-foreground">
                    <span>Sample Case SHAP Attribution</span>
                    <span>log-odds contribution</span>
                  </div>
                  <div className="space-y-3">
                    {SAMPLE_SHAP_PREVIEW.map((item) => (
                      <div key={item.label} className="space-y-1">
                        <div className="flex items-center justify-between text-xs">
                          <span className="text-foreground font-medium">{item.label}</span>
                          <span className="font-mono text-muted-foreground tabular-nums">
                            +{item.value.toFixed(3)}
                          </span>
                        </div>
                        <div className="h-1.5 w-full rounded-full bg-muted overflow-hidden">
                          <div
                            style={{ width: item.width }}
                            className="h-full rounded-full bg-foreground"
                          />
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              </div>

              <div
                data-testid="hero-pulmonology-card"
                className="surface-card overflow-hidden"
              >
                <div className="flex items-center justify-between gap-2 px-5 py-3.5 border-b border-border bg-muted/30">
                  <div className="flex items-center gap-2 text-xs font-mono text-foreground min-w-0">
                    <span className="h-2 w-2 shrink-0 rounded-full bg-foreground" />
                    <span className="truncate">
                      Pulmonology · {pulmModelType} · {pulmModelVersion}
                    </span>
                  </div>
                  <span className="inline-flex shrink-0 items-center gap-1.5 rounded-md border border-border bg-background px-2 py-0.5 text-[10px] font-mono text-muted-foreground">
                    <ShieldCheck size={11} className="text-foreground" />
                    Physician Review Required
                  </span>
                </div>

                {/* Hairline-divided verified Pulmonology model metrics */}
                <div className="grid grid-cols-3 divide-x divide-border border-b border-border">
                  <div className="p-4 sm:p-5">
                    <p className="font-display text-xl sm:text-2xl font-semibold text-foreground tabular-nums">
                      {pulmMacroAuroc}
                    </p>
                    <p className="mt-1 text-[11px] font-mono text-muted-foreground">
                      Macro AUROC
                    </p>
                  </div>
                  <div className="p-4 sm:p-5">
                    <p className="font-display text-xl sm:text-2xl font-semibold text-foreground tabular-nums">
                      {pulmMicroAuroc}
                    </p>
                    <p className="mt-1 text-[11px] font-mono text-muted-foreground">
                      Micro AUROC
                    </p>
                  </div>
                  <div className="p-4 sm:p-5">
                    <p className="font-display text-xl sm:text-2xl font-semibold text-foreground tabular-nums">
                      {pulmFindingCount}
                    </p>
                    <p className="mt-1 text-[11px] font-mono text-muted-foreground truncate">
                      Thoracic findings
                    </p>
                  </div>
                </div>

                {/* Sample CXR Attribution Preview */}
                <div className="p-5 space-y-3.5">
                  <div className="flex items-center justify-between text-[10px] font-mono uppercase tracking-wider text-muted-foreground">
                    <span>Sample Chest X-Ray · Grad-CAM & LIME</span>
                    <span>calibrated score</span>
                  </div>
                  <div className="space-y-3">
                    {SAMPLE_PULMONOLOGY_PREVIEW.map((item) => (
                      <div key={item.label} className="space-y-1">
                        <div className="flex items-center justify-between text-xs">
                          <span className="text-foreground font-medium">{item.label}</span>
                          <span className="font-mono text-muted-foreground tabular-nums">
                            {item.value.toFixed(3)}
                          </span>
                        </div>
                        <div className="h-1.5 w-full rounded-full bg-muted overflow-hidden">
                          <div
                            style={{ width: item.width }}
                            className="h-full rounded-full bg-foreground"
                          />
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              </div>
            </motion.div>
          </div>
        </section>

        {/* 4-Department Hairline Grid */}
        <section id="specialties" className="scroll-mt-16 border-b border-border">
          <div className="mx-auto max-w-7xl px-4 sm:px-8 py-14 sm:py-16 space-y-8">
            <div className="flex flex-col md:flex-row md:items-end justify-between gap-4">
              <div>
                <p className="text-[11px] font-mono uppercase tracking-wider text-muted-foreground">
                  Clinical Specialties
                </p>
                <h2 className="mt-1 font-display text-2xl sm:text-3xl font-semibold text-foreground">
                  Multi-Specialty Diagnostic Modules
                </h2>
              </div>
              <p className="max-w-md text-xs sm:text-sm text-muted-foreground leading-relaxed">
                Modular pipelines sharing one <code className="font-mono text-foreground">SpecialtyModule</code>{" "}
                contract — validated input schema, inference, and transparent attribution.
              </p>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-px bg-border border border-border rounded-xl overflow-hidden">
              {specialties.map((spec) => {
                const meta = getSpecialtyMeta(spec.name);
                const isActive = spec.status === "active";
                const cardBody = (
                  <div className="bg-card p-6 h-full flex flex-col justify-between gap-6 transition-colors hover:bg-muted/30">
                    <div className="flex items-center justify-between gap-2">
                      <div
                        className={`flex h-9 w-9 items-center justify-center rounded-lg border ${meta.badgeBgClass} ${meta.badgeTextClass}`}
                      >
                        <SpecialtyIcon name={meta.iconName} size={17} />
                      </div>
                      {isActive && spec.demo_enabled && spec.name !== "pulmonology" ? (
                        <span className="inline-flex items-center gap-1.5 rounded-full border border-amber-500/30 bg-amber-500/10 px-2.5 py-0.5 text-[10px] font-mono font-semibold text-amber-700 dark:text-amber-300">
                          <span className="h-1.5 w-1.5 rounded-full bg-amber-500" />
                          Research Demo
                        </span>
                      ) : isActive ? (
                        <span className="inline-flex items-center gap-1.5 rounded-full border border-emerald-500/25 bg-emerald-500/10 px-2.5 py-0.5 text-[10px] font-mono font-semibold text-emerald-600 dark:text-emerald-400">
                          <span className="h-1.5 w-1.5 rounded-full bg-emerald-500" />
                          Active
                        </span>
                      ) : (
                        <span className="inline-flex items-center gap-1 rounded-full border border-border bg-background px-2.5 py-0.5 text-[10px] font-mono text-muted-foreground">
                          <Lock size={9} />
                          Planned
                        </span>
                      )}
                    </div>

                    <div>
                      <h3 className="font-display text-base font-semibold text-foreground">
                        {spec.display_name ?? meta.label}
                      </h3>
                      <p className="mt-1.5 text-xs leading-relaxed text-muted-foreground">
                        {spec.description ?? meta.description}
                      </p>
                    </div>

                    <div className="pt-3 border-t border-border flex items-center justify-between text-[11px] font-mono text-muted-foreground">
                      <span>{spec.modality ?? meta.modality}</span>
                      {isActive && (
                        <span className="inline-flex items-center gap-1 text-foreground">
                          Open <ArrowRight size={11} />
                        </span>
                      )}
                    </div>
                  </div>
                );

                return isActive ? (
                  <Link key={spec.name} to={`/predict/${spec.name}`} className="block">
                    {cardBody}
                  </Link>
                ) : (
                  <div key={spec.name}>{cardBody}</div>
                );
              })}
            </div>
          </div>
        </section>

        {/* Active Models & Supported Conditions */}
        <section id="model-conditions" className="border-b border-border">
          <div className="mx-auto max-w-7xl px-4 sm:px-8 py-14 sm:py-16 space-y-6">
            <div className="flex flex-col md:flex-row md:items-end justify-between gap-4">
              <div>
                <p className="text-[11px] font-mono uppercase tracking-wider text-muted-foreground">
                  Model Provenance & Conditions
                </p>
                <h2 className="mt-1 font-display text-2xl sm:text-3xl font-semibold text-foreground">
                  Active Models, Conditions & Disclaimers
                </h2>
              </div>
              <Link
                to="/models"
                className="inline-flex items-center gap-1.5 text-xs font-medium text-foreground hover:underline"
              >
                Inspect Full Evaluation Plots <ArrowRight size={13} />
              </Link>
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
              {[
                { name: "cardiology", meta: cardioMeta },
                ...(pulmActive ? [{ name: "pulmonology", meta: pulmMeta }] : []),
              ].map(({ name, meta }) => {
                const uiMeta = getSpecialtyMeta(name);
                const specInfo = specialties.find((s) => s.name === name);
                const conditions =
                  meta?.supported_conditions && meta.supported_conditions.length > 0
                    ? meta.supported_conditions
                    : (specInfo?.research_labels ?? []).map((lbl) =>
                        lbl
                          .split("_")
                          .map((w) => w.charAt(0).toUpperCase() + w.slice(1))
                          .join(" ")
                      );
                const isResearchList =
                  (!meta?.supported_conditions || meta.supported_conditions.length === 0) &&
                  conditions.length > 0;
                return (
                  <div key={name} className="surface-card p-6 space-y-4">
                    <div className="flex items-start justify-between gap-3 pb-3 border-b border-border">
                      <div className="flex items-center gap-2.5">
                        <div
                          className={`flex h-9 w-9 items-center justify-center rounded-lg border ${uiMeta.badgeBgClass} ${uiMeta.badgeTextClass}`}
                        >
                          <SpecialtyIcon name={uiMeta.iconName} size={16} />
                        </div>
                        <div>
                          <h3 className="font-display text-base font-semibold text-foreground">
                            {uiMeta.label}
                          </h3>
                          <p className="text-[11px] font-mono text-muted-foreground">
                            {meta ? `${meta.model_type} · v${meta.model_version}` : uiMeta.modality}
                          </p>
                        </div>
                      </div>
                      {meta && (
                        <span className="rounded border border-border bg-background px-2 py-0.5 text-[10px] font-mono uppercase text-muted-foreground">
                          XAI: {meta.xai_method}
                        </span>
                      )}
                    </div>

                    {meta && (
                      <>
                        <div className="space-y-1.5">
                          <p className="text-[10px] font-mono uppercase tracking-wider text-muted-foreground">
                            {isResearchList
                              ? `Evaluated Conditions (${conditions.length})`
                              : `Supported Conditions (${conditions.length})`}
                          </p>
                          <div className="flex flex-wrap gap-1.5">
                            {conditions.map((c) => (
                              <span
                                key={c}
                                className="rounded border border-border bg-background px-2 py-0.5 text-[11px] text-foreground"
                              >
                                {c}
                              </span>
                            ))}
                          </div>
                        </div>

                        {meta.known_limitations.length > 0 && (
                          <p className="text-[11px] text-muted-foreground leading-relaxed pt-2 border-t border-border">
                            {meta.known_limitations[0]}
                          </p>
                        )}
                      </>
                    )}
                  </div>
                );
              })}
            </div>
          </div>
        </section>

        {/* 3-Step Clinical Pipeline */}
        <section id="capabilities" className="scroll-mt-16">
          <div id="pipeline" className="mx-auto max-w-7xl px-4 sm:px-8 py-14 sm:py-16 space-y-8">
            <div className="flex flex-col md:flex-row md:items-end justify-between gap-4">
              <div>
                <p className="text-[11px] font-mono uppercase tracking-wider text-muted-foreground">
                  Workflow Governance
                </p>
                <h2 className="mt-1 font-display text-2xl sm:text-3xl font-semibold text-foreground">
                  3-Step Clinical Pipeline
                </h2>
              </div>
              <Link
                to="/dashboard"
                className="inline-flex items-center gap-1.5 text-xs font-medium text-foreground hover:underline"
              >
                Enter Clinical Overview <ArrowRight size={13} />
              </Link>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-3 gap-px bg-border border border-border rounded-xl overflow-hidden">
              {PIPELINE_STEPS.map(({ step, title, description, icon: Icon }) => (
                <div key={step} className="bg-card p-6 space-y-3">
                  <div className="flex items-center justify-between text-muted-foreground">
                    <span className="text-[11px] font-mono uppercase tracking-wider">{step}</span>
                    <Icon size={15} strokeWidth={1.75} />
                  </div>
                  <h3 className="font-display text-base font-semibold text-foreground">{title}</h3>
                  <p className="text-xs leading-relaxed text-muted-foreground">{description}</p>
                </div>
              ))}
            </div>

            <div className="surface-card p-5 flex flex-col sm:flex-row sm:items-center justify-between gap-4">
              <div className="flex items-start sm:items-center gap-3">
                <CheckCircle2 size={18} className="text-accent-500 shrink-0 mt-0.5 sm:mt-0" />
                <div>
                  <p className="text-sm font-medium text-foreground">
                    Ready to evaluate a clinical record?
                  </p>
                  <p className="text-xs text-muted-foreground">
                    Register a synthetic patient, run Cardiology assessment, inspect SHAP drivers,
                    and export a two-page PDF report.
                  </p>
                </div>
              </div>
              <div className="flex items-center gap-2.5 shrink-0">
                <Link to="/dashboard" className="btn-secondary">
                  View Dashboard
                </Link>
                <Link to="/predict/cardiology" className="btn-primary">
                  Start Assessment <ArrowRight size={13} />
                </Link>
              </div>
            </div>
          </div>
        </section>
      </main>

      {/* Modest Safety Disclaimer Footer */}
      <footer className="border-t border-border bg-card">
        <div className="mx-auto max-w-7xl px-4 sm:px-8 py-6 flex flex-col sm:flex-row items-start sm:items-center justify-between gap-4 text-xs text-muted-foreground">
          <p>
            MediXAI Clinical Decision Support — Experimental foundation for physician review only;
            not a standalone diagnostic device.
          </p>
          <div className="flex flex-wrap items-center gap-5 font-medium">
            <Link to="/dashboard" className="hover:text-foreground transition-colors">
              Dashboard
            </Link>
            <Link to="/specialties" className="hover:text-foreground transition-colors">
              Specialties
            </Link>
            <Link to="/models" className="hover:text-foreground transition-colors">
              Models
            </Link>
            <Link to="/system" className="hover:text-foreground transition-colors">
              Architecture
            </Link>
          </div>
        </div>
      </footer>
    </div>
  );
}
