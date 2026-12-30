import { useEffect, useRef, useState } from "react";
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  FileUp,
  Info,
  Loader2,
  MinusCircle,
  ShieldAlert,
  Trash2,
} from "lucide-react";
import { EcgStripViewer } from "./EcgStripViewer";
import { ClinicalExplanationPanel } from "../explanation/ClinicalExplanationPanel";
import { buildCardiologyEcgRagRequest } from "../explanation/requestBuilders";
import { cn } from "../../lib/utils";
import { useSubmitFeedback } from "../../hooks/useApi";
import type { EcgMetadata, EcgPredictionData, Patient } from "../../api/types";

interface EcgAnalysisPanelProps {
  selectedPatient: Patient | null;
  ecgMetadata?: EcgMetadata;
  result: EcgPredictionData | null;
  isSubmitting: boolean;
  errorMessage?: string | null;
  onRunEcg: (params: {
    files: File[];
    explain: boolean;
    samplingRateHz?: number;
    amplitudeUnit?: "mv" | "uv" | "v";
    acquiredAt?: string;
  }) => Promise<void>;
  onClear: () => void;
}

const CANONICAL_CARDIO14 = [
  "NORM",
  "MI",
  "STTC",
  "CD",
  "HYP",
  "AFIB",
  "STACH",
  "SBRAD",
  "LAFB",
  "1AVB",
  "CRBBB",
  "CLBBB",
  "LVH",
  "PVC",
];

function formatLocalDateTimeInput(date: Date = new Date()): string {
  const pad = (n: number) => String(n).padStart(2, "0");
  return `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())}T${pad(
    date.getHours()
  )}:${pad(date.getMinutes())}`;
}

export function EcgAnalysisPanel({
  selectedPatient,
  ecgMetadata,
  result,
  isSubmitting,
  errorMessage,
  onRunEcg,
  onClear,
}: EcgAnalysisPanelProps) {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [files, setFiles] = useState<File[]>([]);
  const [csvSampleRate, setCsvSampleRate] = useState("");
  const [csvUnit, setCsvUnit] = useState<"mv" | "uv" | "v" | "">("");
  const [acquiredAt, setAcquiredAt] = useState<string>(() => formatLocalDateTimeInput());
  const [explain, setExplain] = useState(true);
  const [localError, setLocalError] = useState<string | null>(null);

  // Auto-assign real-time local evaluation timestamp whenever a patient is selected/changed.
  useEffect(() => {
    setAcquiredAt(formatLocalDateTimeInput());
  }, [selectedPatient?.patient_id]);

  // Multi-label clinician feedback state (only for persisted patient-linked ECG assessments)
  const submitFeedback = useSubmitFeedback();
  const [fbDecision, setFbDecision] = useState<"accept" | "reject" | "correct" | "">("");
  const [checkedLabels, setCheckedLabels] = useState<string[]>([]);
  const [fbComments, setFbComments] = useState("");

  const hasCsv = files.some((f) => f.name.toLowerCase().endsWith(".csv"));
  const hasHea = files.some((f) => f.name.toLowerCase().endsWith(".hea"));
  const hasDat = files.some((f) => f.name.toLowerCase().endsWith(".dat"));

  const handleFilesSelected = (incoming: FileList | null) => {
    if (!incoming || incoming.length === 0) return;
    setLocalError(null);
    const list = Array.from(incoming).slice(0, 2);
    setFiles(list);
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setLocalError(null);
    if (files.length === 0) {
      setLocalError("Upload a WFDB pair (.hea + .dat) or a single 12-lead .csv file.");
      return;
    }
    const exts = files.map((f) => f.name.toLowerCase().split(".").pop() ?? "");
    if (exts.some((ext) => ["pdf", "png", "jpg", "jpeg", "webp"].includes(ext))) {
      setLocalError(
        "Image/PDF ECG waveform digitization is not supported. Upload digital .hea/.dat or .csv files, or use the Clinical Parameters tab for printed report text."
      );
      return;
    }
    if (hasCsv) {
      const fsNum = Number(csvSampleRate);
      if (!csvSampleRate.trim() || !Number.isFinite(fsNum) || fsNum < 100 || fsNum > 2000) {
        setLocalError("CSV uploads require an explicit sampling rate between 100 and 2000 Hz.");
        return;
      }
      if (!csvUnit) {
        setLocalError("CSV uploads require an explicit amplitude unit (mV, µV, or V).");
        return;
      }
      await onRunEcg({
        files,
        explain,
        samplingRateHz: fsNum,
        amplitudeUnit: csvUnit,
        acquiredAt: acquiredAt ? new Date(acquiredAt).toISOString() : new Date().toISOString(),
      });
      return;
    }

    if (!(files.length === 2 && hasHea && hasDat)) {
      setLocalError("WFDB uploads require BOTH the .hea header file and matching .dat signal file.");
      return;
    }
    await onRunEcg({
      files,
      explain,
      acquiredAt: acquiredAt ? new Date(acquiredAt).toISOString() : new Date().toISOString(),
    });
  };

  const handleFeedbackSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!result?.assessment_id || !fbDecision) return;
    if (fbDecision === "correct" && checkedLabels.length === 0) return;

    await submitFeedback.mutateAsync({
      assessmentId: result.assessment_id,
      body: {
        decision: fbDecision,
        corrected_diagnosis:
          fbDecision === "correct" ? checkedLabels.sort().join(",") : undefined,
        comments: fbComments.trim() || undefined,
      },
    });
  };

  const toggleLabel = (lid: string) => {
    setCheckedLabels((prev) =>
      prev.includes(lid) ? prev.filter((x) => x !== lid) : [...prev, lid]
    );
  };

  return (
    <div className="space-y-5">
      {/* Persistent Research-Only Notice */}
      <div className="rounded-lg border border-amber-500/35 bg-amber-500/10 px-4 py-3 flex items-start gap-2.5 text-xs text-amber-800 dark:text-amber-200">
        <ShieldAlert size={15} className="shrink-0 mt-0.5 text-amber-600 dark:text-amber-400" />
        <div className="space-y-0.5">
          <p className="font-semibold">
            RESEARCH ONLY — 12-Lead Digital ECG Screening (Not Clinically Validated)
          </p>
          <p className="text-[11px] opacity-90 leading-relaxed">
            Trained on PTB-XL v1.0.3 (Germany, 1989–1996). Performance on modern hospital ECG
            devices is unknown. Waveforms are processed ephemerally in local memory and are never
            written to disk or sent over the network.
          </p>
        </div>
      </div>

      {/* Upload Form */}
      <form onSubmit={handleSubmit} className="surface-card p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2 pb-3 border-b border-border">
          <div className="flex items-center gap-2">
            <Activity size={15} className="text-accent-500" />
            <div>
              <h2 className="text-xs font-semibold uppercase tracking-wider text-foreground">
                Digital 12-Lead ECG Upload
              </h2>
              <p className="text-[11px] text-muted-foreground">
                WFDB pair (.hea + .dat) or strict 12-lead .csv (≥10s, 100–2000 Hz)
              </p>
            </div>
          </div>
          {ecgMetadata && (
            <span className="text-[10px] font-mono text-muted-foreground">
              v{ecgMetadata.model_version} · CPU · {ecgMetadata.ordered_labels.length} labels
            </span>
          )}
        </div>

        <div
          onDragOver={(e) => e.preventDefault()}
          onDrop={(e) => {
            e.preventDefault();
            handleFilesSelected(e.dataTransfer.files);
          }}
          className="rounded-lg border border-dashed border-border bg-background p-5 text-center space-y-2"
        >
          <FileUp size={20} className="mx-auto text-muted-foreground" />
          <p className="text-xs text-foreground font-medium">
            Drop a WFDB pair (<code>.hea</code> + <code>.dat</code>) or one <code>.csv</code> file
          </p>
          <p className="text-[11px] text-muted-foreground">
            Digital waveforms only. Scanned PDFs/images are rejected here — upload printed ECG
            reports in the <strong>Clinical Parameters</strong> tab instead.
          </p>
          <input
            ref={fileInputRef}
            type="file"
            multiple
            accept=".hea,.dat,.csv"
            className="hidden"
            onChange={(e) => handleFilesSelected(e.target.files)}
          />
          <div className="pt-1">
            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              className="btn-secondary text-xs py-1.5 px-3"
            >
              Choose ECG File(s)
            </button>
          </div>
        </div>

        {files.length > 0 && (
          <div className="flex flex-wrap items-center justify-between gap-2 rounded-md border border-border bg-muted/30 px-3 py-2 text-xs">
            <div className="flex flex-wrap items-center gap-2 font-mono text-[11px]">
              {files.map((f) => (
                <span
                  key={f.name}
                  className="rounded border border-border bg-background px-2 py-0.5 text-foreground"
                >
                  {f.name} ({(f.size / 1024).toFixed(1)} KB)
                </span>
              ))}
            </div>
            <button
              type="button"
              onClick={() => {
                setFiles([]);
                setLocalError(null);
                onClear();
              }}
              className="inline-flex items-center gap-1 text-[11px] text-muted-foreground hover:text-foreground"
            >
              <Trash2 size={12} /> Clear
            </button>
          </div>
        )}

        {/* Explicit CSV metadata inputs — never guessed */}
        {hasCsv && (
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 rounded-lg border border-border bg-background p-3.5">
            <div className="space-y-1">
              <label
                htmlFor="ecg-csv-fs"
                className="block text-[11px] font-medium text-foreground"
              >
                Sampling Rate (Hz) *
              </label>
              <input
                id="ecg-csv-fs"
                type="number"
                min={100}
                max={2000}
                step="any"
                value={csvSampleRate}
                onChange={(e) => setCsvSampleRate(e.target.value)}
                placeholder="e.g., 100 or 500"
                required
                className="clinical-input text-xs"
              />
            </div>
            <div className="space-y-1">
              <label
                htmlFor="ecg-csv-unit"
                className="block text-[11px] font-medium text-foreground"
              >
                Amplitude Unit *
              </label>
              <select
                id="ecg-csv-unit"
                value={csvUnit}
                onChange={(e) => setCsvUnit(e.target.value as "mv" | "uv" | "v" | "")}
                required
                className="clinical-input text-xs"
              >
                <option value="">Select explicit unit…</option>
                <option value="mv">Millivolts (mV)</option>
                <option value="uv">Microvolts (µV)</option>
                <option value="v">Volts (V)</option>
              </select>
            </div>
          </div>
        )}

        <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 items-end">
          <div className="space-y-1">
            <div className="flex items-center justify-between gap-2">
              <label
                htmlFor="ecg-acquired-at"
                className="block text-[11px] font-medium text-muted-foreground"
              >
                ECG Acquisition Time (auto-set to test time)
              </label>
              <button
                type="button"
                onClick={() => setAcquiredAt(formatLocalDateTimeInput())}
                className="text-[10px] font-mono text-foreground underline-offset-2 hover:underline"
              >
                Use now
              </button>
            </div>
            <input
              id="ecg-acquired-at"
              type="datetime-local"
              value={acquiredAt}
              onChange={(e) => setAcquiredAt(e.target.value)}
              className="clinical-input text-xs"
            />
          </div>

          <label className="inline-flex items-center gap-2 text-xs text-foreground pb-2 cursor-pointer">
            <input
              type="checkbox"
              checked={explain}
              onChange={(e) => setExplain(e.target.checked)}
              className="rounded border-border"
            />
            <span>Compute Integrated Gradients attribution overlay (~200 ms CPU)</span>
          </label>
        </div>

        {selectedPatient && (
          <div className="flex flex-wrap items-center justify-between gap-2 rounded-md border border-border bg-muted/20 px-3 py-2 text-[11px] font-mono text-muted-foreground">
            <span>
              Patient: <span className="text-foreground font-semibold">{selectedPatient.name}</span>{" "}
              ({selectedPatient.patient_code})
            </span>
            <span>
              DOB:{" "}
              <span className="text-foreground">
                {selectedPatient.date_of_birth
                  ? selectedPatient.date_of_birth.slice(0, 10)
                  : "Not recorded"}
              </span>
              {selectedPatient.gender ? ` · ${selectedPatient.gender}` : ""}
            </span>
          </div>
        )}

        {(localError || errorMessage) && (
          <div className="rounded-md border border-red-500/35 bg-red-500/10 px-3 py-2 text-xs text-red-700 dark:text-red-300">
            {localError || errorMessage}
          </div>
        )}

        <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
          <span className="text-[11px] text-muted-foreground">
            {selectedPatient
              ? `Structured scores only will be linked to ${selectedPatient.name} (${selectedPatient.patient_code}).`
              : "No patient selected — runs in ephemeral preview mode."}
          </span>
          <button type="submit" disabled={isSubmitting} className="btn-primary text-xs">
            {isSubmitting ? (
              <>
                <Loader2 size={14} className="animate-spin" />
                Analyzing 12-Lead ECG...
              </>
            ) : (
              <>
                <Activity size={14} />
                Analyze 12-Lead ECG
              </>
            )}
          </button>
        </div>
      </form>

      {/* Results View */}
      {result && (
        <div className="space-y-5" data-testid="ecg-results-panel">
          {/* Operational Summary Strip */}
          <div className="surface-card px-4 py-3 flex flex-wrap items-center justify-between gap-2 text-xs">
            <div className="flex flex-wrap items-center gap-2">
              <span className="inline-flex items-center gap-1.5 rounded-full border border-amber-500/35 bg-amber-500/10 px-2.5 py-0.5 text-[10px] font-mono font-semibold uppercase text-amber-700 dark:text-amber-300">
                <ShieldAlert size={11} /> research_only
              </span>
              <span className="font-mono text-muted-foreground">
                {result.source_format.toUpperCase()} · {result.sampling_rate_hz_input} Hz →{" "}
                {result.sampling_rate_hz_model} Hz · {result.duration_s.toFixed(1)}s
              </span>
              <span className="font-mono text-muted-foreground">
                {result.processing_time_ms.toFixed(0)} ms ({result.device})
              </span>
            </div>
          </div>

          {result.quality_warnings.length > 0 && (
            <div className="rounded-md border border-amber-500/30 bg-amber-500/10 px-3.5 py-2.5 text-xs text-amber-800 dark:text-amber-200 space-y-1">
              {result.quality_warnings.map((w, i) => (
                <p key={i} className="flex items-start gap-2">
                  <AlertTriangle size={13} className="shrink-0 mt-0.5" />
                  <span>{w}</span>
                </p>
              ))}
            </div>
          )}

          {/* Interactive 12-Lead Strip */}
          <EcgStripViewer
            leadNames={result.lead_names}
            waveformMv={result.display_waveform_mv}
            sampleRateHz={result.sampling_rate_hz_model}
            explanation={result.explanation}
          />

          {/* Per-Finding Scores with Non-Color-Only Threshold Flags */}
          <div className="surface-card overflow-hidden">
            <div className="px-5 py-3.5 border-b border-border flex flex-wrap items-center justify-between gap-2">
              <div>
                <h3 className="text-xs font-mono font-semibold uppercase tracking-wider text-foreground">
                  14-Label Calibrated Findings ({result.calibration_method})
                </h3>
                <p className="text-[11px] text-muted-foreground">
                  Pending cardiologist review
                </p>
              </div>
              <span className="font-mono text-[11px] text-foreground">
                Flagged: {result.flagged_labels.length} / {result.findings.length}
              </span>
            </div>

            <div className="divide-y divide-border">
              {result.ranked_findings.map((f) => {
                const pct = Math.max(0, Math.min(100, f.score * 100));
                const thrPct = Math.max(0, Math.min(100, f.threshold * 100));
                const isNorm = f.label_id === "NORM";
                return (
                  <div key={f.label_id} className="px-5 py-3 space-y-1.5">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="flex items-center gap-2 min-w-0">
                        <span className="font-mono text-xs font-semibold text-foreground w-14 shrink-0">
                          {f.label_id}
                        </span>
                        <span className="text-xs text-foreground truncate">{f.display_name}</span>
                        <span className="rounded border border-border bg-muted px-1.5 py-0.5 text-[9px] font-mono uppercase text-muted-foreground">
                          {f.category}
                        </span>
                      </div>

                      <div className="flex items-center gap-2.5 shrink-0">
                        {/* Non-color-only badge (icon + explicit text + threshold value) */}
                        {f.flagged ? (
                          <span
                            className={cn(
                              "inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-[10px] font-mono font-semibold",
                              isNorm
                                ? "border-emerald-500/40 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300"
                                : "border-red-500/40 bg-red-500/10 text-red-700 dark:text-red-300"
                            )}
                          >
                            {isNorm ? <CheckCircle2 size={11} /> : <AlertTriangle size={11} />}
                            {isNorm ? "FLAGGED (NORM)" : `FLAGGED ≥ ${f.threshold.toFixed(2)}`}
                          </span>
                        ) : (
                          <span className="inline-flex items-center gap-1 rounded-full border border-border bg-background px-2 py-0.5 text-[10px] font-mono text-muted-foreground">
                            <MinusCircle size={11} />
                            Below {f.threshold.toFixed(2)}
                          </span>
                        )}
                        <span className="font-mono text-xs font-semibold text-foreground tabular-nums w-12 text-right">
                          {pct.toFixed(1)}%
                        </span>
                      </div>
                    </div>

                    {/* Score Bar with Frozen Threshold Tick Marker */}
                    <div className="relative h-2 rounded-full bg-muted overflow-visible">
                      <div
                        style={{ width: `${pct}%` }}
                        className={cn(
                          "h-full rounded-full transition-all",
                          f.flagged
                            ? isNorm
                              ? "bg-emerald-500"
                              : "bg-red-500"
                            : "bg-zinc-400 dark:bg-zinc-600"
                        )}
                      />
                      <div
                        title={`Frozen threshold: ${f.threshold.toFixed(2)}`}
                        style={{ left: `${thrPct}%` }}
                        className="absolute top-[-2px] bottom-[-2px] w-[2px] bg-foreground/80"
                      />
                    </div>
                  </div>
                );
              })}
            </div>
          </div>

          {/* Per-Lead IG Importance Breakdown */}
          {result.explanation && (
            <div className="surface-card p-5 space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h4 className="text-xs font-mono uppercase tracking-wider text-foreground">
                  Integrated Gradients Lead Sensitivity ({result.explanation.label_id})
                </h4>
                <span className="text-[10px] font-mono text-muted-foreground">
                  Share of |IG| energy
                </span>
              </div>
              <div className="grid grid-cols-3 sm:grid-cols-6 gap-2">
                {Object.entries(result.explanation.per_lead_importance).map(([lead, share]) => (
                  <div
                    key={lead}
                    className="rounded border border-border bg-background px-2.5 py-2 text-center"
                  >
                    <p className="text-[10px] font-mono text-muted-foreground">{lead}</p>
                    <p className="font-mono text-xs font-semibold text-foreground tabular-nums">
                      {(share * 100).toFixed(1)}%
                    </p>
                  </div>
                ))}
              </div>
              <p className="flex items-start gap-2 text-[11px] text-muted-foreground leading-relaxed">
                <Info size={13} className="shrink-0 mt-0.5" />
                <span>{result.explanation.disclaimer}</span>
              </p>
            </div>
          )}

          {/* Multi-Label Clinician Feedback (when persisted with patient_id) */}
          <ClinicalExplanationPanel
            request={buildCardiologyEcgRagRequest(result)}
            resetKey={
              result.assessment_id ??
              `${result.artifact_hash_sha256}-${result.flagged_labels.join(",")}-${result.processing_time_ms}`
            }
          />

          {result.assessment_id && (
            <form onSubmit={handleFeedbackSubmit} className="surface-card p-5 space-y-3">
              <div className="flex items-center justify-between border-b border-border pb-2.5">
                <span className="text-xs font-mono font-semibold uppercase tracking-wider text-foreground">
                  Multi-Label ECG Clinician Feedback
                </span>
                <span className="text-[10px] font-mono text-muted-foreground">
                  review_status: pending
                </span>
              </div>

              {submitFeedback.isSuccess ? (
                <div className="rounded-md border border-emerald-500/30 bg-emerald-500/10 px-3 py-2 text-xs text-emerald-700 dark:text-emerald-300">
                  ECG clinician feedback recorded (pending verification).
                </div>
              ) : (
                <>
                  <div className="grid grid-cols-3 gap-2">
                    {(["accept", "reject", "correct"] as const).map((opt) => (
                      <button
                        key={opt}
                        type="button"
                        onClick={() => setFbDecision(opt)}
                        className={cn(
                          "rounded-md border py-1.5 text-xs font-medium capitalize transition-colors",
                          fbDecision === opt
                            ? "border-foreground bg-foreground text-background"
                            : "border-border bg-background text-muted-foreground hover:text-foreground"
                        )}
                      >
                        {opt}
                      </button>
                    ))}
                  </div>

                  {fbDecision === "correct" && (
                    <div className="space-y-2">
                      <p className="text-[11px] text-muted-foreground">
                        Select canonical ECG label(s) present:
                      </p>
                      <div className="flex flex-wrap gap-1.5">
                        {CANONICAL_CARDIO14.map((lid) => {
                          const active = checkedLabels.includes(lid);
                          return (
                            <button
                              key={lid}
                              type="button"
                              onClick={() => toggleLabel(lid)}
                              className={cn(
                                "rounded border px-2 py-1 text-[11px] font-mono transition-colors",
                                active
                                  ? "border-foreground bg-foreground text-background"
                                  : "border-border bg-background text-muted-foreground hover:text-foreground"
                              )}
                            >
                              {lid}
                            </button>
                          );
                        })}
                      </div>
                    </div>
                  )}

                  <textarea
                    value={fbComments}
                    onChange={(e) => setFbComments(e.target.value)}
                    rows={2}
                    placeholder="Optional clinical rationale (no patient PII)..."
                    className="clinical-input text-xs resize-none"
                  />

                  <button
                    type="submit"
                    disabled={
                      !fbDecision ||
                      (fbDecision === "correct" && checkedLabels.length === 0) ||
                      submitFeedback.isPending
                    }
                    className="btn-primary text-xs"
                  >
                    {submitFeedback.isPending ? "Saving..." : "Submit ECG Feedback"}
                  </button>
                </>
              )}
            </form>
          )}
        </div>
      )}
    </div>
  );
}
