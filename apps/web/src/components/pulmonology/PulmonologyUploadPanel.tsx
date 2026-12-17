import { useEffect, useRef, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  FileImage,
  FileWarning,
  Loader2,
  Sparkles,
  Trash2,
  Upload,
} from "lucide-react";

export interface PreloadedPulmonologyIntakeFile {
  reportId: string;
  file: File;
  symptoms?: Record<string, string>;
}

interface PulmonologyUploadPanelProps {
  mode?: "doctor" | "intake";
  modelVersion?: string | null;
  labelCount?: number;
  releaseNote?: string | null;
  isSubmitting: boolean;
  serverError?: string | null;
  onSubmitFile: (file: File, symptoms?: Record<string, string>) => Promise<void> | void;
  onSaveToIntake?: (file: File, symptoms: Record<string, string>) => Promise<void> | void;
  isSavingIntake?: boolean;
  intakeSuccessMessage?: string | null;
  preloadedIntake?: PreloadedPulmonologyIntakeFile | null;
  onClearAll: () => void;
}

function formatVersionLabel(version: string): string {
  return /^\d/.test(version) ? `v${version}` : version;
}

const ACCEPTED_EXTENSIONS = ".jpg,.jpeg,.png";
const ALLOWED_EXT_SET = new Set(["jpg", "jpeg", "png"]);
const MAX_FILE_BYTES = 25 * 1024 * 1024;
const SYMPTOMS = ["Cough", "Fever", "Shortness of breath", "Chest pain", "Sputum"] as const;
type Symptom = (typeof SYMPTOMS)[number];
type SymptomAnswer = "" | "present" | "absent";

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export function PulmonologyUploadPanel({
  mode = "doctor",
  modelVersion: _modelVersion,
  labelCount: _labelCount = 14,
  releaseNote: _releaseNote,
  isSubmitting,
  serverError,
  onSubmitFile,
  onSaveToIntake,
  isSavingIntake = false,
  intakeSuccessMessage,
  preloadedIntake = null,
  onClearAll,
}: PulmonologyUploadPanelProps) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [previewBroken, setPreviewBroken] = useState(false);
  const [clientError, setClientError] = useState<string | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [isFromIntake, setIsFromIntake] = useState(false);
  const [symptoms, setSymptoms] = useState<Partial<Record<Symptom, SymptomAnswer>>>({});
  const lastPreloadedIdRef = useRef<string | null>(null);

  useEffect(() => {
    if (!preloadedIntake) {
      if (lastPreloadedIdRef.current !== null) {
        lastPreloadedIdRef.current = null;
        setSelectedFile(null);
        setPreviewUrl(null);
        setPreviewBroken(false);
        setIsFromIntake(false);
        setSymptoms({});
      }
      return;
    }
    if (lastPreloadedIdRef.current === preloadedIntake.reportId) {
      return;
    }
    lastPreloadedIdRef.current = preloadedIntake.reportId;
    setSelectedFile(preloadedIntake.file);
    setPreviewBroken(false);
    setClientError(null);
    setIsFromIntake(true);
    setPreviewUrl(
      typeof URL.createObjectURL === "function"
        ? URL.createObjectURL(preloadedIntake.file)
        : null
    );
    const restored: Partial<Record<Symptom, SymptomAnswer>> = {};
    for (const sym of SYMPTOMS) {
      const val = preloadedIntake.symptoms?.[sym]?.toLowerCase();
      if (val === "present" || val === "absent") {
        restored[sym] = val;
      }
    }
    setSymptoms(restored);
  }, [preloadedIntake]);

  useEffect(() => {
    return () => {
      if (previewUrl && typeof URL.revokeObjectURL === "function") {
        URL.revokeObjectURL(previewUrl);
      }
    };
  }, [previewUrl]);

  const clearSelection = () => {
    setSymptoms({});
    setIsFromIntake(false);
    if (previewUrl && typeof URL.revokeObjectURL === "function") {
      URL.revokeObjectURL(previewUrl);
    }
    setSelectedFile(null);
    setPreviewUrl(null);
    setPreviewBroken(false);
    setClientError(null);
    if (inputRef.current) {
      inputRef.current.value = "";
    }
    onClearAll();
  };

  const collectSymptomsMap = (): Record<string, string> => {
    const out: Record<string, string> = {};
    for (const sym of SYMPTOMS) {
      const val = symptoms[sym];
      if (val === "present" || val === "absent") {
        out[sym] = val;
      }
    }
    return out;
  };

  const handleFilePicked = (files: FileList | null) => {
    if (!files || files.length === 0) return;
    const file = files[0];
    setSymptoms({});
    setIsFromIntake(false);
    setClientError(null);
    setPreviewBroken(false);

    if (file.size === 0) {
      if (previewUrl && typeof URL.revokeObjectURL === "function") {
        URL.revokeObjectURL(previewUrl);
      }
      setSelectedFile(null);
      setPreviewUrl(null);
      onClearAll();
      setClientError("Uploaded file is empty. Please choose a valid JPEG or PNG chest X-ray image.");
      return;
    }

    if (file.size > MAX_FILE_BYTES) {
      if (previewUrl && typeof URL.revokeObjectURL === "function") {
        URL.revokeObjectURL(previewUrl);
      }
      setSelectedFile(null);
      setPreviewUrl(null);
      onClearAll();
      setClientError("Selected image exceeds the 25 MB upload limit.");
      return;
    }

    const ext = file.name.split(".").pop()?.toLowerCase() ?? "";
    if (!ALLOWED_EXT_SET.has(ext)) {
      if (previewUrl && typeof URL.revokeObjectURL === "function") {
        URL.revokeObjectURL(previewUrl);
      }
      setSelectedFile(null);
      setPreviewUrl(null);
      onClearAll();
      setClientError(
        `Unsupported file format '.${ext || "unknown"}'. Upload a JPEG (.jpg, .jpeg) or PNG (.png) chest X-ray.`
      );
      return;
    }

    if (previewUrl && typeof URL.revokeObjectURL === "function") {
      URL.revokeObjectURL(previewUrl);
    }
    setSelectedFile(file);
    setPreviewUrl(typeof URL.createObjectURL === "function" ? URL.createObjectURL(file) : null);
    onClearAll();
  };

  const handleRunClick = async () => {
    if (!selectedFile || isSubmitting) return;
    setClientError(null);
    await onSubmitFile(selectedFile, collectSymptomsMap());
  };

  const handleSaveIntakeClick = async () => {
    if (!selectedFile || !onSaveToIntake || isSavingIntake) return;
    setClientError(null);
    await onSaveToIntake(selectedFile, collectSymptomsMap());
    if (mode === "intake") {
      clearSelection();
    }
  };

  const visibleError = clientError ?? serverError ?? null;

  return (
    <div className="space-y-4">
      {/* Upload Surface */}
      <div className="surface-card p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2 pb-3.5 border-b border-border">
          <div>
            <h2 className="text-xs font-semibold uppercase tracking-wider text-foreground">
              Chest X-Ray Upload
            </h2>
            <p className="mt-0.5 text-[11px] text-muted-foreground">
              {mode === "intake"
                ? "Accepts JPEG (.jpg, .jpeg) or PNG (.png) up to 25 MB. Strips EXIF metadata and attaches to patient intake without running AI assessment."
                : "Accepts JPEG (.jpg, .jpeg) or PNG (.png). Uploaded images are never saved to patient records or logs."}
            </p>
          </div>
          <span className="rounded border border-border bg-background px-2 py-0.5 text-[10px] font-mono text-muted-foreground">
            {mode === "intake" ? "JPEG · PNG · INTAKE" : "JPEG · PNG · CPU"}
          </span>
        </div>

        <div
          role="button"
          tabIndex={0}
          aria-label="Upload chest X-ray dropzone"
          onClick={() => inputRef.current?.click()}
          onKeyDown={(e) => {
            if (e.key === "Enter" || e.key === " ") {
              e.preventDefault();
              inputRef.current?.click();
            }
          }}
          onDragOver={(e) => {
            e.preventDefault();
            setIsDragging(true);
          }}
          onDragLeave={() => setIsDragging(false)}
          onDrop={(e) => {
            e.preventDefault();
            setIsDragging(false);
            handleFilePicked(e.dataTransfer.files);
          }}
          className={`flex flex-col items-center justify-center gap-2 rounded-lg border border-dashed px-4 py-6 text-center cursor-pointer transition-colors ${
            isDragging
              ? "border-accent-500 bg-accent-500/5"
              : "border-border bg-background hover:border-zinc-500"
          }`}
        >
          <Upload size={20} className="text-muted-foreground" />
          <div className="space-y-1">
            <p className="text-xs font-medium text-foreground">
              Drop a chest X-ray image here, or{" "}
              <span className="underline underline-offset-2">browse file</span>
            </p>
            <p className="text-[11px] text-muted-foreground">
              Use the original frontal X-ray export in JPEG or PNG (up to 25 MB). Include both lungs and avoid screenshots or crops.
            </p>
          </div>
          <input
            ref={inputRef}
            type="file"
            accept={ACCEPTED_EXTENSIONS}
            onChange={(e) => handleFilePicked(e.target.files)}
            className="sr-only"
            data-testid="pulmonology-file-input"
          />
        </div>

        {intakeSuccessMessage && (
          <div
            role="status"
            className="flex items-start gap-2 rounded-lg border border-emerald-500/40 bg-emerald-950/25 px-3.5 py-2.5 text-xs text-emerald-200"
          >
            <CheckCircle2 size={15} className="mt-0.5 shrink-0 text-emerald-400" />
            <span>{intakeSuccessMessage}</span>
          </div>
        )}

        {visibleError && (
          <div
            role="alert"
            className="flex items-start gap-2.5 rounded-lg border border-red-500/40 bg-red-500/10 px-3.5 py-2.5 text-xs text-red-700 dark:text-red-300"
          >
            <FileWarning size={15} className="mt-0.5 shrink-0 text-red-500" />
            <span>{visibleError}</span>
          </div>
        )}

        {selectedFile && (
          <div className="rounded-lg border border-border bg-background p-4 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2 min-w-0">
                <FileImage size={15} className="shrink-0 text-blue-500" />
                <span className="truncate text-xs font-medium text-foreground">
                  {selectedFile.name}
                </span>
                <span className="shrink-0 font-mono text-[11px] text-muted-foreground">
                  {formatBytes(selectedFile.size)}
                </span>
                {isFromIntake && (
                  <span className="rounded border border-emerald-500/35 bg-emerald-950/30 px-1.5 py-0.5 text-[10px] font-mono text-emerald-300">
                    Loaded from Intake
                  </span>
                )}
              </div>
              <button
                type="button"
                onClick={clearSelection}
                className="inline-flex items-center gap-1 rounded px-2 py-1 text-[11px] font-medium text-muted-foreground hover:bg-muted hover:text-foreground transition-colors"
              >
                <Trash2 size={12} /> Clear
              </button>
            </div>

            {previewUrl ? (
              !previewBroken ? (
                <div className="overflow-hidden rounded-md border border-border bg-black/90 flex items-center justify-center max-h-72">
                  <img
                    src={previewUrl}
                    alt="Selected chest radiograph preview"
                    className="max-h-72 w-auto object-contain"
                    onError={() => setPreviewBroken(true)}
                  />
                </div>
              ) : (
                <div className="flex items-center gap-2 rounded-md border border-amber-500/30 bg-amber-500/5 px-3 py-2.5 text-xs text-amber-700 dark:text-amber-300">
                  <AlertTriangle size={14} className="shrink-0" />
                  <span>
                    Local browser preview could not render this image. You can submit it to verify backend validation or pick another file.
                  </span>
                </div>
              )
            ) : null}

            <fieldset className="rounded-md border border-border p-3 space-y-2">
              <legend className="px-1 text-sm font-medium">Reported symptoms (optional)</legend>
              <p className="text-xs text-muted-foreground">
                These answers stay in this workspace while the image is selected. Scores are computed from the X-ray.
              </p>
              <div className="grid gap-2 sm:grid-cols-2">
                {SYMPTOMS.map((symptom) => (
                  <label key={symptom} className="flex items-center justify-between gap-2 text-xs">
                    {symptom}
                    <select
                      className="rounded border border-border bg-background px-2 py-1"
                      value={symptoms[symptom] ?? ""}
                      onChange={(event) => {
                        const answer = event.currentTarget.value as SymptomAnswer;
                        setSymptoms((previous) => ({ ...previous, [symptom]: answer }));
                      }}
                    >
                      <option value="">Unspecified</option>
                      <option value="present">Present</option>
                      <option value="absent">Absent</option>
                    </select>
                  </label>
                ))}
              </div>
            </fieldset>

            <div className="flex flex-wrap items-center justify-between gap-3 pt-1">
              <span className="text-[11px] font-mono text-muted-foreground">
                {mode === "intake"
                  ? "EXIF/text metadata stripped on intake upload"
                  : "EXIF/text metadata stripped before inference"}
              </span>
              <div className="flex flex-wrap items-center gap-2">
                {mode === "intake" ? (
                  <button
                    type="button"
                    onClick={() =>
                      onSaveToIntake ? handleSaveIntakeClick() : handleRunClick()
                    }
                    disabled={isSubmitting || isSavingIntake}
                    className="btn-primary px-4 py-2 text-xs font-semibold"
                  >
                    {isSubmitting || isSavingIntake ? (
                      <>
                        <Loader2 size={14} className="animate-spin" />
                        Uploading Scan to Intake...
                      </>
                    ) : (
                      <>
                        <Upload size={14} />
                        Save Chest X-Ray to Intake
                      </>
                    )}
                  </button>
                ) : (
                  <>
                    {onSaveToIntake && !isFromIntake && (
                      <button
                        type="button"
                        onClick={handleSaveIntakeClick}
                        disabled={isSubmitting || isSavingIntake}
                        className="btn-secondary px-3.5 py-2 text-xs font-semibold"
                      >
                        {isSavingIntake ? (
                          <>
                            <Loader2 size={13} className="animate-spin" />
                            Saving to Intake...
                          </>
                        ) : (
                          <>
                            <Upload size={13} />
                            Attach Scan Only
                          </>
                        )}
                      </button>
                    )}
                    <button
                      type="button"
                      onClick={handleRunClick}
                      disabled={isSubmitting}
                      className="btn-primary px-4 py-2 text-xs font-semibold"
                    >
                      {isSubmitting ? (
                        <>
                          <Loader2 size={14} className="animate-spin" />
                          Analyzing Chest X-Ray...
                        </>
                      ) : (
                        <>
                          <Sparkles size={14} />
                          Analyze Chest X-Ray
                        </>
                      )}
                    </button>
                  </>
                )}
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
