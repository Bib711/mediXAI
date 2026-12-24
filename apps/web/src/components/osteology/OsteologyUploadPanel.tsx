import { useEffect, useRef, useState } from "react";
import {
  AlertTriangle,
  Bone,
  FileImage,
  FileWarning,
  Loader2,
  Sparkles,
  Trash2,
  Upload,
} from "lucide-react";
import type { OsteologyTaskId } from "../../api/types";

interface OsteologyUploadPanelProps {
  selectedTask: OsteologyTaskId;
  onTaskChange: (task: OsteologyTaskId) => void;
  modelVersion?: string | null;
  isSubmitting: boolean;
  serverError?: string | null;
  onSubmitFile: (file: File, task: OsteologyTaskId) => Promise<void> | void;
  onClearAll: () => void;
}

const ACCEPTED_EXTENSIONS = ".jpg,.jpeg,.png";
const ALLOWED_EXT_SET = new Set(["jpg", "jpeg", "png"]);
const MAX_FILE_BYTES = 25 * 1024 * 1024;
const SYMPTOMS = [
  "Localized pain",
  "Swelling",
  "Recent trauma",
  "Joint stiffness",
  "Limited mobility",
] as const;
type Symptom = (typeof SYMPTOMS)[number];
type SymptomAnswer = "" | "present" | "absent";

const TASK_OPTIONS: Array<{
  id: OsteologyTaskId;
  title: string;
  subtitle: string;
  badge: string;
}> = [
  {
    id: "fracture",
    title: "Limb Fracture",
    subtitle: "FracAtlas · Arm & leg radiographs",
    badge: "224px · Binary",
  },
  {
    id: "knee_oa",
    title: "Knee Osteoarthritis",
    subtitle: "Kellgren-Lawrence severity grades 0–4",
    badge: "160px · 5-Class",
  },
  {
    id: "bone_tumor",
    title: "Bone Tumor Screening",
    subtitle: "BTXRD fine-tuned lesion flagging",
    badge: "160px · Binary",
  },
  {
    id: "all",
    title: "Run All 3 Tasks",
    subtitle: "Evaluate fracture, knee OA & tumor together",
    badge: "Suite",
  },
];

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export function OsteologyUploadPanel({
  selectedTask,
  onTaskChange,
  modelVersion,
  isSubmitting,
  serverError,
  onSubmitFile,
  onClearAll,
}: OsteologyUploadPanelProps) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [previewBroken, setPreviewBroken] = useState(false);
  const [clientError, setClientError] = useState<string | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [symptoms, setSymptoms] = useState<Partial<Record<Symptom, SymptomAnswer>>>({});

  useEffect(() => {
    return () => {
      if (previewUrl && typeof URL.revokeObjectURL === "function") {
        URL.revokeObjectURL(previewUrl);
      }
    };
  }, [previewUrl]);

  const clearSelection = () => {
    setSymptoms({});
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

  const handleFilePicked = (files: FileList | null) => {
    if (!files || files.length === 0) return;
    const file = files[0];
    setSymptoms({});
    setClientError(null);
    setPreviewBroken(false);

    if (file.size === 0) {
      clearSelection();
      setClientError("Uploaded file is empty. Please choose a valid JPEG or PNG X-ray image.");
      return;
    }

    if (file.size > MAX_FILE_BYTES) {
      clearSelection();
      setClientError("Selected image exceeds the 25 MB upload limit.");
      return;
    }

    const ext = file.name.split(".").pop()?.toLowerCase() ?? "";
    if (!ALLOWED_EXT_SET.has(ext)) {
      clearSelection();
      setClientError(
        `Unsupported file format '.${ext || "unknown"}'. Upload a JPEG (.jpg, .jpeg) or PNG (.png) X-ray.`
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
    await onSubmitFile(selectedFile, selectedTask);
  };

  const visibleError = clientError ?? serverError ?? null;

  return (
    <div className="space-y-4">
      {/* Research Notice Banner */}
      <div className="rounded-xl border border-amber-500/35 bg-amber-500/[0.07] px-4 py-3 flex items-start gap-3">
        <AlertTriangle size={16} className="text-amber-500 shrink-0 mt-0.5" />
        <div className="text-xs leading-relaxed">
          <p className="font-semibold text-amber-700 dark:text-amber-300">
            Research Demo · Not for Clinical Use
          </p>
          <p className="text-muted-foreground mt-0.5">
            Osteology models ({modelVersion ?? "ResNet-18 Suite"}) output uncalibrated experimental
            scores with Grad-CAM and superpixel LIME explanations. All results require clinician
            verification.
          </p>
        </div>
      </div>

      {/* Task Selector */}
      <div className="surface-card p-5 space-y-3.5">
        <div className="flex flex-wrap items-center justify-between gap-2 pb-3 border-b border-border">
          <div className="flex items-center gap-2">
            <Bone size={15} className="text-amber-500" />
            <h2 className="text-xs font-semibold uppercase tracking-wider text-foreground">
              Step 2 · Select Osteology Model Task
            </h2>
          </div>
          <span className="rounded border border-border bg-background px-2 py-0.5 text-[10px] font-mono text-muted-foreground">
            PyTorch · ResNet-18
          </span>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
          {TASK_OPTIONS.map((opt) => {
            const active = selectedTask === opt.id;
            return (
              <button
                key={opt.id}
                type="button"
                onClick={() => onTaskChange(opt.id)}
                className={`text-left rounded-lg border p-3 transition-colors ${
                  active
                    ? "border-amber-500/60 bg-amber-500/[0.08] text-foreground"
                    : "border-border bg-background hover:border-zinc-400 dark:hover:border-zinc-700 text-muted-foreground"
                }`}
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="text-xs font-semibold text-foreground">{opt.title}</span>
                  <span
                    className={`rounded border px-1.5 py-0.5 text-[9px] font-mono ${
                      active
                        ? "border-amber-500/40 bg-amber-500/15 text-amber-700 dark:text-amber-300"
                        : "border-border bg-card text-muted-foreground"
                    }`}
                  >
                    {opt.badge}
                  </span>
                </div>
                <p className="mt-1 text-[11px] text-muted-foreground">{opt.subtitle}</p>
              </button>
            );
          })}
        </div>
      </div>

      {/* Upload Surface */}
      <div className="surface-card p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2 pb-3.5 border-b border-border">
          <div>
            <h2 className="text-xs font-semibold uppercase tracking-wider text-foreground">
              Step 3 · Limb / Joint X-Ray Upload
            </h2>
            <p className="mt-0.5 text-[11px] text-muted-foreground">
              Accepts JPEG (.jpg, .jpeg) or PNG (.png) up to 25 MB. Raw image bytes are not stored
              on disk.
            </p>
          </div>
          <span className="rounded border border-border bg-background px-2 py-0.5 text-[10px] font-mono text-muted-foreground">
            JPEG · PNG · CPU
          </span>
        </div>

        <div
          role="button"
          tabIndex={0}
          aria-label="Upload limb X-ray dropzone"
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
          className={`rounded-xl border border-dashed p-6 text-center cursor-pointer transition-colors ${
            isDragging
              ? "border-amber-500 bg-amber-500/10"
              : "border-border bg-background hover:border-amber-500/50"
          }`}
        >
          <input
            ref={inputRef}
            type="file"
            accept={ACCEPTED_EXTENSIONS}
            className="hidden"
            onChange={(e) => handleFilePicked(e.target.files)}
          />
          <div className="mx-auto flex h-11 w-11 items-center justify-center rounded-lg border border-amber-500/25 bg-amber-500/10 text-amber-500">
            <Upload size={18} />
          </div>
          <p className="mt-3 text-sm font-medium text-foreground">
            Drop an arm, leg, or knee radiograph here, or click to browse
          </p>
          <p className="mt-1 text-[11px] text-muted-foreground">
            Converted to 3-channel RGB and normalized for ResNet-18 inference
          </p>
        </div>

        {selectedFile && (
          <div className="space-y-3">
          <div className="rounded-lg border border-border bg-background p-3.5 flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-3 min-w-0">
              {previewUrl && !previewBroken ? (
                <img
                  src={previewUrl}
                  alt="Selected radiograph preview"
                  onError={() => setPreviewBroken(true)}
                  className="h-14 w-14 rounded-md border border-border object-cover bg-black shrink-0"
                />
              ) : (
                <div className="flex h-14 w-14 items-center justify-center rounded-md border border-border bg-card text-muted-foreground shrink-0">
                  <FileImage size={20} />
                </div>
              )}
              <div className="min-w-0">
                <p className="text-xs font-semibold text-foreground truncate">{selectedFile.name}</p>
                <p className="text-[11px] font-mono text-muted-foreground">
                  {formatBytes(selectedFile.size)} · Ready for{" "}
                  {TASK_OPTIONS.find((t) => t.id === selectedTask)?.title}
                </p>
              </div>
            </div>
            <button
              type="button"
              onClick={clearSelection}
              disabled={isSubmitting}
              className="btn-secondary text-xs py-1.5 px-2.5"
            >
              <Trash2 size={13} /> Clear
            </button>
          </div>

          <div className="rounded-lg border border-border bg-background p-3.5 space-y-2.5">
            <div className="flex items-center justify-between">
              <span className="text-[11px] font-semibold uppercase tracking-wider text-foreground">
                Optional Clinical Context
              </span>
              <span className="text-[10px] font-mono text-muted-foreground">
                Not fed to model · For clinician review
              </span>
            </div>
            <div className="flex flex-wrap gap-2">
              {SYMPTOMS.map((sym) => {
                const state = symptoms[sym] ?? "";
                const nextState: SymptomAnswer =
                  state === "" ? "present" : state === "present" ? "absent" : "";
                return (
                  <button
                    key={sym}
                    type="button"
                    onClick={() => setSymptoms((prev) => ({ ...prev, [sym]: nextState }))}
                    className={`rounded-full border px-2.5 py-1 text-[11px] transition-colors ${
                      state === "present"
                        ? "border-amber-500/50 bg-amber-500/15 text-amber-700 dark:text-amber-300"
                        : state === "absent"
                        ? "border-zinc-500/40 bg-muted text-muted-foreground line-through"
                        : "border-border bg-card text-muted-foreground hover:text-foreground"
                    }`}
                  >
                    {sym}
                    {state === "present" ? " (+)" : state === "absent" ? " (−)" : ""}
                  </button>
                );
              })}
            </div>
          </div>
          </div>
        )}

        {visibleError && (
          <div className="rounded-lg border border-red-500/35 bg-red-500/[0.08] p-3 flex items-start gap-2.5 text-xs text-red-600 dark:text-red-400">
            <FileWarning size={15} className="shrink-0 mt-0.5" />
            <span>{visibleError}</span>
          </div>
        )}

        <div className="flex items-center justify-end gap-2 pt-2">
          <button
            type="button"
            disabled={!selectedFile || isSubmitting}
            onClick={handleRunClick}
            className="btn-primary"
          >
            {isSubmitting ? (
              <>
                <Loader2 size={14} className="animate-spin" />
                Analyzing X-ray & Explanations...
              </>
            ) : (
              <>
                <Sparkles size={14} />
                Run Osteology Assessment
              </>
            )}
          </button>
        </div>
      </div>
    </div>
  );
}
