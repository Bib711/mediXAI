import { useRef, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  FileImage,
  FileText,
  FileWarning,
  Loader2,
  ScanText,
  Trash2,
  Upload,
  X,
} from "lucide-react";
import type { ProcessedDocument, SpecialtyDocumentProfile } from "../../api/types";

interface ReportUploadPanelProps {
  specialtyLabel: string;
  profile?: SpecialtyDocumentProfile;
  documents: ProcessedDocument[];
  isExtracting: boolean;
  extractError?: string | null;
  onExtractFiles: (files: File[]) => Promise<void> | void;
  onRemoveDocument: (documentId: string) => void;
  onClearAllDocuments: () => void;
}

const ACCEPTED_EXTENSIONS = ".pdf,.jpg,.jpeg,.png";
const ALLOWED_EXT_SET = new Set(["pdf", "jpg", "jpeg", "png"]);

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export function ReportUploadPanel({
  specialtyLabel,
  profile,
  documents,
  isExtracting,
  extractError,
  onExtractFiles,
  onRemoveDocument,
  onClearAllDocuments,
}: ReportUploadPanelProps) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [queuedFiles, setQueuedFiles] = useState<File[]>([]);
  const [isDragging, setIsDragging] = useState(false);
  const [clientWarning, setClientWarning] = useState<string | null>(null);

  const enqueueFiles = (incoming: FileList | File[] | null) => {
    if (!incoming || incoming.length === 0) return;
    setClientWarning(null);
    const accepted: File[] = [];
    const rejectedNames: string[] = [];

    for (const file of Array.from(incoming)) {
      const ext = file.name.split(".").pop()?.toLowerCase() ?? "";
      if (!ALLOWED_EXT_SET.has(ext)) {
        rejectedNames.push(file.name);
        continue;
      }
      accepted.push(file);
    }

    if (rejectedNames.length > 0) {
      setClientWarning(
        `Unsupported format skipped (${rejectedNames.join(", ")}). Accepted formats: PDF, JPG, JPEG, PNG.`
      );
    }

    if (accepted.length > 0) {
      setQueuedFiles((prev) => {
        const merged = [...prev, ...accepted];
        if (merged.length > 5) {
          setClientWarning("Maximum 5 files can be extracted per batch.");
          return merged.slice(0, 5);
        }
        return merged;
      });
    }
  };

  const handleExtractClick = async () => {
    if (queuedFiles.length === 0 || isExtracting) return;
    await onExtractFiles(queuedFiles);
    setQueuedFiles([]);
    if (inputRef.current) {
      inputRef.current.value = "";
    }
  };

  return (
    <div className="surface-card p-5 space-y-4">
      <div className="flex flex-wrap items-start justify-between gap-2 pb-3 border-b border-border">
        <div className="flex items-start gap-2.5">
          <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg border border-border bg-background text-foreground">
            <ScanText size={15} />
          </div>
          <div>
            <div className="flex flex-wrap items-center gap-2">
              <h2 className="text-xs font-semibold uppercase tracking-wider text-foreground">
                Optional · Upload {specialtyLabel} Reports
              </h2>
              <span className="rounded border border-border bg-background px-1.5 py-0.5 text-[10px] font-mono text-muted-foreground">
                PDF · PNG · JPG
              </span>
            </div>
            <p className="mt-0.5 text-[11px] text-muted-foreground">
              {profile
                ? `Supports ${profile.supported_categories.map((c) => c.label).join(", ")}. Manual entry always remains active.`
                : "Upload lab panels, ECG summaries, or clinical PDFs to pre-fill verified patient readings."}
            </p>
          </div>
        </div>

        {documents.length > 0 && (
          <button
            type="button"
            onClick={onClearAllDocuments}
            className="text-[11px] font-mono text-muted-foreground hover:text-foreground transition-colors"
          >
            Clear reports ({documents.length})
          </button>
        )}
      </div>

      {/* Drag and drop zone */}
      <div
        role="button"
        tabIndex={0}
        aria-label="Upload medical reports dropzone"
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
          enqueueFiles(e.dataTransfer.files);
        }}
        className={`flex flex-col items-center justify-center gap-2 rounded-lg border border-dashed px-4 py-5 text-center cursor-pointer transition-colors ${
          isDragging
            ? "border-foreground bg-zinc-900/70"
            : "border-border bg-background hover:border-zinc-500"
        }`}
      >
        <Upload size={18} className="text-muted-foreground" />
        <div className="space-y-0.5">
          <p className="text-xs font-medium text-foreground">
            Drop medical reports here, or{" "}
            <span className="underline underline-offset-2">browse files</span>
          </p>
          <p className="text-[11px] text-muted-foreground">
            Up to 5 files (10 MB max each) · Digital PDFs & OCR scanned images supported
          </p>
        </div>
        <input
          ref={inputRef}
          type="file"
          multiple
          accept={ACCEPTED_EXTENSIONS}
          onChange={(e) => enqueueFiles(e.target.files)}
          className="sr-only"
          data-testid="report-file-input"
        />
      </div>

      {clientWarning && (
        <div className="flex items-start gap-2 rounded-md border border-amber-500/40 bg-amber-950/30 px-3 py-2 text-xs text-amber-200">
          <AlertTriangle size={14} className="mt-0.5 shrink-0 text-amber-400" />
          <span>{clientWarning}</span>
        </div>
      )}

      {extractError && (
        <div className="flex items-start gap-2 rounded-md border border-red-500/40 bg-red-950/30 px-3 py-2 text-xs text-red-200">
          <FileWarning size={14} className="mt-0.5 shrink-0 text-red-400" />
          <span>{extractError}</span>
        </div>
      )}

      {/* Pending queue before server extraction */}
      {queuedFiles.length > 0 && (
        <div className="rounded-lg border border-border bg-background p-3 space-y-2.5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="text-[11px] font-mono uppercase tracking-wider text-muted-foreground">
              Queued for Extraction ({queuedFiles.length})
            </span>
            <button
              type="button"
              onClick={handleExtractClick}
              disabled={isExtracting}
              className="btn-primary px-3.5 py-1.5 text-xs font-semibold"
            >
              {isExtracting ? (
                <>
                  <Loader2 size={13} className="animate-spin" />
                  Extracting Data...
                </>
              ) : (
                <>
                  <ScanText size={13} />
                  Extract Parameters
                </>
              )}
            </button>
          </div>

          <ul className="space-y-1.5">
            {queuedFiles.map((file, idx) => (
              <li
                key={`${file.name}-${idx}`}
                className="flex items-center justify-between gap-2 rounded border border-border bg-card px-2.5 py-1.5 text-xs"
              >
                <div className="flex items-center gap-2 min-w-0">
                  {file.type === "application/pdf" || file.name.toLowerCase().endsWith(".pdf") ? (
                    <FileText size={13} className="shrink-0 text-muted-foreground" />
                  ) : (
                    <FileImage size={13} className="shrink-0 text-muted-foreground" />
                  )}
                  <span className="truncate text-foreground">{file.name}</span>
                  <span className="shrink-0 font-mono text-[10px] text-muted-foreground">
                    {formatBytes(file.size)}
                  </span>
                </div>
                <button
                  type="button"
                  aria-label={`Remove queued file ${file.name}`}
                  onClick={() => setQueuedFiles((prev) => prev.filter((_, i) => i !== idx))}
                  className="text-muted-foreground hover:text-foreground"
                >
                  <X size={13} />
                </button>
              </li>
            ))}
          </ul>
        </div>
      )}

      {/* Processed Uploaded Reports List */}
      {documents.length > 0 && (
        <div className="space-y-2">
          <div className="text-[11px] font-mono uppercase tracking-wider text-muted-foreground">
            Processed Reports ({documents.length})
          </div>
          <div className="space-y-2">
            {documents.map((doc) => {
              const isUnsupported = !doc.is_relevant_to_specialty;
              return (
                <div
                  key={doc.document_id}
                  className="rounded-lg border border-border bg-background p-3 space-y-2"
                >
                  <div className="flex items-start justify-between gap-2">
                    <div className="flex items-start gap-2 min-w-0">
                      {doc.mime_type === "application/pdf" ? (
                        <FileText size={15} className="mt-0.5 shrink-0 text-muted-foreground" />
                      ) : (
                        <FileImage size={15} className="mt-0.5 shrink-0 text-muted-foreground" />
                      )}
                      <div className="min-w-0 space-y-1">
                        <div className="flex flex-wrap items-center gap-1.5">
                          <span className="truncate text-xs font-medium text-foreground max-w-[240px]">
                            {doc.filename}
                          </span>
                          <span
                            className={`inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[10px] font-mono ${
                              isUnsupported
                                ? "border border-amber-500/40 bg-amber-950/30 text-amber-300"
                                : "border border-emerald-500/30 bg-emerald-950/30 text-emerald-300"
                            }`}
                          >
                            {isUnsupported ? <AlertTriangle size={10} /> : <CheckCircle2 size={10} />}
                            {doc.category_label}
                          </span>
                          <span className="rounded border border-border bg-card px-1.5 py-0.5 text-[10px] font-mono text-muted-foreground">
                            {doc.extraction_method === "digital_text"
                              ? "Digital PDF"
                              : doc.extraction_method === "ocr"
                              ? "OCR"
                              : "Hybrid"}
                          </span>
                        </div>
                        <div className="flex flex-wrap items-center gap-2 text-[11px] text-muted-foreground font-mono">
                          <span>{doc.page_count} page{doc.page_count > 1 ? "s" : ""}</span>
                          <span>·</span>
                          <span>{formatBytes(doc.size_bytes)}</span>
                          <span>·</span>
                          <span>{doc.extracted_fields.length} mapped field{doc.extracted_fields.length === 1 ? "" : "s"}</span>
                          {doc.report_date && (
                            <>
                              <span>·</span>
                              <span>Date: {doc.report_date}</span>
                            </>
                          )}
                        </div>
                      </div>
                    </div>

                    <button
                      type="button"
                      aria-label={`Remove document ${doc.filename}`}
                      onClick={() => onRemoveDocument(doc.document_id)}
                      className="rounded p-1 text-muted-foreground hover:bg-card hover:text-red-400 transition-colors"
                    >
                      <Trash2 size={14} />
                    </button>
                  </div>

                  {doc.warnings.length > 0 && (
                    <div className="space-y-1">
                      {doc.warnings.map((w, idx) => (
                        <p key={idx} className="text-[11px] text-amber-300/90">
                          • {w}
                        </p>
                      ))}
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
}
