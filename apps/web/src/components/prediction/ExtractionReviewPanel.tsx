import { useState } from "react";
import {
  AlertTriangle,
  Check,
  CheckCheck,
  ChevronDown,
  ChevronUp,
  Edit3,
  Info,
  Loader2,
  ShieldCheck,
  UserPlus,
  X,
} from "lucide-react";
import type {
  AdditionalFinding,
  DocumentConflict,
  ExtractedField,
  SpecialtySchema,
} from "../../api/types";
import type { FieldReviewDecision, ManualConflictItem } from "./documentMerge";

interface ExtractionReviewPanelProps {
  schema?: SpecialtySchema;
  extractedFields: ExtractedField[];
  additionalFindings: AdditionalFinding[];
  conflicts: DocumentConflict[];
  manualConflicts: ManualConflictItem[];
  decisions: Record<string, FieldReviewDecision>;
  onAcceptField: (field: ExtractedField, overrideValue?: number | string) => void;
  onRejectField: (field: ExtractedField) => void;
  onAcceptAllSafe: () => void;
  onResolveDocConflict: (fieldName: string, chosenFieldId: string) => void;
  onKeepManualConflict: (fieldName: string) => void;
  onUseExtractedForManualConflict: (field: ExtractedField) => void;
  hasSelectedPatient?: boolean;
  isRegisteringPatient?: boolean;
  onRegisterDetectedPatient?: (details: {
    name: string;
    patientCode?: string;
    dateOfBirth?: string;
    gender?: "male" | "female";
  }) => void;
}

export function ExtractionReviewPanel({
  schema,
  extractedFields,
  additionalFindings,
  conflicts,
  manualConflicts,
  decisions,
  onAcceptField,
  onRejectField,
  onAcceptAllSafe,
  onResolveDocConflict,
  onKeepManualConflict,
  onUseExtractedForManualConflict,
  hasSelectedPatient = true,
  isRegisteringPatient = false,
  onRegisterDetectedPatient,
}: ExtractionReviewPanelProps) {
  const [editingFieldId, setEditingFieldId] = useState<string | null>(null);
  const [draftValue, setDraftValue] = useState<string>("");
  const [showAdditional, setShowAdditional] = useState<boolean>(true);

  if (extractedFields.length === 0 && additionalFindings.length === 0) {
    return null;
  }

  const conflictFieldNames = new Set(conflicts.map((c) => c.field_name));
  const manualConflictNames = new Set(manualConflicts.map((m) => m.fieldName));

  const pendingSafeCount = extractedFields.filter((f) => {
    if (f.validation_status === "out_of_range") return false;
    if (conflictFieldNames.has(f.field_name) || manualConflictNames.has(f.field_name)) {
      return false;
    }
    const status = decisions[f.field_id]?.status ?? "pending";
    return status === "pending";
  }).length;

  const detectedName = additionalFindings.find((f) => f.name === "Patient Name")?.value;
  const detectedCode = additionalFindings.find((f) => f.name === "Patient ID")?.value;
  const detectedDob = additionalFindings.find((f) => f.name === "Date of Birth")?.value;
  const sexField = extractedFields.find((f) => f.field_name === "sex");
  const detectedGender: "male" | "female" | undefined =
    sexField?.normalized_value === 1
      ? "male"
      : sexField?.normalized_value === 0
      ? "female"
      : undefined;

  const startEditing = (field: ExtractedField) => {
    const existing = decisions[field.field_id]?.editedValue ?? field.normalized_value;
    setDraftValue(String(existing));
    setEditingFieldId(field.field_id);
  };

  const commitEdit = (field: ExtractedField) => {
    const prop = schema?.properties?.[field.field_name];
    let parsed: number | string = draftValue.trim();
    if (prop?.type === "integer" || prop?.type === "number") {
      const n = Number(draftValue);
      if (!Number.isFinite(n)) return;
      parsed = prop.type === "integer" ? Math.round(n) : n;
    }
    onAcceptField(field, parsed);
    setEditingFieldId(null);
  };

  return (
    <div className="surface-card p-5 space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2 pb-3 border-b border-border">
        <div className="flex items-center gap-2">
          <ShieldCheck size={16} className="text-foreground" />
          <div>
            <h3 className="text-xs font-semibold uppercase tracking-wider text-foreground">
              Extracted Readings Review & Verification
            </h3>
            <p className="text-[11px] text-muted-foreground">
              Verify, edit, or reject extracted fields before confirming them into prediction inputs.
            </p>
          </div>
        </div>

        {pendingSafeCount > 0 && (
          <button
            type="button"
            onClick={onAcceptAllSafe}
            className="btn-primary px-3 py-1.5 text-xs font-semibold"
          >
            <CheckCheck size={13} />
            Confirm Safe Fields ({pendingSafeCount})
          </button>
        )}
      </div>

      {/* Quick Patient Registration Banner when report carries patient demographics */}
      {!hasSelectedPatient && detectedName && onRegisterDetectedPatient && (
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 rounded-lg border border-border bg-background p-3.5">
          <div className="space-y-0.5">
            <p className="text-xs font-semibold text-foreground">
              Patient Details Detected in Report: {detectedName}
            </p>
            <p className="text-[11px] font-mono text-muted-foreground">
              {[
                detectedCode ? `ID: ${detectedCode}` : null,
                detectedDob ? `DOB: ${detectedDob}` : null,
                detectedGender ? `Sex: ${detectedGender}` : null,
              ]
                .filter(Boolean)
                .join(" · ") || "Ready to register and link for this assessment"}
            </p>
          </div>
          <button
            type="button"
            disabled={isRegisteringPatient}
            onClick={() =>
              onRegisterDetectedPatient({
                name: detectedName,
                patientCode: detectedCode,
                dateOfBirth: detectedDob,
                gender: detectedGender,
              })
            }
            className="btn-secondary py-1.5 px-3 text-xs font-semibold shrink-0"
          >
            {isRegisteringPatient ? (
              <>
                <Loader2 size={13} className="animate-spin" />
                Linking...
              </>
            ) : (
              <>
                <UserPlus size={13} />
                Register & Select Patient
              </>
            )}
          </button>
        </div>
      )}

      {/* Cross-document Conflicts */}
      {conflicts.length > 0 && (
        <div className="space-y-2.5">
          {conflicts.map((conflict) => (
            <div
              key={conflict.field_name}
              className="rounded-lg border border-amber-500/40 bg-amber-950/20 p-3.5 space-y-2.5"
            >
              <div className="flex items-start gap-2">
                <AlertTriangle size={14} className="mt-0.5 shrink-0 text-amber-400" />
                <div>
                  <p className="text-xs font-semibold text-amber-200">
                    Conflicting Values for {conflict.display_name}
                  </p>
                  <p className="text-[11px] text-amber-200/80">{conflict.reason}</p>
                </div>
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                {conflict.candidates.map((cand) => {
                  const chosen = decisions[cand.field_id]?.status === "accepted";
                  return (
                    <button
                      key={cand.field_id}
                      type="button"
                      onClick={() => onResolveDocConflict(conflict.field_name, cand.field_id)}
                      className={`flex flex-col items-start gap-1 rounded-md border px-3 py-2 text-left transition-colors ${
                        chosen
                          ? "border-emerald-500 bg-emerald-950/40 text-foreground"
                          : "border-border bg-card hover:border-zinc-500 text-foreground"
                      }`}
                    >
                      <div className="flex items-center justify-between w-full gap-2">
                        <span className="font-mono text-sm font-semibold">
                          {String(cand.normalized_value)}
                        </span>
                        <span className="text-[10px] font-mono text-muted-foreground">
                          {Math.round(cand.confidence * 100)}% conf
                        </span>
                      </div>
                      <span className="text-[11px] text-muted-foreground truncate w-full">
                        {cand.source_filename} · p.{cand.page}
                        {cand.original_unit ? ` (${cand.extracted_value} ${cand.original_unit})` : ""}
                      </span>
                    </button>
                  );
                })}
              </div>
            </div>
          ))}
        </div>
      )}

      {/* Manual vs Extracted Conflicts */}
      {manualConflicts.length > 0 && (
        <div className="space-y-2.5">
          {manualConflicts.map((item) => (
            <div
              key={item.fieldName}
              className="rounded-lg border border-sky-500/40 bg-sky-950/20 p-3.5 space-y-2"
            >
              <div className="flex items-start justify-between gap-2">
                <div className="space-y-0.5">
                  <p className="text-xs font-semibold text-sky-200">
                    Manual Entry Differs from Report · {item.displayName}
                  </p>
                  <p className="text-[11px] text-sky-200/80">
                    Manual input is protected and will not be overwritten automatically.
                  </p>
                </div>
              </div>
              <div className="flex flex-wrap items-center gap-2 pt-1">
                <button
                  type="button"
                  onClick={() => onKeepManualConflict(item.fieldName)}
                  className="btn-secondary text-xs py-1.5 px-3"
                >
                  Keep Manual ({String(item.manualValue)})
                </button>
                <button
                  type="button"
                  onClick={() => onUseExtractedForManualConflict(item.candidate)}
                  className="btn-primary text-xs py-1.5 px-3"
                >
                  Use Extracted ({String(item.candidate.normalized_value)} from{" "}
                  {item.candidate.source_filename})
                </button>
              </div>
            </div>
          ))}
        </div>
      )}

      {/* Mapped Fields List */}
      {extractedFields.length > 0 && (
        <div className="space-y-2">
          {extractedFields.map((field) => {
            const decision = decisions[field.field_id];
            const status = decision?.status ?? "pending";
            const activeValue =
              decision?.editedValue !== undefined ? decision.editedValue : field.normalized_value;
            const isEditing = editingFieldId === field.field_id;
            const isOutOfRange = field.validation_status === "out_of_range";
            const schemaProp = schema?.properties?.[field.field_name];
            const uiOptions = schemaProp?.["ui:options"];

            return (
              <div
                key={field.field_id}
                className={`rounded-lg border p-3 transition-colors ${
                  status === "rejected"
                    ? "border-border/50 bg-background/40 opacity-60"
                    : isOutOfRange
                    ? "border-red-500/40 bg-red-950/15"
                    : status === "accepted" || status === "edited"
                    ? "border-emerald-500/40 bg-emerald-950/15"
                    : "border-border bg-background"
                }`}
              >
                <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
                  <div className="space-y-1 min-w-0">
                    <div className="flex flex-wrap items-center gap-1.5">
                      <span className="text-xs font-semibold text-foreground">
                        {field.display_name}
                      </span>
                      <span className="rounded border border-border bg-card px-1.5 py-0.5 text-[10px] font-mono text-muted-foreground">
                        {field.field_name}
                      </span>
                      <span
                        className={`rounded px-1.5 py-0.5 text-[10px] font-mono ${
                          isOutOfRange
                            ? "bg-red-950 text-red-300 border border-red-500/40"
                            : field.validation_status === "warning"
                            ? "bg-amber-950 text-amber-300 border border-amber-500/40"
                            : "bg-zinc-900 text-zinc-300 border border-border"
                        }`}
                      >
                        {Math.round(field.confidence * 100)}% {field.extraction_method === "ocr" ? "OCR" : "Digital"}
                      </span>
                      {status === "accepted" && (
                        <span className="rounded border border-emerald-500/40 bg-emerald-950/50 px-1.5 py-0.5 text-[10px] font-mono text-emerald-300">
                          Confirmed
                        </span>
                      )}
                      {status === "edited" && (
                        <span className="rounded border border-sky-500/40 bg-sky-950/50 px-1.5 py-0.5 text-[10px] font-mono text-sky-300">
                          Edited & Confirmed
                        </span>
                      )}
                      {status === "rejected" && (
                        <span className="rounded border border-border bg-card px-1.5 py-0.5 text-[10px] font-mono text-muted-foreground">
                          Rejected
                        </span>
                      )}
                    </div>

                    <div className="flex flex-wrap items-baseline gap-2 text-xs">
                      <span className="font-mono font-semibold text-foreground">
                        {String(activeValue)}
                        {field.normalized_unit ? ` ${field.normalized_unit}` : ""}
                      </span>
                      {String(field.extracted_value) !== String(field.normalized_value) && (
                        <span className="text-[11px] text-muted-foreground">
                          (from {String(field.extracted_value)}{field.original_unit ? ` ${field.original_unit}` : ""})
                        </span>
                      )}
                      <span className="text-[11px] text-muted-foreground truncate max-w-[260px]">
                        · Source: {field.source_filename} p.{field.page}
                      </span>
                    </div>

                    <p className="text-[11px] font-mono text-muted-foreground/80 truncate">
                      Matched: &ldquo;{field.raw_text}&rdquo;
                    </p>

                    {field.validation_message && (
                      <p
                        className={`text-[11px] ${
                          isOutOfRange ? "text-red-300 font-medium" : "text-amber-300"
                        }`}
                      >
                        {field.validation_message}
                      </p>
                    )}
                  </div>

                  {/* Actions */}
                  <div className="flex flex-wrap items-center gap-1.5 shrink-0">
                    {isEditing ? (
                      <div className="flex items-center gap-1.5">
                        {uiOptions ? (
                          <select
                            aria-label={`Edit ${field.display_name}`}
                            value={draftValue}
                            onChange={(e) => setDraftValue(e.target.value)}
                            className="clinical-input py-1 px-2 text-xs w-40"
                          >
                            {Object.entries(uiOptions).map(([optVal, optLabel]) => (
                              <option key={optVal} value={optVal}>
                                {optLabel} ({optVal})
                              </option>
                            ))}
                          </select>
                        ) : (
                          <input
                            aria-label={`Edit ${field.display_name}`}
                            type="number"
                            step={schemaProp?.type === "integer" ? "1" : "any"}
                            value={draftValue}
                            onChange={(e) => setDraftValue(e.target.value)}
                            className="clinical-input py-1 px-2 text-xs font-mono w-24"
                          />
                        )}
                        <button
                          type="button"
                          onClick={() => commitEdit(field)}
                          className="btn-primary py-1 px-2 text-xs"
                        >
                          Save
                        </button>
                        <button
                          type="button"
                          onClick={() => setEditingFieldId(null)}
                          className="btn-secondary py-1 px-2 text-xs"
                        >
                          Cancel
                        </button>
                      </div>
                    ) : (
                      <>
                        {!isOutOfRange && status !== "accepted" && status !== "edited" && (
                          <button
                            type="button"
                            onClick={() => onAcceptField(field)}
                            aria-label={`Confirm ${field.display_name}`}
                            className="inline-flex items-center gap-1 rounded-md border border-emerald-500/40 bg-emerald-950/30 px-2.5 py-1 text-xs font-medium text-emerald-300 hover:bg-emerald-900/40 transition-colors"
                          >
                            <Check size={12} />
                            Confirm
                          </button>
                        )}
                        <button
                          type="button"
                          onClick={() => startEditing(field)}
                          aria-label={`Edit ${field.display_name}`}
                          className="inline-flex items-center gap-1 rounded-md border border-border bg-card px-2.5 py-1 text-xs text-foreground hover:border-zinc-500 transition-colors"
                        >
                          <Edit3 size={12} />
                          Edit
                        </button>
                        {status !== "rejected" && (
                          <button
                            type="button"
                            onClick={() => onRejectField(field)}
                            aria-label={`Reject ${field.display_name}`}
                            className="inline-flex items-center gap-1 rounded-md border border-border bg-card px-2.5 py-1 text-xs text-muted-foreground hover:text-red-400 hover:border-red-500/40 transition-colors"
                          >
                            <X size={12} />
                            Reject
                          </button>
                        )}
                      </>
                    )}
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      )}

      {/* Non-Model Additional Clinical Findings */}
      {additionalFindings.length > 0 && (
        <div className="rounded-lg border border-border bg-background p-3 space-y-2.5">
          <button
            type="button"
            onClick={() => setShowAdditional((prev) => !prev)}
            className="flex items-center justify-between w-full text-left"
          >
            <div className="flex items-center gap-2">
              <Info size={13} className="text-muted-foreground" />
              <span className="text-xs font-semibold text-foreground">
                Additional Reported Clinical Findings ({additionalFindings.length})
              </span>
              <span className="hidden sm:inline text-[10px] font-mono text-muted-foreground">
                Context only · Not passed to ML model
              </span>
            </div>
            {showAdditional ? <ChevronUp size={14} /> : <ChevronDown size={14} />}
          </button>

          {showAdditional && (
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-2 pt-1">
              {additionalFindings.map((item, idx) => (
                <div
                  key={`${item.source_document_id}-${item.name}-${idx}`}
                  className="rounded border border-border bg-card px-2.5 py-2 space-y-0.5"
                >
                  <div className="text-[11px] text-muted-foreground truncate">{item.name}</div>
                  <div className="text-xs font-mono font-semibold text-foreground">
                    {item.value}
                    {item.unit ? ` ${item.unit}` : ""}
                  </div>
                  <div className="text-[10px] font-mono text-muted-foreground/80 truncate">
                    {item.source_filename} · p.{item.page}
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
