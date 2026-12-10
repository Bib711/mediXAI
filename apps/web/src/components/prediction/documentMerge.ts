import type {
  AdditionalFinding,
  DocumentConflict,
  DocumentExtractionBatch,
  ExtractedField,
  ProcessedDocument,
} from "../../api/types";

export type FieldSource = "manual" | "extracted" | "edited";
export type ReviewDecisionStatus = "pending" | "accepted" | "edited" | "rejected";

export interface FieldReviewDecision {
  status: ReviewDecisionStatus;
  editedValue?: number | string;
}

export interface ManualConflictItem {
  fieldName: string;
  displayName: string;
  manualValue: string | number;
  candidate: ExtractedField;
}

export function valuesMatch(a: unknown, b: unknown): boolean {
  if (a === undefined || a === null || a === "" || b === undefined || b === null || b === "") {
    return false;
  }
  const numA = Number(a);
  const numB = Number(b);
  if (Number.isFinite(numA) && Number.isFinite(numB)) {
    return Math.abs(numA - numB) <= 0.05;
  }
  return String(a).trim().toLowerCase() === String(b).trim().toLowerCase();
}

/**
 * Recompute multi-document conflicts across the currently active list of processed documents.
 * Called when new reports are appended or an uploaded report is removed.
 */
export function recomputeConflicts(documents: ProcessedDocument[]): DocumentConflict[] {
  const allFields = documents.flatMap((doc) => doc.extracted_fields);
  const grouped = new Map<string, ExtractedField[]>();

  for (const field of allFields) {
    if (field.validation_status === "out_of_range") continue;
    const list = grouped.get(field.field_name) ?? [];
    list.push(field);
    grouped.set(field.field_name, list);
  }

  const conflicts: DocumentConflict[] = [];
  for (const [fieldName, candidates] of grouped.entries()) {
    if (candidates.length <= 1) continue;
    const baseline = candidates[0].normalized_value;
    const disagrees = candidates.some((c) => !valuesMatch(baseline, c.normalized_value));
    if (!disagrees) continue;

    const ordered = [...candidates].sort((a, b) => b.confidence - a.confidence);
    const distinctDocs = new Set(candidates.map((c) => c.source_document_id)).size;

    conflicts.push({
      field_name: fieldName,
      display_name: ordered[0].display_name,
      candidates: ordered.map((item) => ({
        field_id: item.field_id,
        normalized_value: item.normalized_value,
        extracted_value: item.extracted_value,
        original_unit: item.original_unit,
        source_document_id: item.source_document_id,
        source_filename: item.source_filename,
        page: item.page,
        confidence: item.confidence,
      })),
      recommended_field_id: ordered[0]?.field_id ?? null,
      reason:
        distinctDocs > 1
          ? "Conflicting measurements found across uploaded reports."
          : "Multiple differing readings found within the uploaded document.",
    });
  }

  return conflicts;
}

/**
 * Merge a newly extracted batch into existing workspace documents without duplicates.
 */
export function mergeProcessedBatches(
  existingDocs: ProcessedDocument[],
  incomingBatch: DocumentExtractionBatch
): ProcessedDocument[] {
  return [...existingDocs, ...incomingBatch.documents];
}

export function collectAllExtractedFields(documents: ProcessedDocument[]): ExtractedField[] {
  return documents.flatMap((doc) => doc.extracted_fields);
}

export function collectAdditionalFindings(documents: ProcessedDocument[]): AdditionalFinding[] {
  return documents.flatMap((doc) => doc.additional_findings);
}

/**
 * Identify pending extracted candidates that would clash with already-entered manual/edited form inputs.
 */
export function detectManualConflicts(
  fields: ExtractedField[],
  decisions: Record<string, FieldReviewDecision>,
  formValues: Record<string, unknown>,
  fieldSources: Record<string, FieldSource>,
  dismissedFields: Set<string>
): ManualConflictItem[] {
  const result: ManualConflictItem[] = [];
  const seenFields = new Set<string>();

  for (const field of fields) {
    if (field.validation_status === "out_of_range") continue;
    if (dismissedFields.has(field.field_name) || seenFields.has(field.field_name)) continue;

    const decision = decisions[field.field_id];
    if (decision?.status === "rejected" || decision?.status === "accepted" || decision?.status === "edited") {
      continue;
    }

    const src = fieldSources[field.field_name];
    const manualVal = formValues[field.field_name];
    const hasManualValue =
      (src === "manual" || src === "edited") &&
      manualVal !== undefined &&
      manualVal !== null &&
      String(manualVal).trim() !== "";

    if (!hasManualValue) continue;
    if (valuesMatch(manualVal, field.normalized_value)) continue;

    seenFields.add(field.field_name);
    result.push({
      fieldName: field.field_name,
      displayName: field.display_name,
      manualValue: typeof manualVal === "number" ? manualVal : String(manualVal),
      candidate: field,
    });
  }

  return result;
}
