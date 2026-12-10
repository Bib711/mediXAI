"""Shared orchestration pipeline: validation -> extraction -> classification -> conflict detection."""
from typing import Any
import uuid

from app.core.errors import DocumentProcessingError
from app.documents.contracts import (
    AdditionalFinding,
    DocumentConflict,
    DocumentConflictCandidate,
    DocumentExtractionBatch,
    ExtractedField,
    OCRProvider,
    ProcessedDocument,
    SpecialtyDocumentExtractor,
)
from app.documents.extractor import SharedContentExtractor
from app.documents.registry import DocumentExtractorRegistry, document_registry
from app.documents.validator import MAX_FILES_PER_BATCH, validate_upload_bytes


class DocumentProcessingPipeline:
    """Specialty-agnostic orchestration pipeline delegating clinical mapping to registry extractors."""

    def __init__(
        self,
        extractor_registry: DocumentExtractorRegistry | None = None,
        ocr_provider: OCRProvider | None = None,
    ) -> None:
        self._registry = extractor_registry or document_registry
        self._content_extractor = SharedContentExtractor(ocr_provider=ocr_provider)

    def process_batch(
        self,
        specialty: str,
        files: list[tuple[str | None, bytes]],
    ) -> DocumentExtractionBatch:
        """Validate, extract, map, and detect conflicts across a batch of uploaded reports."""
        if not files:
            raise DocumentProcessingError("At least one medical report file must be uploaded.")
        if len(files) > MAX_FILES_PER_BATCH:
            raise DocumentProcessingError(
                f"Too many files uploaded ({len(files)}). Maximum {MAX_FILES_PER_BATCH} per batch."
            )

        extractor = self._registry.get(specialty)
        batch_id = str(uuid.uuid4())
        processed_docs: list[ProcessedDocument] = []
        all_fields: list[ExtractedField] = []
        all_findings: list[AdditionalFinding] = []
        batch_warnings: list[str] = []

        for raw_filename, payload in files:
            validated = validate_upload_bytes(raw_filename, payload)
            document_id = str(uuid.uuid4())
            raw_content = self._content_extractor.extract(validated)
            doc_result = extractor.classify_and_extract(raw_content, document_id=document_id)
            processed_docs.append(doc_result)
            all_fields.extend(doc_result.extracted_fields)
            all_findings.extend(doc_result.additional_findings)

        conflicts, suggested_values = _resolve_batch_fields(all_fields, extractor)

        if any(doc.status == "unsupported_content" for doc in processed_docs):
            batch_warnings.append(
                "One or more uploaded documents did not match supported clinical report categories."
            )
        if conflicts:
            batch_warnings.append(
                f"Detected {len(conflicts)} conflicting field(s). "
                "Please review and choose the authoritative value before predicting."
            )
        if any(field.validation_status == "out_of_range" for field in all_fields):
            batch_warnings.append(
                "Some extracted values fell outside valid schema bounds and were not auto-applied."
            )

        return DocumentExtractionBatch(
            batch_id=batch_id,
            specialty=specialty,
            document_count=len(processed_docs),
            documents=processed_docs,
            extracted_fields=all_fields,
            additional_findings=all_findings,
            conflicts=conflicts,
            suggested_values=suggested_values,
            warnings=batch_warnings,
        )


def _resolve_batch_fields(
    fields: list[ExtractedField],
    extractor: SpecialtyDocumentExtractor,
) -> tuple[list[DocumentConflict], dict[str, Any]]:
    """Group extracted fields, detect differing values, and compute conflict-free suggestions."""
    grouped: dict[str, list[ExtractedField]] = {}
    for field in fields:
        if field.validation_status == "out_of_range":
            continue
        grouped.setdefault(field.field_name, []).append(field)

    conflicts: list[DocumentConflict] = []
    suggested_values: dict[str, Any] = {}

    for field_name, candidates in grouped.items():
        if _all_values_agree(candidates):
            best = max(candidates, key=lambda item: (item.confidence, -item.page))
            suggested_values[field_name] = best.normalized_value
            continue

        distinct_sources = {c.source_document_id for c in candidates}
        reason = (
            "Conflicting measurements found across multiple uploaded reports."
            if len(distinct_sources) > 1
            else "Multiple differing readings found within the uploaded document."
        )
        ordered = sorted(candidates, key=lambda item: item.confidence, reverse=True)
        conflicts.append(
            DocumentConflict(
                field_name=field_name,
                display_name=extractor.get_field_display_name(field_name),
                candidates=[
                    DocumentConflictCandidate(
                        field_id=item.field_id,
                        normalized_value=item.normalized_value,
                        extracted_value=item.extracted_value,
                        original_unit=item.original_unit,
                        source_document_id=item.source_document_id,
                        source_filename=item.source_filename,
                        page=item.page,
                        confidence=item.confidence,
                    )
                    for item in ordered
                ],
                recommended_field_id=ordered[0].field_id if ordered else None,
                reason=reason,
            )
        )

    return conflicts, suggested_values


def _all_values_agree(candidates: list[ExtractedField]) -> bool:
    """Return True if all candidate normalized values agree within minor rounding tolerance."""
    if len(candidates) <= 1:
        return True
    first = candidates[0].normalized_value
    for other in candidates[1:]:
        if isinstance(first, (int, float)) and isinstance(other.normalized_value, (int, float)):
            if abs(float(first) - float(other.normalized_value)) > 0.05:
                return False
        elif first != other.normalized_value:
            return False
    return True
