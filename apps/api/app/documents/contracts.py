"""Shared contracts and interfaces for multi-specialty medical document processing."""
from abc import ABC, abstractmethod
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np
from pydantic import BaseModel, Field

ExtractionMethod = Literal["digital_text", "ocr", "hybrid"]
PageExtractionMethod = Literal["digital_text", "ocr"]
ValidationStatus = Literal["valid", "warning", "out_of_range", "unmapped"]
DocumentStatus = Literal["processed", "unsupported_content", "no_extractable_text", "error"]
FindingCategory = Literal["measurement", "finding", "metadata"]


class DocumentTypeDescriptor(BaseModel):
    """Describes a category of medical document supported by a specialty extractor."""

    category_id: str
    label: str
    description: str


class FieldDefinitionDescriptor(BaseModel):
    """Describes a clinical input field targeted by extraction."""

    field_name: str
    display_name: str
    unit: str | None = None
    expected_type: str
    description: str


class SpecialtyDocumentProfile(BaseModel):
    """Metadata describing what a specialty document extractor supports."""

    specialty: str
    version: str
    supported_mime_types: list[str]
    supported_categories: list[DocumentTypeDescriptor]
    extractable_fields: list[FieldDefinitionDescriptor]


class PageTextResult(BaseModel):
    """Text extraction output and provenance for a single document page."""

    page: int = Field(ge=1)
    text: str
    method: PageExtractionMethod
    char_count: int = Field(ge=0)
    mean_ocr_confidence: float | None = Field(default=None, ge=0.0, le=1.0)


class RawDocumentContent(BaseModel):
    """Intermediate extracted text representation produced by the shared content extractor."""

    filename: str
    mime_type: str
    size_bytes: int = Field(ge=1)
    page_count: int = Field(ge=1)
    extraction_method: ExtractionMethod
    pages: list[PageTextResult]
    warnings: list[str] = Field(default_factory=list)


class ExtractedField(BaseModel):
    """Structured clinical parameter extracted and mapped to an authoritative model field."""

    field_id: str
    field_name: str
    display_name: str
    raw_text: str
    extracted_value: float | int | str
    original_unit: str | None = None
    normalized_value: float | int | str
    normalized_unit: str | None = None
    source_document_id: str
    source_filename: str
    page: int = Field(ge=1)
    extraction_method: PageExtractionMethod
    confidence: float = Field(ge=0.0, le=1.0)
    validation_status: ValidationStatus
    validation_message: str | None = None
    reference_range: str | None = None


class AdditionalFinding(BaseModel):
    """Reported measurement or clinical finding not directly mapped to a model input feature."""

    name: str
    value: str
    unit: str | None = None
    reference_range: str | None = None
    source_document_id: str
    source_filename: str
    page: int = Field(ge=1)
    confidence: float = Field(ge=0.0, le=1.0)
    category: FindingCategory = "measurement"


class DocumentConflictCandidate(BaseModel):
    """One candidate value participating in a cross-document conflict."""

    field_id: str
    normalized_value: float | int | str
    extracted_value: float | int | str
    original_unit: str | None = None
    source_document_id: str
    source_filename: str
    page: int = Field(ge=1)
    confidence: float = Field(ge=0.0, le=1.0)


class DocumentConflict(BaseModel):
    """Conflict detected when uploaded documents report differing values for one field."""

    field_name: str
    display_name: str
    candidates: list[DocumentConflictCandidate]
    recommended_field_id: str | None = None
    reason: str


class ProcessedDocument(BaseModel):
    """Per-document classification, provenance, warnings, and extracted findings."""

    document_id: str
    filename: str
    mime_type: str
    size_bytes: int
    page_count: int
    status: DocumentStatus
    document_category: str
    category_label: str
    classification_confidence: float = Field(ge=0.0, le=1.0)
    is_relevant_to_specialty: bool
    extraction_method: ExtractionMethod
    report_date: str | None = None
    warnings: list[str] = Field(default_factory=list)
    extracted_fields: list[ExtractedField] = Field(default_factory=list)
    additional_findings: list[AdditionalFinding] = Field(default_factory=list)


class DocumentExtractionBatch(BaseModel):
    """Combined structured output from processing one or more clinical documents."""

    batch_id: str
    specialty: str
    document_count: int
    documents: list[ProcessedDocument]
    extracted_fields: list[ExtractedField] = Field(default_factory=list)
    additional_findings: list[AdditionalFinding] = Field(default_factory=list)
    conflicts: list[DocumentConflict] = Field(default_factory=list)
    suggested_values: dict[str, Any] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)


@runtime_checkable
class OCRProvider(Protocol):
    """Interface for pluggable OCR engines operating on RGB image arrays."""

    def extract_text(self, image_rgb: np.ndarray) -> tuple[str, float | None]:
        """Return (reconstructed_text, mean_confidence_or_None)."""


class SpecialtyDocumentExtractor(ABC):
    """Base contract implemented by each clinical department's document extractor."""

    @property
    @abstractmethod
    def specialty(self) -> str:
        """Canonical specialty key matching SpecialtyRegistry (e.g. 'cardiology')."""

    @abstractmethod
    def get_profile(self) -> SpecialtyDocumentProfile:
        """Return supported document types and authoritative model field descriptors."""

    @abstractmethod
    def classify_and_extract(
        self,
        raw_doc: RawDocumentContent,
        document_id: str,
    ) -> ProcessedDocument:
        """Classify a document and extract structured specialty-specific fields and findings."""

    @abstractmethod
    def validate_mapped_value(
        self,
        field_name: str,
        value: Any,
    ) -> tuple[ValidationStatus, str | None]:
        """Validate a normalized field value against the authoritative specialty schema."""

    @abstractmethod
    def get_field_display_name(self, field_name: str) -> str:
        """Return clinician-friendly label for a mapped schema field."""
