"""Shared reusable Document Intelligence layer for MediXAI."""
from app.documents.contracts import (
    AdditionalFinding,
    DocumentConflict,
    DocumentConflictCandidate,
    DocumentExtractionBatch,
    DocumentStatus,
    DocumentTypeDescriptor,
    ExtractedField,
    ExtractionMethod,
    FieldDefinitionDescriptor,
    OCRProvider,
    PageTextResult,
    ProcessedDocument,
    RawDocumentContent,
    SpecialtyDocumentExtractor,
    SpecialtyDocumentProfile,
    ValidationStatus,
)
from app.documents.pipeline import DocumentProcessingPipeline
from app.documents.registry import DocumentExtractorRegistry, document_registry

__all__ = [
    "AdditionalFinding",
    "DocumentConflict",
    "DocumentConflictCandidate",
    "DocumentExtractionBatch",
    "DocumentExtractorRegistry",
    "DocumentProcessingPipeline",
    "DocumentStatus",
    "DocumentTypeDescriptor",
    "ExtractedField",
    "ExtractionMethod",
    "FieldDefinitionDescriptor",
    "OCRProvider",
    "PageTextResult",
    "ProcessedDocument",
    "RawDocumentContent",
    "SpecialtyDocumentExtractor",
    "SpecialtyDocumentProfile",
    "ValidationStatus",
    "document_registry",
]
