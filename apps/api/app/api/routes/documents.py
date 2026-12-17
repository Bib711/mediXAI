"""API routes for medical report upload and structured clinical extraction."""
import logging
import time
from typing import Any

from fastapi import APIRouter, Depends, File, Request, UploadFile
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.registry import registry
from app.dependencies import (
    enforce_patient_department,
    get_current_user,
    get_db,
    get_optional_authenticated_user,
    get_request_id,
)
from app.documents.contracts import DocumentExtractionBatch, SpecialtyDocumentProfile
from app.documents.pipeline import DocumentProcessingPipeline
from app.documents.registry import document_registry
from app.documents.validator import MAX_FILES_PER_BATCH
from app.repository.audit_repo import AuditLogRepository

logger = logging.getLogger("medixai")

router = APIRouter(prefix="/specialties", tags=["documents"])


@router.get(
    "/{name}/documents/profile",
    summary="Get supported document extraction profile for a specialty",
)
async def get_document_profile(
    name: str,
    request: Request,
    user: dict | None = Depends(get_optional_authenticated_user),
) -> dict[str, Any]:
    """Return supported report categories, MIME types, and mapped fields for a specialty."""
    registry.get(name)
    enforce_patient_department(user, name, allow_admin=True)
    extractor = document_registry.get(name)
    profile: SpecialtyDocumentProfile = extractor.get_profile()
    return {
        "status": "success",
        "data": profile.model_dump(),
        "meta": {"request_id": get_request_id(request)},
    }


@router.post(
    "/{name}/documents/extract",
    summary="Upload and extract structured parameters from medical reports",
)
async def extract_specialty_documents(
    name: str,
    request: Request,
    files: list[UploadFile] = File(
        ...,
        description=f"One to {MAX_FILES_PER_BATCH} medical report files (PDF, JPG, JPEG, PNG).",
    ),
    db: AsyncSession = Depends(get_db),
    user: dict = Depends(get_current_user),
) -> dict[str, Any]:
    """Process medical reports ephemerally and return verified-pending mapped patient inputs."""
    request_id = get_request_id(request)
    start_time = time.perf_counter()

    # Verify both the prediction specialty and document extractor are registered
    registry.get(name)
    enforce_patient_department(user, name, allow_admin=False)
    document_registry.get(name)

    payloads: list[tuple[str | None, bytes]] = []
    for upload in files:
        content = await upload.read()
        payloads.append((upload.filename, content))
        await upload.close()

    pipeline = DocumentProcessingPipeline()
    batch: DocumentExtractionBatch = pipeline.process_batch(specialty=name, files=payloads)

    processing_ms = round((time.perf_counter() - start_time) * 1000, 1)

    await AuditLogRepository(db).create(
        {
            "user_id": user.get("id"),
            "action": "document_extracted",
            "entity_type": "specialty_document_batch",
            "entity_id": batch.batch_id,
            "ip_address": request.client.host if request.client else None,
        }
    )

    # Log strictly operational telemetry; never log filenames, report text, or patient values
    logger.info(
        "Document extraction completed: specialty=%s docs=%d mapped=%d conflicts=%d elapsed_ms=%.1f",
        name,
        batch.document_count,
        len(batch.extracted_fields),
        len(batch.conflicts),
        processing_ms,
    )

    return {
        "status": "success",
        "data": batch.model_dump(),
        "meta": {
            "request_id": request_id,
            "processing_time_ms": processing_ms,
        },
    }
