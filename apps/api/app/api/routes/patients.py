"""API routes for patient management and department-scoped intake reports."""
import logging
from typing import Any

from fastapi import APIRouter, Depends, File, Form, Query, Request, Response, UploadFile
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.errors import InputValidationError, ResourceNotFoundError, error_response
from app.dependencies import (
    enforce_patient_department,
    get_authenticated_user,
    get_current_user,
    get_db,
    get_optional_authenticated_user,
    get_request_id,
)
from app.domain.schemas import PatientCreate, PatientExtractedReportSaveRequest, PatientUpdate
from app.repository.audit_repo import AuditLogRepository
from app.repository.patient_repo import PatientRepository
from app.services.patient_service import PatientService

logger = logging.getLogger("medixai")

router = APIRouter(prefix="/patients", tags=["patients"])


async def _require_authorized_patient(
    service: PatientService,
    patient_id: str,
    user: dict | None,
    *,
    allow_admin: bool,
) -> tuple[dict[str, Any], str]:
    """Validate caller access, look up patient, and enforce matching department."""
    enforce_patient_department(user, allow_admin=allow_admin)
    patient = await service.get_patient(patient_id)
    if not patient:
        raise ResourceNotFoundError(f"Patient '{patient_id}' not found.")
    patient_dept = patient.get("department") or ""
    enforce_patient_department(user, patient_dept, allow_admin=allow_admin)
    return patient, patient_dept


@router.post("", summary="Create a patient record")
async def create_patient(
    body: PatientCreate,
    request: Request,
    db: AsyncSession = Depends(get_db),
    user: dict = Depends(get_current_user),
) -> dict[str, Any]:
    """Create a new patient record within the caller's server-assigned department."""
    request_id = get_request_id(request)
    active_dept = enforce_patient_department(user, body.department)
    payload = body.model_dump(exclude_none=True)
    if active_dept is not None:
        payload["department"] = active_dept
    elif payload.get("department"):
        payload["department"] = str(payload["department"]).strip().lower()

    service = PatientService(PatientRepository(db))
    try:
        patient = await service.create_patient(
            data=payload,
            created_by=user.get("id"),
        )
    except Exception as e:
        raise InputValidationError(str(e))

    return {"status": "success", "data": patient, "meta": {"request_id": request_id}}


@router.get("", summary="List patients")
async def list_patients(
    request: Request,
    search: str | None = Query(default=None, description="Search by name or code"),
    department: str | None = Query(default=None, description="Optional department filter"),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    user: dict | None = Depends(get_optional_authenticated_user),
    db: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    """List patients scoped to the authenticated doctor or assistant's department."""
    request_id = get_request_id(request)
    active_dept = enforce_patient_department(user, department)
    effective_dept = active_dept if active_dept is not None else (
        department.strip().lower() if department else None
    )

    service = PatientService(PatientRepository(db))
    patients, total = await service.list_patients(
        limit=limit,
        offset=offset,
        search=search,
        department=effective_dept,
    )

    return {
        "status": "success",
        "data": patients,
        "total": total,
        "meta": {"request_id": request_id},
    }


@router.get("/{patient_id}", summary="Get patient detail")
async def get_patient(
    patient_id: str,
    request: Request,
    user: dict | None = Depends(get_optional_authenticated_user),
    db: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    """Get a single patient by ID (restricted to caller's server-assigned department)."""
    request_id = get_request_id(request)
    enforce_patient_department(user)

    service = PatientService(PatientRepository(db))
    patient = await service.get_patient(patient_id)
    if not patient:
        return error_response(404, "not_found", f"Patient '{patient_id}' not found.", request_id=request_id)

    enforce_patient_department(user, patient.get("department") or "")
    return {"status": "success", "data": patient, "meta": {"request_id": request_id}}


@router.put("/{patient_id}", summary="Update patient")
async def update_patient(
    patient_id: str,
    body: PatientUpdate,
    request: Request,
    user: dict | None = Depends(get_optional_authenticated_user),
    db: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    """Update patient details (restricted to caller's server-assigned department)."""
    request_id = get_request_id(request)
    enforce_patient_department(user)

    service = PatientService(PatientRepository(db))
    existing = await service.get_patient(patient_id)
    if not existing:
        return error_response(404, "not_found", f"Patient '{patient_id}' not found.", request_id=request_id)

    enforce_patient_department(user, existing.get("department") or "")

    try:
        patient = await service.update_patient(patient_id, body.model_dump(exclude_none=True))
    except ValueError as e:
        raise InputValidationError(str(e))

    return {"status": "success", "data": patient, "meta": {"request_id": request_id}}


@router.get("/{patient_id}/reports", summary="List intake reports attached to a patient")
async def list_patient_reports(
    patient_id: str,
    request: Request,
    user: dict = Depends(get_authenticated_user),
    db: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    """List intake-attached reports/scans for a patient (scoped by department)."""
    request_id = get_request_id(request)
    service = PatientService(PatientRepository(db))
    _, patient_dept = await _require_authorized_patient(
        service, patient_id, user, allow_admin=True
    )

    reports = await service.list_reports(patient_id=patient_id, department=patient_dept)
    return {
        "status": "success",
        "data": reports,
        "total": len(reports),
        "meta": {"request_id": request_id},
    }


@router.post("/{patient_id}/reports", summary="Save reviewed extracted reports and fields to patient intake")
async def save_patient_extracted_reports(
    patient_id: str,
    body: PatientExtractedReportSaveRequest,
    request: Request,
    user: dict = Depends(get_authenticated_user),
    db: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    """Persist reviewed extracted reports & confirmed clinical parameters to a patient."""
    request_id = get_request_id(request)
    service = PatientService(PatientRepository(db))
    _, patient_dept = await _require_authorized_patient(
        service, patient_id, user, allow_admin=False
    )

    reports = await service.save_extracted_reports(
        patient_id=patient_id,
        patient_department=patient_dept,
        specialty=body.specialty,
        documents=body.documents,
        confirmed_fields=body.confirmed_fields,
        uploaded_by=user.get("id"),
    )

    await AuditLogRepository(db).create(
        {
            "user_id": user.get("id"),
            "action": "patient_intake_report_saved",
            "entity_type": "patient",
            "entity_id": patient_id,
            "ip_address": request.client.host if request.client else None,
        }
    )

    return {
        "status": "success",
        "data": reports,
        "total": len(reports),
        "meta": {"request_id": request_id},
    }


@router.post(
    "/{patient_id}/reports/upload",
    summary="Upload and attach a patient intake report or chest X-ray without running prediction",
)
async def upload_patient_intake_report(
    patient_id: str,
    request: Request,
    file: UploadFile = File(..., description="Medical report PDF/image or chest X-ray JPEG/PNG."),
    symptoms: str | None = Form(default=None),
    user: dict = Depends(get_authenticated_user),
    db: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    """Upload a department-validated report or X-ray for patient intake without triggering assessment."""
    request_id = get_request_id(request)
    service = PatientService(PatientRepository(db))
    _, patient_dept = await _require_authorized_patient(
        service, patient_id, user, allow_admin=False
    )

    try:
        payload = await file.read()
    finally:
        await file.close()

    result = await service.upload_intake_report(
        patient_id=patient_id,
        patient_department=patient_dept,
        filename=file.filename,
        payload=payload,
        uploaded_by=user.get("id"),
        symptoms_raw=symptoms,
    )

    await AuditLogRepository(db).create(
        {
            "user_id": user.get("id"),
            "action": "patient_intake_file_uploaded",
            "entity_type": "patient",
            "entity_id": patient_id,
            "ip_address": request.client.host if request.client else None,
        }
    )

    return {
        "status": "success",
        "data": result,
        "meta": {"request_id": request_id},
    }


@router.get("/{patient_id}/reports/{report_id}/file", summary="Download an attached patient intake image/file")
async def get_patient_report_file(
    patient_id: str,
    report_id: str,
    user: dict = Depends(get_authenticated_user),
    db: AsyncSession = Depends(get_db),
) -> Response:
    """Return attached patient intake scan bytes strictly to authorized department staff."""
    service = PatientService(PatientRepository(db))
    await _require_authorized_patient(service, patient_id, user, allow_admin=True)

    content, mime_type, filename = await service.get_report_file(
        patient_id=patient_id,
        report_id=report_id,
    )
    return Response(
        content=content,
        media_type=mime_type,
        headers={
            "Content-Disposition": f'inline; filename="{filename}"',
            "Cache-Control": "no-store",
        },
    )


@router.delete("/{patient_id}/reports/{report_id}", summary="Delete an intake report from a patient")
async def delete_patient_report(
    patient_id: str,
    report_id: str,
    request: Request,
    user: dict = Depends(get_authenticated_user),
    db: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    """Remove an intake report attachment within the caller's department."""
    request_id = get_request_id(request)
    service = PatientService(PatientRepository(db))
    await _require_authorized_patient(service, patient_id, user, allow_admin=False)

    deleted = await service.delete_report(patient_id=patient_id, report_id=report_id)
    return {"status": "success", "data": deleted, "meta": {"request_id": request_id}}
