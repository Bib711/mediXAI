"""API routes for patient management — CRUD operations."""
import logging
from typing import Any

from fastapi import APIRouter, Depends, Query, Request
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.errors import InputValidationError
from app.dependencies import get_db, get_current_user, get_request_id
from app.domain.schemas import PatientCreate, PatientUpdate
from app.repository.patient_repo import PatientRepository
from app.services.patient_service import PatientService

logger = logging.getLogger("medixai")

router = APIRouter(prefix="/patients", tags=["patients"])


@router.post("", summary="Create a patient record")
async def create_patient(
    body: PatientCreate,
    request: Request,
    db: AsyncSession = Depends(get_db),
    user: dict = Depends(get_current_user),
) -> dict[str, Any]:
    """Create a new patient record."""
    request_id = get_request_id(request)
    repo = PatientRepository(db)
    service = PatientService(repo)

    try:
        patient = await service.create_patient(
            data=body.model_dump(exclude_none=True),
            created_by=user.get("id"),
        )
    except Exception as e:
        raise InputValidationError(str(e))

    return {"status": "success", "data": patient, "meta": {"request_id": request_id}}


@router.get("", summary="List patients")
async def list_patients(
    request: Request,
    search: str | None = Query(default=None, description="Search by name or code"),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    db: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    """List patients with optional search and pagination."""
    request_id = get_request_id(request)
    repo = PatientRepository(db)
    service = PatientService(repo)

    patients, total = await service.list_patients(limit=limit, offset=offset, search=search)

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
    db: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    """Get a single patient by ID."""
    request_id = get_request_id(request)
    repo = PatientRepository(db)
    service = PatientService(repo)

    patient = await service.get_patient(patient_id)
    if not patient:
        from app.core.errors import error_response
        return error_response(404, "not_found", f"Patient '{patient_id}' not found.", request_id=request_id)

    return {"status": "success", "data": patient, "meta": {"request_id": request_id}}


@router.put("/{patient_id}", summary="Update patient")
async def update_patient(
    patient_id: str,
    body: PatientUpdate,
    request: Request,
    db: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    """Update patient details."""
    request_id = get_request_id(request)
    repo = PatientRepository(db)
    service = PatientService(repo)

    patient = await service.update_patient(patient_id, body.model_dump(exclude_none=True))
    if not patient:
        from app.core.errors import error_response
        return error_response(404, "not_found", f"Patient '{patient_id}' not found.", request_id=request_id)

    return {"status": "success", "data": patient, "meta": {"request_id": request_id}}
