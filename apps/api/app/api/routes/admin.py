"""API routes for Admin review verification and de-identified training queue inspection."""
from typing import Any, Literal

from fastapi import APIRouter, Depends, Query, Request
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.errors import InputValidationError, ResourceNotFoundError
from app.dependencies import get_authenticated_admin, get_db, get_request_id
from app.domain.schemas import (
    AdminCreateAssistantRequest,
    AdminCreateDoctorRequest,
    AdminResetPasswordRequest,
    AssignDepartmentRequest,
    PatientUpdate,
)
from app.repository.audit_repo import AuditLogRepository
from app.repository.patient_repo import PatientRepository
from app.services.admin_service import AdminService
from app.services.patient_service import PatientService

router = APIRouter(prefix="/admin", tags=["admin"])


class AdminVerifyRequest(BaseModel):
    """Admin decision payload for verifying a clinician review."""

    review_status: Literal["verified", "rejected"]


@router.get("/reviews", summary="List de-identified clinician reviews for admin verification")
async def list_admin_reviews(
    request: Request,
    specialty: str | None = Query(default=None),
    review_status: str | None = Query(default=None),
    admin_user: dict[str, Any] = Depends(get_authenticated_admin),
    db: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    """Return de-identified Cardiology and Pulmonology clinician reviews (no patient PII)."""
    _ = admin_user
    items = await AdminService(db).list_reviews(
        specialty=specialty, review_status=review_status
    )
    return {
        "status": "success",
        "data": items,
        "total": len(items),
        "meta": {"request_id": get_request_id(request)},
    }


@router.post(
    "/reviews/{specialty}/{feedback_id}/verify",
    summary="Verify or reject a clinician review and store verified items for future retraining",
)
async def verify_admin_review(
    specialty: str,
    feedback_id: str,
    body: AdminVerifyRequest,
    request: Request,
    admin_user: dict[str, Any] = Depends(get_authenticated_admin),
    db: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    """Verify or reject feedback; verified items are persisted in the de-identified training queue."""
    updated = await AdminService(db).verify_review(
        specialty=specialty,
        feedback_id=feedback_id,
        review_status=body.review_status,
        admin_user=admin_user,
        ip_address=request.client.host if request.client else None,
    )
    return {
        "status": "success",
        "data": updated,
        "meta": {"request_id": get_request_id(request)},
    }


@router.get(
    "/training-data",
    summary="List verified de-identified reviews stored for future model retraining",
)
async def list_admin_training_data(
    request: Request,
    admin_user: dict[str, Any] = Depends(get_authenticated_admin),
    db: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    """Return verified training queue entries across specialties (strictly stripped of patient PII)."""
    _ = admin_user
    payload = await AdminService(db).list_training_data()
    return {
        "status": "success",
        "data": payload,
        "meta": {"request_id": get_request_id(request)},
    }


@router.get(
    "/patients",
    summary="List registered patients for Admin directory maintenance",
)
async def list_admin_patients(
    request: Request,
    search: str | None = Query(default=None, description="Search by name or PAT-code"),
    limit: int = Query(default=100, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    admin_user: dict[str, Any] = Depends(get_authenticated_admin),
    db: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    """List patient directory records (strictly Admin-only; separated from AI reviews/training queues)."""
    _ = admin_user
    patients, total = await PatientService(PatientRepository(db)).list_patients(
        limit=limit, offset=offset, search=search
    )
    return {
        "status": "success",
        "data": patients,
        "total": total,
        "meta": {"request_id": get_request_id(request)},
    }


@router.put(
    "/patients/{patient_id}",
    summary="Update patient record details as Admin",
)
async def update_admin_patient(
    patient_id: str,
    body: PatientUpdate,
    request: Request,
    admin_user: dict[str, Any] = Depends(get_authenticated_admin),
    db: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    """Update registered patient demographics or clinical history (Admin-only)."""
    service = PatientService(PatientRepository(db))
    try:
        updated = await service.update_patient(
            patient_id, body.model_dump(exclude_unset=True)
        )
    except ValueError as exc:
        raise InputValidationError(str(exc)) from exc

    if not updated:
        raise ResourceNotFoundError(f"Patient '{patient_id}' not found.")

    await AuditLogRepository(db).create(
        {
            "user_id": admin_user["id"],
            "action": "admin_patient_updated",
            "entity_type": "patient",
            "entity_id": patient_id,
            "ip_address": request.client.host if request.client else None,
        }
    )
    return {
        "status": "success",
        "data": updated,
        "meta": {"request_id": get_request_id(request)},
    }


@router.delete(
    "/patients/{patient_id}",
    summary="Delete a patient and cascade-delete linked clinical records",
)
async def delete_admin_patient(
    patient_id: str,
    request: Request,
    admin_user: dict[str, Any] = Depends(get_authenticated_admin),
    db: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    """Delete a patient record and cascade-remove linked assessments, feedback, and reports (Admin-only)."""
    deleted = await PatientService(PatientRepository(db)).delete_patient(patient_id)
    if not deleted:
        raise ResourceNotFoundError(f"Patient '{patient_id}' not found.")

    await AuditLogRepository(db).create(
        {
            "user_id": admin_user["id"],
            "action": "admin_patient_deleted",
            "entity_type": "patient",
            "entity_id": patient_id,
            "ip_address": request.client.host if request.client else None,
        }
    )
    return {
        "status": "success",
        "data": deleted,
        "meta": {"request_id": get_request_id(request)},
    }


@router.get("/doctors", summary="List all doctor accounts and active clinical departments")
async def list_admin_doctors(
    request: Request,
    admin_user: dict[str, Any] = Depends(get_authenticated_admin),
    db: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    """Return managed doctor accounts for the Admin Portal."""
    _ = admin_user
    data = await AdminService(db).list_doctors()
    return {
        "status": "success",
        "data": data["items"],
        "enabled_departments": data["enabled_departments"],
        "total": len(data["items"]),
        "meta": {"request_id": get_request_id(request)},
    }


@router.post("/doctors", summary="Create a doctor account (Admin only)")
async def create_admin_doctor(
    body: AdminCreateDoctorRequest,
    request: Request,
    admin_user: dict[str, Any] = Depends(get_authenticated_admin),
    db: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    """Create a doctor account assigned to a department with optional additional authorizations."""
    try:
        doctor = await AdminService(db).create_doctor(
            name=body.name,
            email=body.email,
            password=body.password,
            department=body.department,
            authorized_departments=body.authorized_departments,
            registration_number=body.registration_number,
            phone=body.phone,
            admin_user=admin_user,
            ip_address=request.client.host if request.client else None,
        )
    except ValueError as e:
        raise InputValidationError(str(e))

    return {
        "status": "success",
        "data": doctor,
        "meta": {"request_id": get_request_id(request)},
    }


@router.get("/assistants", summary="List all department assistant accounts")
async def list_admin_assistants(
    request: Request,
    admin_user: dict[str, Any] = Depends(get_authenticated_admin),
    db: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    """Return managed department assistant accounts for the Admin Portal."""
    _ = admin_user
    data = await AdminService(db).list_assistants()
    return {
        "status": "success",
        "data": data["items"],
        "enabled_departments": data["enabled_departments"],
        "total": len(data["items"]),
        "meta": {"request_id": get_request_id(request)},
    }


@router.post("/assistants", summary="Create a department assistant account (Admin only)")
async def create_admin_assistant(
    body: AdminCreateAssistantRequest,
    request: Request,
    admin_user: dict[str, Any] = Depends(get_authenticated_admin),
    db: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    """Create a department assistant account assigned to an active department."""
    try:
        assistant = await AdminService(db).create_assistant(
            name=body.name,
            email=body.email,
            password=body.password,
            department=body.department,
            registration_number=body.registration_number,
            phone=body.phone,
            admin_user=admin_user,
            ip_address=request.client.host if request.client else None,
        )
    except ValueError as e:
        raise InputValidationError(str(e))

    return {
        "status": "success",
        "data": assistant,
        "meta": {"request_id": get_request_id(request)},
    }


@router.put(
    "/assistants/{user_id}/department",
    summary="Assign or reassign a department assistant's department (Admin only)",
)
async def assign_assistant_department(
    user_id: str,
    body: AssignDepartmentRequest,
    request: Request,
    admin_user: dict[str, Any] = Depends(get_authenticated_admin),
    db: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    """Assign or reassign an assistant account to a valid enabled clinical department."""
    try:
        updated = await AdminService(db).assign_assistant_department(
            user_id=user_id,
            department=body.department,
            admin_user=admin_user,
            ip_address=request.client.host if request.client else None,
        )
    except LookupError as e:
        raise ResourceNotFoundError(str(e))
    except ValueError as e:
        raise InputValidationError(str(e))

    return {
        "status": "success",
        "data": updated,
        "meta": {"request_id": get_request_id(request)},
    }


@router.patch(
    "/users/{user_id}/password",
    summary="Reset a Doctor or Department Assistant password (Admin only)",
)
async def reset_admin_user_password(
    user_id: str,
    body: AdminResetPasswordRequest,
    request: Request,
    admin_user: dict[str, Any] = Depends(get_authenticated_admin),
    db: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    """Reset a Doctor or Assistant password and invalidate existing JWT sessions."""
    result = await AdminService(db).reset_user_password(
        user_id=user_id,
        new_password=body.new_password,
        confirm_password=body.confirm_password,
        admin_user=admin_user,
        ip_address=request.client.host if request.client else None,
    )
    return {
        "status": "success",
        "data": result,
        "meta": {"request_id": get_request_id(request)},
    }
