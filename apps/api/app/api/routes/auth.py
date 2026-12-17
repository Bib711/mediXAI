"""API routes for authentication — login, admin-managed registration, and department confirmation."""
import logging
from typing import Any

from fastapi import APIRouter, Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.errors import ForbiddenError, InputValidationError
from app.dependencies import (
    get_authenticated_admin,
    get_authenticated_user,
    get_db,
    get_request_id,
)
from app.domain.schemas import (
    ConfirmDepartmentRequest,
    LoginRequest,
    RegisterRequest,
)
from app.repository.audit_repo import AuditLogRepository
from app.services.auth_service import AuthService, get_demo_accounts_payload

logger = logging.getLogger("medixai")

router = APIRouter(prefix="/auth", tags=["authentication"])


@router.post("/register", summary="Register a new user (Admin only)")
async def register(
    body: RegisterRequest,
    request: Request,
    admin_user: dict[str, Any] = Depends(get_authenticated_admin),
    db: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    """Create a new doctor or admin user. Requires administrator authentication."""
    request_id = get_request_id(request)
    service = AuthService(db)

    try:
        user = await service.register(
            name=body.name,
            email=body.email,
            password=body.password,
            role=body.role,
            department=body.department,
            authorized_departments=body.authorized_departments,
            registration_number=body.registration_number,
            phone=body.phone,
            department_confirmed=False if body.role == "doctor" else True,
        )
    except ValueError as e:
        raise InputValidationError(str(e))

    await AuditLogRepository(db).create(
        {
            "user_id": admin_user["id"],
            "action": "admin_user_registered",
            "entity_type": "user",
            "entity_id": user["user_id"],
            "ip_address": request.client.host if request.client else None,
        }
    )

    return {"status": "success", "data": user, "meta": {"request_id": request_id}}


@router.post("/login", summary="Login")
async def login(
    body: LoginRequest,
    request: Request,
    db: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    """Authenticate and return user info + token."""
    request_id = get_request_id(request)
    service = AuthService(db)

    try:
        result = await service.login(email=body.email, password=body.password)
    except ValueError as e:
        raise InputValidationError(str(e))

    return {"status": "success", "data": result, "meta": {"request_id": request_id}}


@router.post("/confirm-department", summary="Confirm or select doctor active department on setup")
async def confirm_department(
    body: ConfirmDepartmentRequest,
    request: Request,
    current_user: dict[str, Any] = Depends(get_authenticated_user),
    db: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    """Confirm assigned department or select an authorized department for the signed-in doctor."""
    service = AuthService(db)
    try:
        user = await service.confirm_department(
            user_id=current_user["id"],
            department=body.department,
        )
    except PermissionError as e:
        raise ForbiddenError(str(e))
    except ValueError as e:
        raise InputValidationError(str(e))

    await AuditLogRepository(db).create(
        {
            "user_id": current_user["id"],
            "action": "doctor_department_confirmed",
            "entity_type": "user",
            "entity_id": current_user["id"],
            "ip_address": request.client.host if request.client else None,
        }
    )

    return {
        "status": "success",
        "data": user,
        "meta": {"request_id": get_request_id(request)},
    }


@router.get("/demo-accounts", summary="Get labeled demo login credentials in demo mode")
async def get_demo_accounts(request: Request) -> dict[str, Any]:
    """Return seeded per-department demo logins strictly when demo mode is enabled."""
    return {
        "status": "success",
        "data": get_demo_accounts_payload(),
        "meta": {"request_id": get_request_id(request)},
    }


@router.get("/me", summary="Get currently authenticated user profile")
async def get_me(
    request: Request,
    current_user: dict[str, Any] = Depends(get_authenticated_user),
    db: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    """Return profile details for the active Bearer-authenticated user."""
    user = await AuthService(db).get_user_by_id(current_user["id"])
    return {
        "status": "success",
        "data": (
            AuthService._user_to_dict(user)
            if user is not None
            else {
                "user_id": current_user["id"],
                "name": current_user["display_name"],
                "role": current_user["role"],
                "is_active": True,
            }
        ),
        "meta": {"request_id": get_request_id(request)},
    }
