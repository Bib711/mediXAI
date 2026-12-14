"""API routes for authentication — login & register."""
import logging
from typing import Any

from fastapi import APIRouter, Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.errors import InputValidationError
from app.dependencies import get_authenticated_user, get_db, get_request_id
from app.domain.schemas import LoginRequest, RegisterRequest
from app.services.auth_service import AuthService

logger = logging.getLogger("medixai")

router = APIRouter(prefix="/auth", tags=["authentication"])


@router.post("/register", summary="Register a new user")
async def register(
    body: RegisterRequest,
    request: Request,
    db: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    """Register a new doctor or admin user."""
    request_id = get_request_id(request)
    service = AuthService(db)

    try:
        user = await service.register(
            name=body.name,
            email=body.email,
            password=body.password,
            role=body.role,
            department=body.department,
            phone=body.phone,
        )
    except ValueError as e:
        raise InputValidationError(str(e))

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
