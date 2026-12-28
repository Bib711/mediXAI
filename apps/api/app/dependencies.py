"""FastAPI dependency injection providers.

Contains shared dependencies used across routes.
"""
import logging
from collections.abc import AsyncGenerator

import jwt
from fastapi import Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.core.errors import ForbiddenError, UnauthorizedError
from app.database import async_session_factory
from app.services.auth_service import AuthService, decode_access_token

logger = logging.getLogger("medixai")


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    """Yield an async database session. Auto-closes after request."""
    async with async_session_factory() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise


async def get_current_user(
    request: Request,
    db: AsyncSession = Depends(get_db),
) -> dict:
    """Resolve authenticated Bearer user; allow dev fallback strictly outside production."""
    auth_header = request.headers.get("Authorization")
    if auth_header:
        resolved = await _resolve_user_from_auth_header(auth_header, db, required=True)
        assert resolved is not None
        return resolved

    if get_settings().is_production:
        raise UnauthorizedError("Authentication is required.")

    return {
        "id": "demo-doctor",
        "role": "doctor",
        "display_name": "Dr. Demo",
        "department": None,
        "authorized_departments": [],
        "department_confirmed": True,
        "registration_number": None,
        "is_fallback": True,
    }


async def _resolve_user_from_auth_header(
    auth_header: str | None,
    db: AsyncSession,
    *,
    required: bool,
) -> dict | None:
    """Validate an ``Authorization: Bearer <token>`` header (JWT; legacy demo token in dev only)."""
    if not auth_header:
        if required:
            raise UnauthorizedError("Clinician authentication is required.")
        return None

    scheme, _, token = auth_header.strip().partition(" ")
    if scheme.lower() != "bearer" or not token.strip():
        raise UnauthorizedError("Invalid authorization scheme; Bearer token required.")

    raw_token = token.strip()
    user_id: str | None = None
    settings = get_settings()

    token_version_claim: int | None = None
    is_demo_token = False
    if raw_token.startswith("demo-token-"):
        if settings.is_production:
            raise UnauthorizedError("Demo tokens are rejected in production mode.")
        if len(raw_token) <= len("demo-token-"):
            raise UnauthorizedError("Invalid or unrecognized clinician token.")
        user_id = raw_token[len("demo-token-") :]
        is_demo_token = True
    else:
        try:
            claims = decode_access_token(raw_token)
            user_id = str(claims.get("sub") or "").strip() or None
            raw_tv = claims.get("tv")
            if raw_tv is None:
                token_version_claim = 1
            elif isinstance(raw_tv, bool) or not isinstance(raw_tv, int):
                raise UnauthorizedError("Invalid authentication token version.")
            else:
                token_version_claim = raw_tv
        except jwt.ExpiredSignatureError as exc:
            raise UnauthorizedError("Authentication token has expired.") from exc
        except jwt.PyJWTError as exc:
            raise UnauthorizedError("Invalid authentication token.") from exc

    if not user_id:
        raise UnauthorizedError("Invalid authentication token.")

    user = await AuthService(db).get_user_by_id(user_id)
    if user is None or not user.is_active:
        raise UnauthorizedError("Authenticated reviewer account is invalid or inactive.")
    current_tv = int(getattr(user, "token_version", 1) or 1)
    if is_demo_token and current_tv > 1:
        raise UnauthorizedError(
            "Session has been invalidated due to a password reset. Please sign in again."
        )
    if not is_demo_token and token_version_claim != current_tv:
        raise UnauthorizedError(
            "Session has been invalidated due to a password reset. Please sign in again."
        )
    if user.role not in {"doctor", "clinician", "assistant", "admin"}:
        raise ForbiddenError("Account role is not authorized for platform access.")

    is_clinical_staff = user.role in {"doctor", "clinician", "assistant"}
    return {
        "id": user.user_id,
        "role": user.role,
        "display_name": user.name,
        "department": (
            user.department.strip().lower()
            if (is_clinical_staff and user.department)
            else user.department
        ),
        "authorized_departments": (
            AuthService.get_user_authorized_departments(user)
            if is_clinical_staff
            else []
        ),
        "department_confirmed": bool(
            True if user.department_confirmed is None else user.department_confirmed
        ),
        "registration_number": user.registration_number,
        "is_fallback": False,
    }


async def get_optional_authenticated_user(
    request: Request,
    db: AsyncSession = Depends(get_db),
) -> dict | None:
    """Return authenticated user when Authorization header is provided, else None."""
    auth_header = request.headers.get("Authorization")
    if not auth_header:
        return None
    resolved = await _resolve_user_from_auth_header(auth_header, db, required=True)
    return resolved


def enforce_doctor_department(
    user: dict | None,
    specialty: str | None = None,
    *,
    allow_admin: bool = False,
) -> str | None:
    """Enforce clinician role & active-department access for assessments and XAI routes.

    Unauthenticated fallback requests (used only by legacy unit/fixture tests
    without an Authorization header) are passed through cleanly. Department assistants
    are explicitly forbidden (403) from clinical predictions, assessments, and feedback.
    """
    if user is None or user.get("is_fallback"):
        if get_settings().is_production:
            raise UnauthorizedError("Authentication is required.")
        return None

    role = (user.get("role") or "").lower()
    if role == "assistant":
        raise ForbiddenError(
            "Department assistants manage patient intake only and cannot run assessments, "
            "predictions, or submit clinician feedback."
        )
    if role == "admin":
        if allow_admin:
            return None
        raise ForbiddenError(
            "Administrator accounts are separate from clinical workspaces."
        )

    if not user.get("department_confirmed", True):
        raise ForbiddenError(
            "Department confirmation required before accessing clinical workspaces."
        )

    active_department = (user.get("department") or "").strip().lower()
    if not active_department:
        raise ForbiddenError("No clinical department is assigned to this account.")

    if specialty is not None and specialty.strip().lower() != active_department:
        raise ForbiddenError(
            f"Access restricted: your active department is '{active_department}', "
            f"not '{specialty.strip().lower()}'."
        )

    return active_department


def enforce_patient_department(
    user: dict | None,
    target_department: str | None = None,
    *,
    allow_admin: bool = True,
) -> str | None:
    """Enforce server-side department isolation for patient intake & report APIs.

    Allows authenticated confirmed doctors and assigned assistants within their own
    server-side department; admins retain oversight access when ``allow_admin=True``;
    unauthenticated fixture fallback calls pass through for legacy tests.
    """
    if user is None or user.get("is_fallback"):
        if get_settings().is_production:
            raise UnauthorizedError("Authentication is required.")
        return None

    role = (user.get("role") or "").lower()
    if role == "admin":
        if allow_admin:
            return None
        raise ForbiddenError("Administrator accounts cannot submit clinical patient data.")
    if role not in {"doctor", "clinician", "assistant"}:
        raise ForbiddenError("Clinical staff or assistant credentials required.")

    if role in {"doctor", "clinician"} and not user.get("department_confirmed", True):
        raise ForbiddenError(
            "Department confirmation required before accessing patient records."
        )

    active_department = (user.get("department") or "").strip().lower()
    if not active_department:
        raise ForbiddenError("No clinical department is assigned to this account.")

    if target_department is not None:
        normalized_target = target_department.strip().lower()
        if normalized_target != active_department:
            raise ForbiddenError(
                f"Access restricted: your account is assigned to '{active_department}' "
                f"and cannot access '{normalized_target or 'unassigned'}' department patients."
            )

    return active_department


async def get_authenticated_reviewer(
    request: Request,
    db: AsyncSession = Depends(get_db),
) -> dict:
    """Strictly authenticate a clinician reviewer via Bearer token."""
    reviewer = await _resolve_user_from_auth_header(
        request.headers.get("Authorization"),
        db,
        required=True,
    )
    assert reviewer is not None
    if (reviewer.get("role") or "").lower() not in {"doctor", "clinician", "admin"}:
        raise ForbiddenError(
            "Clinician reviewer privileges required; department assistants cannot submit clinician feedback."
        )
    return reviewer


async def get_optional_authenticated_reviewer(
    request: Request,
    db: AsyncSession = Depends(get_db),
) -> dict | None:
    """Optionally authenticate a clinician if an Authorization header is present."""
    auth_header = request.headers.get("Authorization")
    if not auth_header:
        return None
    try:
        return await _resolve_user_from_auth_header(auth_header, db, required=False)
    except UnauthorizedError:
        return None


async def get_authenticated_user(
    request: Request,
    db: AsyncSession = Depends(get_db),
) -> dict:
    """Strictly require an authenticated active user (doctor, clinician, or admin)."""
    user = await _resolve_user_from_auth_header(
        request.headers.get("Authorization"),
        db,
        required=True,
    )
    assert user is not None
    return user


async def get_authenticated_admin(
    request: Request,
    db: AsyncSession = Depends(get_db),
) -> dict:
    """Strictly require an authenticated user with the 'admin' role."""
    user = await _resolve_user_from_auth_header(
        request.headers.get("Authorization"),
        db,
        required=True,
    )
    assert user is not None
    if user["role"] != "admin":
        raise ForbiddenError("Administrator credentials required to access this resource.")
    return user


def get_request_id(request: Request) -> str | None:
    """Extract request_id from request state."""
    return getattr(request.state, "request_id", None)


async def emit_audit_event(
    event_type: str,
    details: dict,
    user: dict | None = None,
    request_id: str | None = None,
) -> None:
    """Log an audit event.
    
    Currently logs to structured logger. Future: persist to an audit_events table.
    This seam ensures audit capture is wired from day one.
    """
    # WARNING: Never log patient data or PII here
    logger.info(
        f"AUDIT | {event_type} | user={user.get('id') if user else 'anonymous'} | "
        f"request_id={request_id} | {details}"
    )
