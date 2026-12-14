"""FastAPI dependency injection providers.

Contains shared dependencies used across routes.
"""
import logging
from collections.abc import AsyncGenerator

from fastapi import Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.errors import UnauthorizedError
from app.database import async_session_factory
from app.services.auth_service import AuthService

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


def get_current_user() -> dict:
    """Return a fixed demo user.
    
    This is a placeholder for future RBAC integration.
    The seam is here so we can swap in real auth (JWT, OAuth, etc.)
    without changing route signatures.
    """
    return {
        "id": "demo-doctor",
        "role": "doctor",
        "display_name": "Dr. Demo",
    }


async def _resolve_user_from_auth_header(
    auth_header: str | None,
    db: AsyncSession,
    *,
    required: bool,
) -> dict | None:
    """Validate an ``Authorization: Bearer <token>`` header against active DB users."""
    if not auth_header:
        if required:
            raise UnauthorizedError("Clinician authentication is required.")
        return None

    scheme, _, token = auth_header.strip().partition(" ")
    if scheme.lower() != "bearer" or not token.strip():
        raise UnauthorizedError("Invalid authorization scheme; Bearer token required.")

    raw_token = token.strip()
    if not raw_token.startswith("demo-token-") or len(raw_token) <= len("demo-token-"):
        raise UnauthorizedError("Invalid or unrecognized clinician token.")

    user_id = raw_token[len("demo-token-") :]
    user = await AuthService(db).get_user_by_id(user_id)
    if user is None or not user.is_active:
        raise UnauthorizedError("Authenticated reviewer account is invalid or inactive.")
    if user.role not in {"doctor", "clinician", "admin"}:
        raise UnauthorizedError("Reviewer role is not authorized for clinical feedback.")

    return {
        "id": user.user_id,
        "role": user.role,
        "display_name": user.name,
    }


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
