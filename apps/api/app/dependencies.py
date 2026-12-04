"""FastAPI dependency injection providers.

Contains shared dependencies used across routes.
"""
import logging
from collections.abc import AsyncGenerator

from fastapi import Request
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import async_session_factory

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
