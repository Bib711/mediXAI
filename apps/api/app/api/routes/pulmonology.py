"""API routes for Pulmonology chest X-ray research demo inference."""
import asyncio
import logging
import time
from typing import Any

from fastapi import APIRouter, Depends, File, Request, UploadFile
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.core.errors import (
    MediXAIError,
    ModelNotAvailableError,
    PredictionError,
    UnauthorizedError,
)
from app.core.registry import registry
from app.dependencies import (
    get_authenticated_reviewer,
    get_db,
    get_optional_authenticated_reviewer,
    get_request_id,
)
from app.services.auth_service import AuthService
from app.services.pulmonology_feedback_service import (
    PulmonologyFeedbackRequest,
    PulmonologyFeedbackService,
)
from app.specialties.pulmonology.review_store import get_pulmonology_ticket_store
from app.specialties.pulmonology.validator import validate_cxr_upload

logger = logging.getLogger("medixai")

router = APIRouter(prefix="/specialties/pulmonology", tags=["pulmonology"])


@router.post(
    "/predict-image",
    summary="Run ephemeral Pulmonology research demo inference on a chest X-ray image",
)
async def predict_pulmonology_image(
    request: Request,
    explain: bool = False,
    file: UploadFile = File(
        ...,
        description="Chest X-ray image file in JPEG (.jpg, .jpeg) or PNG (.png) format.",
    ),
    optional_reviewer: dict[str, Any] | None = Depends(get_optional_authenticated_reviewer),
) -> dict[str, Any]:
    """Validate and infer calibrated research scores for a chest X-ray without logging or persistence."""
    request_id = get_request_id(request)
    settings = get_settings()

    if not settings.pulmonology_demo_enabled:
        raise ModelNotAvailableError(
            "pulmonology",
            "Pulmonology research demo is disabled. Enable MEDIXAI_PULMONOLOGY_DEMO_ENABLED=true locally to use it.",
        )

    if not registry.has("pulmonology"):
        raise ModelNotAvailableError(
            "pulmonology",
            "Pulmonology model is not loaded.",
        )

    from app.specialties.pulmonology.module import PulmonologyModule

    module = registry.get("pulmonology")
    if not isinstance(module, PulmonologyModule):
        raise ModelNotAvailableError(
            "pulmonology",
            "Registered pulmonology module does not support image inference.",
        )

    start_time = time.perf_counter()
    try:
        payload = await file.read()
    finally:
        await file.close()

    detected_mime = validate_cxr_upload(file.filename, payload)

    try:
        if explain:
            result = await asyncio.to_thread(module.predict_image_bytes, payload, explain=True)
        else:
            result = await asyncio.to_thread(module.predict_image_bytes, payload)
    except MediXAIError:
        raise
    except Exception as exc:
        logger.error(
            "Pulmonology demo inference error",
            extra={"request_id": request_id},
        )
        raise PredictionError("Pulmonology image inference failed.") from exc

    processing_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
    ticket = get_pulmonology_ticket_store().issue_from_prediction(
        result,
        reviewer_id=optional_reviewer["id"] if optional_reviewer else None,
    )
    result["review_id"] = ticket.review_id

    # Log strictly operational telemetry; never log filenames, bytes, pixels, or patient identifiers.
    logger.info(
        "Pulmonology demo inference completed: mime=%s labels=%d elapsed_ms=%.1f",
        detected_mime,
        len(result["scores"]),
        processing_ms,
        extra={"request_id": request_id},
    )

    return {
        "status": "success",
        "data": result,
        "meta": {
            "request_id": request_id,
            "model_version": result["model_version"],
            "device": result["device"],
            "processing_time_ms": processing_ms,
        },
    }


@router.post(
    "/demo-session",
    summary="Obtain active local demo clinician session token (development only)",
)
async def create_pulmonology_demo_session(
    request: Request,
    db: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    """Issue a Bearer token for the seeded local demo clinician in development mode only."""
    settings = get_settings()
    if settings.environment != "development":
        raise UnauthorizedError("Demo reviewer session is disabled outside development mode.")

    user = await AuthService(db).get_user_by_id("demo-doctor")
    if user is None or not user.is_active:
        raise UnauthorizedError("Demo clinician account is unavailable.")

    return {
        "status": "success",
        "data": {
            "user": {
                "user_id": user.user_id,
                "name": user.name,
                "email": user.email,
                "role": user.role,
            },
            "token": f"demo-token-{user.user_id}",
        },
        "meta": {"request_id": get_request_id(request)},
    }


@router.post(
    "/feedback",
    summary="Submit authenticated clinician review for an ephemeral Pulmonology inference",
)
async def submit_pulmonology_feedback(
    payload: PulmonologyFeedbackRequest,
    request: Request,
    reviewer: dict[str, Any] = Depends(get_authenticated_reviewer),
    db: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    """Persist clinician review bound server-side to the exact inference ticket and reviewer."""
    service = PulmonologyFeedbackService(db)
    saved = await service.submit_feedback(
        payload,
        reviewer=reviewer,
        ip_address=request.client.host if request.client else None,
    )
    return {
        "status": "success",
        "data": saved,
        "meta": {"request_id": get_request_id(request)},
    }


@router.get(
    "/feedback/{review_id}",
    summary="Fetch recorded Pulmonology clinician review by opaque review ID",
)
async def get_pulmonology_feedback(
    review_id: str,
    request: Request,
    reviewer: dict[str, Any] = Depends(get_authenticated_reviewer),
    db: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    """Return the persisted clinician review for ``review_id`` (authenticated clinicians only)."""
    _ = reviewer  # Enforces authentication
    service = PulmonologyFeedbackService(db)
    saved = service.get_feedback_for_review(review_id)
    return {
        "status": "success",
        "data": saved,
        "meta": {"request_id": get_request_id(request)},
    }
