"""API routes for Pulmonology chest X-ray research demo inference."""
import asyncio
import logging
import time
from typing import Any

from fastapi import APIRouter, Depends, File, Query, Request, UploadFile
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.core.errors import (
    ForbiddenError,
    MediXAIError,
    ModelNotAvailableError,
    PredictionError,
    ResourceNotFoundError,
    UnauthorizedError,
)
from app.core.registry import registry
from app.dependencies import (
    enforce_doctor_department,
    get_authenticated_reviewer,
    get_current_user,
    get_db,
    get_optional_authenticated_reviewer,
    get_request_id,
)
from app.repository.assessment_repo import AssessmentRepository
from app.repository.audit_repo import AuditLogRepository
from app.repository.model_repo import ModelRepository
from app.repository.patient_repo import PatientRepository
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
    summary="Run Pulmonology chest X-ray inference (ephemeral by default, or persisted for Doctor Portal when patient_id is provided)",
)
async def predict_pulmonology_image(
    request: Request,
    explain: bool = False,
    patient_id: str | None = Query(
        default=None,
        description="Optional patient ID to save this Pulmonology assessment in the Doctor Portal.",
    ),
    file: UploadFile = File(
        ...,
        description="Chest X-ray image file in JPEG (.jpg, .jpeg) or PNG (.png) format.",
    ),
    optional_reviewer: dict[str, Any] | None = Depends(get_optional_authenticated_reviewer),
    current_user: dict[str, Any] = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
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

    enforce_doctor_department(current_user, "pulmonology", allow_admin=False)

    cleaned_patient_id = patient_id.strip() if patient_id else None
    linked_patient = None
    if cleaned_patient_id:
        linked_patient = await PatientRepository(db).get_by_id(cleaned_patient_id)
        if linked_patient is None:
            raise ResourceNotFoundError(f"Patient '{cleaned_patient_id}' not found.")
        if (
            linked_patient.department
            and linked_patient.department.strip().lower() != "pulmonology"
        ):
            raise ForbiddenError(
                f"Patient '{cleaned_patient_id}' belongs to '{linked_patient.department}' "
                "and cannot be linked to a Pulmonology assessment."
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
        reviewer_id=optional_reviewer["id"] if optional_reviewer else current_user["id"],
    )
    result["review_id"] = ticket.review_id

    if linked_patient is not None:
        summary = result.get("summary") or {}
        ranked = result.get("ranked_scores") or result.get("scores") or []
        top_finding = summary.get("top_finding") or (ranked[0] if ranked else {})
        top_label = str(top_finding.get("display_name") or "Chest X-ray Analysis")
        top_score = float(top_finding.get("calibrated_score") or 0.0)
        positive_hits = [s for s in ranked if s.get("above_frozen_threshold")]

        db_model = await ModelRepository(db).get_by_specialty("pulmonology")
        version_id = None
        if db_model and db_model.versions:
            matched = [v for v in db_model.versions if v.version_number == result.get("model_version")]
            version_id = matched[0].model_version_id if matched else db_model.versions[0].model_version_id

        class_probs = {
            str(s["display_name"]): round(
                max(0.0, min(1.0, float(s["calibrated_score"]))), 4
            )
            for s in ranked[:5]
        }
        threshold = float(top_finding.get("frozen_threshold") or 0.5)
        input_summary = {
            "Modality": "Chest X-ray",
            "Top Finding": f"{top_label} ({round(top_score * 100.0, 1)}%)",
            "Positive Threshold Hits": len(positive_hits),
            "Evaluation Model": str(result.get("model_version") or "DenseNet121"),
        }
        assessment_repo = AssessmentRepository(db)
        saved_assessment = await assessment_repo.create(
            {
                "patient_id": linked_patient.patient_id,
                "doctor_id": current_user["id"],
                "specialty": "pulmonology",
                "input_type": "image",
                "model_version_id": version_id,
                "input_summary": input_summary,
                "prediction": (
                    f"{top_label} (Elevated Score)" if len(positive_hits) > 0 else f"Below Threshold ({top_label})"
                ),
                "prediction_class": 1 if len(positive_hits) > 0 else 0,
                "probability": round(max(0.0, min(1.0, top_score)), 4),
                "class_probabilities": class_probs,
                "low_confidence_flag": top_score < threshold,
                "flag_threshold": threshold,
            }
        )
        contributions = [
            {
                "feature": str(s["label_id"]),
                "display_name": str(s["display_name"]),
                "value": round(float(s["calibrated_score"]), 4),
                "direction": "positive" if s.get("above_frozen_threshold") else "negative",
            }
            for s in ranked[:8]
        ]
        positive_names = ", ".join(str(s["display_name"]) for s in positive_hits[:4])
        exp_text = (
            f"Top chest X-ray calibrated signal: {top_label} ({round(top_score * 100.0, 1)}%). "
            + (
                f"Findings above operating threshold: {positive_names}."
                if positive_names
                else "No thoracic findings exceeded their operating threshold."
            )
        )
        await assessment_repo.save_explanation(
            {
                "assessment_id": saved_assessment.assessment_id,
                "method": "gradcam_lime" if explain else "calibrated_scores",
                "feature_contributions": contributions,
                "explanation_text": exp_text,
            }
        )
        await AuditLogRepository(db).create(
            {
                "user_id": current_user["id"],
                "action": "pulmonology_assessment_saved",
                "entity_type": "assessment",
                "entity_id": saved_assessment.assessment_id,
                "ip_address": request.client.host if request.client else None,
            }
        )
        result["assessment_id"] = saved_assessment.assessment_id
        result["patient"] = {
            "patient_id": linked_patient.patient_id,
            "patient_code": linked_patient.patient_code,
            "name": linked_patient.name,
            "gender": linked_patient.gender,
        }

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
    if user is None:
        user = await AuthService(db).seed_demo_user()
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
    enforce_doctor_department(reviewer, "pulmonology", allow_admin=False)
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
    enforce_doctor_department(reviewer, "pulmonology", allow_admin=False)
    service = PulmonologyFeedbackService(db)
    saved = service.get_feedback_for_review(review_id)
    return {
        "status": "success",
        "data": saved,
        "meta": {"request_id": get_request_id(request)},
    }
