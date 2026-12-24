"""API routes for Osteology limb X-ray research demo inference."""
import asyncio
import logging
import time
from typing import Any

from fastapi import APIRouter, Depends, File, Query, Request, UploadFile
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.core.errors import (
    MediXAIError,
    ModelNotAvailableError,
    PredictionError,
    ResourceNotFoundError,
)
from app.core.registry import registry
from app.dependencies import (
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
from app.services.osteology_feedback_service import (
    OsteologyFeedbackRequest,
    OsteologyFeedbackService,
)
from app.specialties.osteology.review_store import get_osteology_ticket_store
from app.specialties.osteology.validator import (
    inspect_xray_quality,
    validate_osteology_upload,
)

logger = logging.getLogger("medixai")

router = APIRouter(prefix="/specialties/osteology", tags=["osteology"])


@router.post(
    "/predict-image",
    summary="Run Osteology limb X-ray inference (fracture, knee_oa, bone_tumor, or all)",
)
async def predict_osteology_image(
    request: Request,
    task: str = Query(
        default="fracture",
        description="Assessment task to run: 'fracture', 'knee_oa', 'bone_tumor', or 'all'.",
    ),
    explain: bool = Query(
        default=True,
        description="Compute Grad-CAM and superpixel LIME overlays.",
    ),
    patient_id: str | None = Query(
        default=None,
        description="Optional patient ID to save this Osteology assessment in the Doctor Portal.",
    ),
    file: UploadFile = File(
        ...,
        description="Limb/joint X-ray image file in JPEG (.jpg, .jpeg) or PNG (.png) format.",
    ),
    optional_reviewer: dict[str, Any] | None = Depends(get_optional_authenticated_reviewer),
    current_user: dict[str, Any] = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    """Validate and infer research scores + Grad-CAM/LIME for a limb or joint radiograph."""
    request_id = get_request_id(request)
    settings = get_settings()

    if not settings.osteology_demo_enabled:
        raise ModelNotAvailableError(
            "osteology",
            "Osteology research demo is disabled. Enable MEDIXAI_OSTEOLOGY_DEMO_ENABLED=true locally to use it.",
        )

    if not registry.has("osteology"):
        raise ModelNotAvailableError(
            "osteology",
            "Osteology model suite is not loaded.",
        )

    cleaned_patient_id = patient_id.strip() if patient_id else None
    linked_patient = None
    if cleaned_patient_id:
        linked_patient = await PatientRepository(db).get_by_id(cleaned_patient_id)
        if linked_patient is None:
            raise ResourceNotFoundError(f"Patient '{cleaned_patient_id}' not found.")

    from app.specialties.osteology.module import OsteologyModule

    module = registry.get("osteology")
    if not isinstance(module, OsteologyModule):
        raise ModelNotAvailableError(
            "osteology",
            "Registered osteology module does not support image inference.",
        )

    start_time = time.perf_counter()
    try:
        payload = await file.read()
    finally:
        await file.close()

    detected_mime = validate_osteology_upload(file.filename, payload)
    image_quality = inspect_xray_quality(payload)

    try:
        result = await asyncio.to_thread(
            module.predict_image_bytes,
            payload,
            task=task,
            explain=explain,
        )
    except MediXAIError:
        raise
    except Exception as exc:
        logger.error(
            "Osteology inference error",
            extra={"request_id": request_id},
        )
        raise PredictionError("Osteology image inference failed.") from exc

    processing_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
    result["image_quality"] = image_quality
    ticket = get_osteology_ticket_store().issue_from_prediction(
        result,
        reviewer_id=optional_reviewer["id"] if optional_reviewer else current_user["id"],
    )
    result["review_id"] = ticket.review_id

    if linked_patient is not None and result.get("results"):
        primary = result["results"][0]
        db_model = await ModelRepository(db).get_by_specialty("osteology")
        version_id = None
        if db_model and db_model.versions:
            matched = [v for v in db_model.versions if v.version_number == result.get("model_version")]
            version_id = matched[0].model_version_id if matched else db_model.versions[0].model_version_id

        class_probs = {
            str(s["label"]): round(float(s["score"]) * 100.0, 1)
            for s in primary["scores"]
        }
        threshold = float(primary.get("threshold") or 0.5)
        target_score = float(primary.get("target_score") or primary.get("predicted_score") or 0.0)
        input_summary = {
            "Modality": "Limb / Joint X-ray",
            "Task": str(primary["display_name"]),
            "Dataset": str(primary["dataset"]),
            "Prediction": f"{primary['predicted_label']} ({round(float(primary['predicted_score']) * 100.0, 1)}%)",
            "Evaluation Model": f"ResNet-18 · {result.get('model_version')}",
        }
        if len(result["results"]) > 1:
            input_summary["Suite Tasks"] = ", ".join(r["short_label"] for r in result["results"])

        assessment_repo = AssessmentRepository(db)
        saved_assessment = await assessment_repo.create(
            {
                "patient_id": linked_patient.patient_id,
                "doctor_id": current_user["id"],
                "specialty": "osteology",
                "input_type": "image",
                "model_version_id": version_id,
                "input_summary": input_summary,
                "prediction": str(primary["predicted_label"]),
                "prediction_class": int(primary["predicted_class_index"]),
                "probability": round(target_score * 100.0, 2),
                "class_probabilities": class_probs,
                "low_confidence_flag": target_score < threshold,
                "flag_threshold": threshold,
            }
        )
        contributions = [
            {
                "feature": f"{primary['task_id']}_class_{s['class_index']}",
                "display_name": str(s["label"]),
                "value": round(float(s["score"]), 4),
                "direction": "positive" if s.get("is_predicted") else "negative",
            }
            for s in primary["scores"]
        ]
        summary_text = " | ".join(
            f"{r['short_label']}: {r['predicted_label']} ({round(float(r['target_score']) * 100.0, 1)}%)"
            for r in result["results"]
        )
        await assessment_repo.save_explanation(
            {
                "assessment_id": saved_assessment.assessment_id,
                "method": "gradcam_lime" if explain else "resnet18_scores",
                "feature_contributions": contributions,
                "explanation_text": f"Osteology limb radiograph research summary — {summary_text}.",
            }
        )
        await AuditLogRepository(db).create(
            {
                "user_id": current_user["id"],
                "action": "osteology_assessment_saved",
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

    logger.info(
        "Osteology demo inference completed: mime=%s task=%s tasks_run=%d elapsed_ms=%.1f",
        detected_mime,
        result["requested_task"],
        len(result["results"]),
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
    "/feedback",
    summary="Submit authenticated clinician review for an Osteology radiograph inference",
)
async def submit_osteology_feedback(
    payload: OsteologyFeedbackRequest,
    request: Request,
    reviewer: dict[str, Any] = Depends(get_authenticated_reviewer),
    db: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    """Persist clinician review bound server-side to the exact Osteology inference ticket."""
    service = OsteologyFeedbackService(db)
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
    summary="Fetch recorded Osteology clinician review by opaque review ID",
)
async def get_osteology_feedback(
    review_id: str,
    request: Request,
    reviewer: dict[str, Any] = Depends(get_authenticated_reviewer),
    db: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    """Return the persisted clinician review for ``review_id`` (authenticated clinicians only)."""
    _ = reviewer
    service = OsteologyFeedbackService(db)
    saved = service.get_feedback_for_review(review_id)
    return {
        "status": "success",
        "data": saved,
        "meta": {"request_id": get_request_id(request)},
    }
