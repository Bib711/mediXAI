"""API routes for Cardiology 12-lead digital ECG screening (local CPU, ephemeral by default)."""
from __future__ import annotations

import asyncio
import logging
from typing import Any

from fastapi import APIRouter, Depends, File, Form, Query, Request, UploadFile
from fastapi.responses import FileResponse
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.core.errors import (
    ForbiddenError,
    MediXAIError,
    ModelNotAvailableError,
    PredictionError,
    ResourceNotFoundError,
    error_response,
)
from app.dependencies import (
    enforce_doctor_department,
    get_current_user,
    get_db,
    get_optional_authenticated_user,
    get_request_id,
)
from app.repository.assessment_repo import AssessmentRepository
from app.repository.audit_repo import AuditLogRepository
from app.repository.model_repo import ModelRepository
from app.repository.patient_repo import PatientRepository
from app.specialties.cardiology.ecg.engine import (
    ALLOWED_ECG_EVALUATION_PLOTS,
    get_ecg_engine,
)
from app.specialties.cardiology.ecg.io import classify_uploaded_ecg_files

logger = logging.getLogger("medixai")

router = APIRouter(prefix="/specialties/cardiology", tags=["cardiology-ecg"])


@router.get("/ecg/metadata", summary="Get Cardiology 12-lead ECG model metadata & Fold-10 evaluation")
async def get_cardiology_ecg_metadata(
    request: Request,
    user: dict | None = Depends(get_optional_authenticated_user),
) -> dict[str, Any]:
    """Return verified ECG model config, frozen thresholds, calibration, and locked Fold-10 evaluation."""
    if not get_settings().ecg_enabled:
        raise ModelNotAvailableError("cardiology_ecg", "Cardiology ECG inference is disabled.")
    enforce_doctor_department(user, "cardiology", allow_admin=True)
    engine = get_ecg_engine()
    return {
        "status": "success",
        "data": engine.get_public_metadata(),
        "meta": {"request_id": get_request_id(request)},
    }


@router.get("/ecg/evaluation/{plot_name}", summary="Get Cardiology ECG Fold-10 evaluation plot")
async def get_cardiology_ecg_plot(
    plot_name: str,
    request: Request,
    user: dict | None = Depends(get_optional_authenticated_user),
):
    """Serve allow-listed evaluation PNGs generated strictly from locked PTB-XL Fold-10."""
    request_id = get_request_id(request)
    if not get_settings().ecg_enabled:
        raise ModelNotAvailableError("cardiology_ecg", "Cardiology ECG inference is disabled.")
    enforce_doctor_department(user, "cardiology", allow_admin=True)

    filename = ALLOWED_ECG_EVALUATION_PLOTS.get(plot_name)
    if not filename:
        return error_response(
            404, "not_found", f"Unknown ECG evaluation plot '{plot_name}'.", request_id=request_id
        )

    engine = get_ecg_engine()
    eval_dir = engine.evaluation_dir
    if eval_dir is None or not (eval_dir / filename).is_file():
        return error_response(
            404,
            "not_found",
            f"ECG evaluation plot '{plot_name}' is not available.",
            request_id=request_id,
        )
    return FileResponse(str(eval_dir / filename), media_type="image/png")


@router.post(
    "/predict-ecg",
    summary="Run local CPU 12-lead ECG multi-label inference (ephemeral waveforms; optional patient link)",
)
async def predict_cardiology_ecg(
    request: Request,
    files: list[UploadFile] = File(
        ...,
        description="WFDB pair (.hea + .dat) or a single self-describing 12-lead .csv file.",
    ),
    explain: bool = Query(default=False, description="Include compact Integrated Gradients overlay."),
    explain_label: str | None = Query(default=None, description="Optional label ID for IG attribution."),
    patient_id: str | None = Query(
        default=None,
        description="Optional Cardiology patient ID to persist structured scores (never raw waveforms).",
    ),
    sampling_rate_hz: float | None = Form(
        default=None, description="Required for CSV uploads (100–2000 Hz)."
    ),
    amplitude_unit: str | None = Form(
        default=None, description="Required for CSV uploads ('mv', 'uv', or 'v')."
    ),
    acquired_at: str | None = Form(
        default=None, description="Optional ISO-8601 ECG acquisition timestamp for reconciliation gap check."
    ),
    current_user: dict[str, Any] = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    """Validate and infer 14 ECG waveform findings strictly on local CPU without storing raw waveforms."""
    request_id = get_request_id(request)
    if not get_settings().ecg_enabled:
        raise ModelNotAvailableError("cardiology_ecg", "Cardiology ECG inference is disabled.")

    enforce_doctor_department(current_user, "cardiology", allow_admin=False)
    engine = get_ecg_engine()

    cleaned_patient_id = patient_id.strip() if patient_id else None
    linked_patient = None
    if cleaned_patient_id:
        linked_patient = await PatientRepository(db).get_by_id(cleaned_patient_id)
        if linked_patient is None:
            raise ResourceNotFoundError(f"Patient '{cleaned_patient_id}' not found.")
        if (
            linked_patient.department
            and linked_patient.department.strip().lower() != "cardiology"
        ):
            raise ForbiddenError(
                f"Patient '{cleaned_patient_id}' belongs to '{linked_patient.department}' "
                "and cannot be linked to a Cardiology ECG assessment."
            )

    file_entries: list[tuple[str, bytes]] = []
    try:
        for upload in files:
            content = await upload.read()
            file_entries.append((upload.filename or "", content))
    finally:
        for upload in files:
            await upload.close()

    parsed = classify_uploaded_ecg_files(
        file_entries,
        sampling_rate_hz=sampling_rate_hz,
        amplitude_unit=amplitude_unit,
    )

    try:
        result = await asyncio.to_thread(
            engine.predict_waveform,
            parsed.signal_mv,
            parsed.sampling_rate_hz,
            source_format=parsed.source_format,
            explain=explain,
            explain_label=explain_label,
        )
    except MediXAIError:
        raise
    except Exception as exc:
        logger.error("Cardiology ECG inference failed", extra={"request_id": request_id})
        raise PredictionError("Cardiology ECG inference failed.") from exc

    # Explicitly persist ONLY structured scores & metadata when linked to a patient (zero raw waveforms!).
    if linked_patient is not None:
        db_model = await ModelRepository(db).get_by_key("cardiology", "cardiology_ecg")
        version_id = None
        if db_model and db_model.versions:
            matched = [v for v in db_model.versions if v.version_number == result["model_version"]]
            version_id = matched[0].model_version_id if matched else db_model.versions[0].model_version_id

        ranked = result["ranked_findings"]
        flagged = result["flagged_labels"]
        flagged_abnormal = [lbl for lbl in flagged if lbl != "NORM"]
        top_finding = next(
            (f for f in ranked if f["label_id"] in flagged_abnormal),
            ranked[0],
        )
        pred_label = (
            f"ECG Flagged: {', '.join(flagged_abnormal[:4])}"
            if flagged_abnormal
            else ("Normal ECG Pattern" if "NORM" in flagged else f"Below Threshold ({top_finding['label_id']})")
        )
        class_probs = {f["label_id"]: f["score"] for f in result["findings"]}
        input_summary = {
            "modality": "12-lead ECG (digital)",
            "model_key": "cardiology_ecg",
            "source_format": parsed.source_format,
            "sampling_rate_hz_input": result["sampling_rate_hz_input"],
            "sampling_rate_hz_model": result["sampling_rate_hz_model"],
            "duration_s": result["duration_s"],
            "flagged_labels": flagged,
            "thresholds": {f["label_id"]: f["threshold"] for f in result["findings"]},
            "artifact_hash_prefix": result["artifact_hash_sha256"][:12],
            "quality_warnings": result["quality_warnings"],
            "acquired_at": acquired_at.strip() if acquired_at else None,
            "release_status": result["release_status"],
        }
        assessment_repo = AssessmentRepository(db)
        saved_assessment = await assessment_repo.create(
            {
                "patient_id": linked_patient.patient_id,
                "doctor_id": current_user["id"],
                "model_version_id": version_id,
                "specialty": "cardiology",
                "input_type": "ecg",
                "prediction": pred_label,
                "prediction_class": 1 if flagged_abnormal else 0,
                "probability": float(top_finding["score"]),
                "class_probabilities": class_probs,
                "low_confidence_flag": len(flagged) == 0,
                "flag_threshold": float(top_finding["threshold"]),
                "input_summary": input_summary,
                "request_id": request_id,
            }
        )

        # Save compact attribution summary without storing waveform bytes
        contributions = [
            {
                "feature": f["label_id"],
                "display_name": f["display_name"],
                "value": f["score"],
                "direction": "positive" if f["flagged"] else "negative",
            }
            for f in ranked[:14]
        ]
        exp_text = (
            f"12-lead ECG research model flagged {len(flagged)} label(s) above frozen Fold-9 thresholds: "
            + (", ".join(flagged) if flagged else "none")
            + ". Pending clinician review."
        )
        await assessment_repo.save_explanation(
            {
                "assessment_id": saved_assessment.assessment_id,
                "method": "integrated_gradients" if explain else "calibrated_scores",
                "feature_contributions": contributions,
                "explanation_text": exp_text,
            }
        )

        await AuditLogRepository(db).create(
            {
                "user_id": current_user["id"],
                "action": "cardiology_ecg_assessment_saved",
                "entity_type": "assessment",
                "entity_id": saved_assessment.assessment_id,
                "ip_address": request.client.host if request.client else None,
            }
        )

        result["assessment_id"] = saved_assessment.assessment_id
        result["acquired_at"] = input_summary["acquired_at"]
        result["patient"] = {
            "patient_id": linked_patient.patient_id,
            "patient_code": linked_patient.patient_code,
            "name": linked_patient.name,
            "gender": linked_patient.gender,
        }

    # Log strictly operational telemetry; NEVER log filenames, raw bytes, comments, or patient PII.
    logger.info(
        "Cardiology ECG inference completed: format=%s fs_in=%.1f labels=%d flagged=%d explain=%s elapsed_ms=%.1f",
        parsed.source_format,
        parsed.sampling_rate_hz,
        len(result["findings"]),
        len(result["flagged_labels"]),
        bool(explain),
        result["processing_time_ms"],
        extra={"request_id": request_id},
    )

    return {
        "status": "success",
        "data": result,
        "meta": {
            "request_id": request_id,
            "model_version": result["model_version"],
            "device": result["device"],
            "processing_time_ms": result["processing_time_ms"],
        },
    }
