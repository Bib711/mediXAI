"""Prediction service — orchestrates the predict + explain + store workflow.

Assessment-centric: creates Assessment + Explanation records linked
to Patient, Doctor, and ModelVersion per the ER diagram.
"""
import hashlib
import json
import logging
import time
from typing import TYPE_CHECKING, Any

from app.core.errors import ForbiddenError
from app.core.registry import registry
from app.repository.assessment_repo import AssessmentRepository
from app.repository.audit_repo import AuditLogRepository
from app.repository.model_repo import ModelRepository, ModelVersionRepository
from app.repository.patient_repo import PatientRepository
from app.specialties.base import ExplanationResult, PredictionResult

if TYPE_CHECKING:
    from app.domain.models import Assessment

logger = logging.getLogger("medixai")

DEFAULT_DISCLAIMERS = [
    "This explanation describes the model's behavior, not medical causation.",
    "This is experimental decision support — not a clinical diagnosis.",
]


class PredictionService:
    def __init__(
        self,
        assessment_repo: AssessmentRepository,
        audit_repo: AuditLogRepository | None = None,
        patient_repo: PatientRepository | None = None,
        model_repo: ModelRepository | None = None,
        model_version_repo: ModelVersionRepository | None = None,
    ):
        self._assessment_repo = assessment_repo
        self._audit_repo = audit_repo
        self._patient_repo = patient_repo
        self._model_repo = model_repo
        self._model_version_repo = model_version_repo

    async def predict(
        self,
        specialty_name: str,
        patient_id: str,
        input_data: dict[str, Any],
        doctor_id: str,
        request_id: str | None = None,
    ) -> dict[str, Any]:
        """Full prediction workflow:
        1. Get specialty module from registry
        2. Validate patient exists (when patient_repo provided)
        3. Validate input against module's schema
        4. Check for duplicate submission
        5. Run prediction
        6. Generate explanation (graceful fallback)
        7. Store Assessment + Explanation records
        8. Log audit event
        9. Return formatted response
        """
        start_time = time.monotonic()

        # 1. Get module
        module = registry.get(specialty_name)

        # 2. Verify patient exists and matches specialty department if scoped
        if self._patient_repo:
            patient = await self._patient_repo.get_by_id(patient_id)
            if not patient:
                raise ValueError(f"Patient '{patient_id}' not found.")
            if (
                patient.department
                and patient.department.strip().lower() != specialty_name.strip().lower()
            ):
                raise ForbiddenError(
                    f"Patient '{patient_id}' belongs to '{patient.department}' "
                    f"and cannot receive a '{specialty_name}' assessment."
                )

        # 3. Validate input
        input_schema = module.get_input_schema()
        validated_input = input_schema(**input_data)

        # 4. Duplicate check
        input_hash = self._compute_input_hash(specialty_name, patient_id, input_data)
        existing = await self._assessment_repo.find_by_input_hash(input_hash)
        if existing:
            logger.info("Duplicate submission detected", extra={"request_id": request_id})
            return self._format_cached(existing, request_id, time.monotonic() - start_time)

        # 5. Predict
        prediction: PredictionResult = module.predict(validated_input)

        # 6. Explain (graceful fallback)
        explanation: ExplanationResult | None = None
        try:
            explanation = module.explain(validated_input, prediction)
        except Exception as e:
            logger.warning(f"Explanation failed for {specialty_name}: {e}")

        # Resolve ModelVersion ID if repositories provided
        model_version_id: str | None = None
        if self._model_repo and self._model_version_repo:
            db_model = await self._model_repo.get_by_specialty(specialty_name)
            if db_model:
                deployed = await self._model_version_repo.get_deployed(db_model.model_id)
                if deployed:
                    model_version_id = deployed.model_version_id

        # 7. Store Assessment
        assessment = await self._assessment_repo.create({
            "patient_id": patient_id,
            "doctor_id": doctor_id,
            "model_version_id": model_version_id,
            "specialty": prediction.specialty,
            "input_type": "clinical",
            "prediction": prediction.prediction_label,
            "prediction_class": prediction.prediction_class,
            "probability": prediction.probability_display,
            "class_probabilities": prediction.class_probabilities,
            "low_confidence_flag": prediction.low_confidence_flag,
            "flag_threshold": prediction.flag_threshold,
            "input_summary": prediction.input_summary,
            "input_hash": input_hash,
            "request_id": request_id,
        })

        # Store Explanation (separate table per ER diagram)
        if explanation:
            await self._assessment_repo.save_explanation({
                "assessment_id": assessment.assessment_id,
                "method": explanation.method,
                "feature_contributions": (
                    [fc.model_dump() for fc in explanation.feature_contributions]
                    if explanation.feature_contributions else None
                ),
                "explanation_text": explanation.explanation_text,
            })

        # 8. Audit
        if self._audit_repo:
            await self._audit_repo.create({
                "user_id": doctor_id,
                "action": "assessment_created",
                "entity_type": "assessment",
                "entity_id": assessment.assessment_id,
            })

        # 9. Format response
        processing_time = (time.monotonic() - start_time) * 1000
        return self._format_response(
            assessment.assessment_id, prediction, explanation,
            patient_id, doctor_id, request_id, processing_time,
        )

    def _compute_input_hash(self, specialty: str, patient_id: str, input_data: dict) -> str:
        content = json.dumps({"specialty": specialty, "patient_id": patient_id, **input_data}, sort_keys=True)
        return hashlib.sha256(content.encode()).hexdigest()

    def _format_response(
        self, assessment_id: str, prediction: PredictionResult,
        explanation: ExplanationResult | None, patient_id: str,
        doctor_id: str, request_id: str | None, processing_time_ms: float,
    ) -> dict[str, Any]:
        response = {
            "status": "success",
            "data": {
                "assessment_id": assessment_id,
                "patient_id": patient_id,
                "doctor_id": doctor_id,
                "specialty": prediction.specialty,
                "model_version": prediction.model_version,
                "prediction": {
                    "label": prediction.prediction_label,
                    "prediction_class": prediction.prediction_class,
                    "probabilities": prediction.class_probabilities,
                    "probability_display": prediction.probability_display,
                    "low_confidence_flag": prediction.low_confidence_flag,
                    "flag_threshold": prediction.flag_threshold,
                },
                "explanation": None,
                "input_summary": prediction.input_summary,
                "timestamp": prediction.timestamp,
            },
            "meta": {
                "request_id": request_id,
                "model_version": prediction.model_version,
                "processing_time_ms": round(processing_time_ms, 2),
            },
        }

        if explanation:
            response["data"]["explanation"] = {
                "method": explanation.method,
                "feature_contributions": (
                    [fc.model_dump() for fc in explanation.feature_contributions]
                    if explanation.feature_contributions else None
                ),
                "force_plot": explanation.force_plot_base64,
                "summary_plot": explanation.summary_plot_base64,
                "heatmap": explanation.heatmap_base64,
                "explanation_text": explanation.explanation_text,
                "disclaimers": explanation.disclaimers,
            }

        return response

    def _format_cached(self, existing: "Assessment", request_id: str | None, elapsed: float) -> dict:
        explanation_payload = None
        if existing.explanation:
            explanation_payload = {
                "method": existing.explanation.method,
                "feature_contributions": existing.explanation.feature_contributions,
                "force_plot": None,
                "summary_plot": None,
                "heatmap": existing.explanation.heatmap_path,
                "explanation_text": existing.explanation.explanation_text,
                "disclaimers": DEFAULT_DISCLAIMERS,
            }

        model_ver = existing.model_version.version_number if existing.model_version else None
        return {
            "status": "success",
            "data": {
                "assessment_id": existing.assessment_id,
                "patient_id": existing.patient_id,
                "doctor_id": existing.doctor_id,
                "specialty": existing.specialty,
                "model_version": model_ver,
                "prediction": {
                    "label": existing.prediction,
                    "prediction_class": existing.prediction_class,
                    "probabilities": existing.class_probabilities,
                    "probability_display": existing.probability,
                    "low_confidence_flag": existing.low_confidence_flag,
                    "flag_threshold": existing.flag_threshold,
                },
                "explanation": explanation_payload,
                "input_summary": existing.input_summary,
                "timestamp": existing.created_at.isoformat() if existing.created_at else None,
            },
            "meta": {
                "request_id": request_id,
                "model_version": model_ver,
                "processing_time_ms": round(elapsed * 1000, 2),
                "cached": True,
            },
        }
