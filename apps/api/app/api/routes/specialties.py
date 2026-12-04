"""API routes for specialty operations: list, schema, metadata, evaluation plots, predict."""
import logging
import os
from typing import Any

from fastapi import APIRouter, Depends, Request
from fastapi.responses import FileResponse
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.core.errors import (
    InputValidationError,
    ModelNotAvailableError,
    PredictionError,
    SpecialtyNotFoundError,
    error_response,
)
from app.core.registry import registry
from app.dependencies import get_current_user, get_db, get_request_id
from app.domain.schemas import AssessmentCreate
from app.domain.specialties import SPECIALTIES
from app.repository.assessment_repo import AssessmentRepository
from app.repository.audit_repo import AuditLogRepository
from app.repository.model_repo import ModelRepository, ModelVersionRepository
from app.repository.patient_repo import PatientRepository
from app.services.prediction_service import PredictionService

logger = logging.getLogger("medixai")

router = APIRouter(prefix="/specialties", tags=["specialties"])

ALLOWED_EVALUATION_PLOTS = {
    "confusion_matrix": "confusion_matrix.png",
    "roc_curve": "roc_curve.png",
    "shap_summary": "shap_summary.png",
    "shap_bar": "shap_bar.png",
}


@router.get("", summary="List available specialties")
async def list_specialties() -> dict[str, Any]:
    """Return all fixed departments with live active vs planned status."""
    static_lookup = {s.id: s for s in SPECIALTIES}
    specialties = []
    seen: set[str] = set()

    # Active registered modules first (ordered per SPECIALTIES if known)
    for spec in SPECIALTIES:
        seen.add(spec.id)
        if registry.has(spec.id):
            module = registry.get(spec.id)
            try:
                metadata = module.get_metadata()
                specialties.append({
                    "name": spec.id,
                    "display_name": spec.name,
                    "modality": spec.modality,
                    "description": spec.description,
                    "status": "active",
                    "model_version": metadata.model_version,
                    "model_type": metadata.model_type,
                    "supported_conditions": metadata.supported_conditions,
                })
            except Exception:
                specialties.append({
                    "name": spec.id,
                    "display_name": spec.name,
                    "modality": spec.modality,
                    "description": spec.description,
                    "status": "error",
                    "model_version": None,
                    "model_type": None,
                    "supported_conditions": [],
                })
        else:
            specialties.append({
                "name": spec.id,
                "display_name": spec.name,
                "modality": spec.modality,
                "description": spec.description,
                "status": spec.status,
                "model_version": None,
                "model_type": None,
                "supported_conditions": [],
            })

    # Include any additional dynamically registered specialties (scalability)
    for name in registry.list_specialties():
        if name in seen:
            continue
        module = registry.get(name)
        meta_static = static_lookup.get(name)
        try:
            metadata = module.get_metadata()
            specialties.append({
                "name": name,
                "display_name": meta_static.name if meta_static else name.title(),
                "modality": meta_static.modality if meta_static else "Clinical",
                "description": meta_static.description if meta_static else "",
                "status": "active",
                "model_version": metadata.model_version,
                "model_type": metadata.model_type,
                "supported_conditions": metadata.supported_conditions,
            })
        except Exception:
            specialties.append({
                "name": name,
                "display_name": name.title(),
                "modality": "Clinical",
                "description": "",
                "status": "error",
                "model_version": None,
                "model_type": None,
                "supported_conditions": [],
            })

    return {"status": "success", "data": specialties}


@router.get("/{name}/schema", summary="Get input schema for a specialty")
async def get_specialty_schema(name: str) -> dict[str, Any]:
    """Return the JSON Schema for a specialty's input form."""
    if not registry.has(name):
        raise SpecialtyNotFoundError(name)

    module = registry.get(name)
    schema_class = module.get_input_schema()
    json_schema = schema_class.model_json_schema()

    return {"status": "success", "data": json_schema, "meta": {}}


@router.get("/{name}/metadata", summary="Get model metadata for a specialty")
async def get_specialty_metadata(name: str) -> dict[str, Any]:
    """Return model metadata for a specialty."""
    if not registry.has(name):
        raise SpecialtyNotFoundError(name)

    module = registry.get(name)
    try:
        metadata = module.get_metadata()
    except Exception as e:
        raise ModelNotAvailableError(name, str(e))

    return {"status": "success", "data": metadata.model_dump(), "meta": {}}


@router.get("/{name}/evaluation/{plot_name}", summary="Get evaluation artifact plot")
async def get_evaluation_plot(name: str, plot_name: str, request: Request):
    """Serve an evaluation PNG generated during offline model training."""
    request_id = get_request_id(request)
    if not registry.has(name):
        raise SpecialtyNotFoundError(name)

    filename = ALLOWED_EVALUATION_PLOTS.get(plot_name)
    if not filename:
        return error_response(
            404,
            "not_found",
            f"Unknown evaluation plot '{plot_name}'.",
            request_id=request_id,
        )

    settings = get_settings()
    base_path = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..", "..", settings.model_base_path)
    )
    plot_path = os.path.join(base_path, "evaluation", name, filename)
    if not os.path.isfile(plot_path):
        return error_response(
            404,
            "not_found",
            f"Evaluation plot '{plot_name}' not available for '{name}'.",
            request_id=request_id,
        )

    return FileResponse(plot_path, media_type="image/png")


@router.post("/{name}/predict", summary="Run prediction (create assessment)")
async def predict(
    name: str,
    body: AssessmentCreate,
    request: Request,
    db: AsyncSession = Depends(get_db),
    user: dict = Depends(get_current_user),
) -> dict[str, Any]:
    """Run prediction for a specialty — creates an Assessment record."""
    request_id = get_request_id(request)

    if not registry.has(name):
        raise SpecialtyNotFoundError(name)

    assessment_repo = AssessmentRepository(db)
    audit_repo = AuditLogRepository(db)
    patient_repo = PatientRepository(db)
    model_repo = ModelRepository(db)
    model_version_repo = ModelVersionRepository(db)
    service = PredictionService(
        assessment_repo,
        audit_repo,
        patient_repo=patient_repo,
        model_repo=model_repo,
        model_version_repo=model_version_repo,
    )

    try:
        result = await service.predict(
            specialty_name=name,
            patient_id=body.patient_id,
            input_data=body.input_data,
            doctor_id=user.get("id"),
            request_id=request_id,
        )
    except KeyError:
        raise SpecialtyNotFoundError(name)
    except ValueError as e:
        raise InputValidationError(str(e))
    except Exception as e:
        logger.error(f"Prediction failed for {name}: {e}", extra={"request_id": request_id})
        raise PredictionError(f"Prediction failed: {e}")

    return result
