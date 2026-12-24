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
    MediXAIError,
    ModelNotAvailableError,
    PredictionError,
    SpecialtyNotFoundError,
    error_response,
)
from app.core.registry import registry
from app.dependencies import (
    enforce_doctor_department,
    get_current_user,
    get_db,
    get_optional_authenticated_user,
    get_request_id,
)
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
    "pr_curve": "pr_curve.png",
    "calibration_curve": "calibration_curve.png",
    "per_class_metrics": "per_class_metrics.png",
    "shap_summary": "shap_summary.png",
    "shap_bar": "shap_bar.png",
    "osteology_examples": "explanations.png",
    "fracture_examples": "fracture_examples.png",
}


@router.get("", summary="List available specialties")
async def list_specialties(
    user: dict | None = Depends(get_optional_authenticated_user),
) -> dict[str, Any]:
    """Return fixed/active departments, scoped to active department for signed-in doctors."""
    settings = get_settings()
    static_lookup = {s.id: s for s in SPECIALTIES}
    specialties = []
    seen: set[str] = set()

    # Active registered modules first (ordered per SPECIALTIES if known)
    for spec in SPECIALTIES:
        seen.add(spec.id)
        if spec.id == "pulmonology" and not settings.pulmonology_demo_enabled:
            specialties.append({
                "name": spec.id,
                "display_name": spec.name,
                "modality": spec.modality,
                "description": spec.description,
                "status": spec.status,
                "input_mode": "image",
                "demo_enabled": False,
                "clinical_release_status": "withheld",
                "model_version": None,
                "model_type": None,
                "supported_conditions": [],
                "research_labels": [],
            })
            continue

        if spec.id == "osteology" and not settings.osteology_demo_enabled:
            specialties.append({
                "name": spec.id,
                "display_name": spec.name,
                "modality": spec.modality,
                "description": spec.description,
                "status": spec.status,
                "input_mode": "image",
                "demo_enabled": False,
                "clinical_release_status": "withheld",
                "model_version": None,
                "model_type": None,
                "supported_conditions": [],
                "research_labels": [],
            })
            continue

        if registry.has(spec.id):
            module = registry.get(spec.id)
            try:
                metadata = module.get_metadata()
                is_demo = spec.id in {"pulmonology", "osteology"}
                research_labels = (
                    list(module.ordered_labels) if hasattr(module, "ordered_labels") else []
                )
                release_status = (
                    "withheld"
                    if is_demo
                    and not getattr(module, "release_summary", {}).get(
                        "is_clinically_releasable", False
                    )
                    else metadata.status
                )
                demo_description = (
                    f"Thoracic pathology screening research demo ({len(research_labels)} findings · Not for clinical use)."
                    if spec.id == "pulmonology"
                    else (
                        "Limb & joint X-ray research demo: Fracture, Knee OA (KL 0–4), and Bone Tumor screening with Grad-CAM & LIME."
                        if spec.id == "osteology"
                        else spec.description
                    )
                )
                specialties.append({
                    "name": spec.id,
                    "display_name": spec.name,
                    "modality": spec.modality,
                    "description": demo_description,
                    "status": "active",
                    "input_mode": "image" if is_demo else "tabular",
                    "demo_enabled": is_demo,
                    "ecg_enabled": bool(settings.ecg_enabled) if spec.id == "cardiology" else False,
                    "clinical_release_status": release_status,
                    "model_version": metadata.model_version,
                    "model_type": metadata.model_type,
                    "supported_conditions": metadata.supported_conditions,
                    "research_labels": research_labels,
                })
            except Exception:
                specialties.append({
                    "name": spec.id,
                    "display_name": spec.name,
                    "modality": spec.modality,
                    "description": spec.description,
                    "status": "error",
                    "input_mode": "tabular",
                    "demo_enabled": False,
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
                "input_mode": "tabular",
                "demo_enabled": False,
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

    if (
        user is not None
        and not user.get("is_fallback")
        and user.get("role") in {"doctor", "assistant"}
    ):
        if user.get("role") == "doctor" and not user.get("department_confirmed", True):
            return {"status": "success", "data": []}
        active_dept = (user.get("department") or "").strip().lower()
        specialties = [s for s in specialties if s.get("name") == active_dept]

    return {"status": "success", "data": specialties}


@router.get("/{name}/schema", summary="Get input schema for a specialty")
async def get_specialty_schema(
    name: str,
    user: dict | None = Depends(get_optional_authenticated_user),
) -> dict[str, Any]:
    """Return the JSON Schema for a specialty's input form."""
    if not registry.has(name):
        raise SpecialtyNotFoundError(name)
    enforce_doctor_department(user, name, allow_admin=True)

    module = registry.get(name)
    schema_class = module.get_input_schema()
    json_schema = schema_class.model_json_schema()

    return {"status": "success", "data": json_schema, "meta": {}}


@router.get("/{name}/metadata", summary="Get model metadata for a specialty")
async def get_specialty_metadata(
    name: str,
    user: dict | None = Depends(get_optional_authenticated_user),
) -> dict[str, Any]:
    """Return model metadata for a specialty."""
    if not registry.has(name):
        raise SpecialtyNotFoundError(name)
    enforce_doctor_department(user, name, allow_admin=True)

    module = registry.get(name)
    try:
        metadata = module.get_metadata()
    except Exception as e:
        raise ModelNotAvailableError(name, str(e))

    return {"status": "success", "data": metadata.model_dump(), "meta": {}}


@router.get("/{name}/evaluation/{plot_name}", summary="Get evaluation artifact plot")
async def get_evaluation_plot(
    name: str,
    plot_name: str,
    request: Request,
    user: dict | None = Depends(get_optional_authenticated_user),
):
    """Serve an evaluation PNG generated during offline model training."""
    request_id = get_request_id(request)
    if not registry.has(name):
        raise SpecialtyNotFoundError(name)
    enforce_doctor_department(user, name, allow_admin=True)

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
        module = registry.get(name)
        mod_eval_dir = getattr(module, "evaluation_dir", None)
        if mod_eval_dir is not None:
            candidate_plot = os.path.join(str(mod_eval_dir), filename)
            if os.path.isfile(candidate_plot):
                plot_path = candidate_plot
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
    enforce_doctor_department(user, name, allow_admin=False)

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
    except MediXAIError:
        raise
    except KeyError:
        raise SpecialtyNotFoundError(name)
    except ValueError as e:
        raise InputValidationError(str(e))
    except Exception as e:
        logger.error(f"Prediction failed for {name}: {e}", extra={"request_id": request_id})
        raise PredictionError(f"Prediction failed: {e}")

    return result
