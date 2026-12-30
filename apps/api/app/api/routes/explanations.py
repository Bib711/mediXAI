"""API routes for the shared Hybrid RAG Clinical Explanation Engine."""
from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.core.errors import (
    MediXAIError,
    ModelNotAvailableError,
    ResourceNotFoundError,
)
from app.dependencies import (
    enforce_doctor_department,
    get_current_user,
    get_db,
    get_request_id,
)
from app.rag.engine import get_explanation_engine
from app.rag.schemas import ClinicalExplanationRequest, RetrieveRequest
from app.repository.assessment_repo import AssessmentRepository

logger = logging.getLogger("medixai")

router = APIRouter(prefix="/explanations", tags=["clinical-explanations"])


@router.get("/status", summary="Get Clinical Explanation Engine status")
async def get_explanation_engine_status(request: Request) -> dict[str, Any]:
    """Return Hybrid RAG index statistics and active backends (zero secrets)."""
    request_id = get_request_id(request)
    settings = get_settings()
    if not settings.rag_enabled:
        return {
            "status": "success",
            "data": {"enabled": False},
            "meta": {"request_id": request_id},
        }
    engine = get_explanation_engine()
    return {
        "status": "success",
        "data": engine.health_status(),
        "meta": {"request_id": request_id},
    }


@router.post(
    "/generate",
    summary="Generate grounded Hybrid RAG clinical explanation from structured model output",
)
async def generate_clinical_explanation(
    payload: ClinicalExplanationRequest,
    request: Request,
    user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    """Generate a citation-grounded, structured explanation for any specialty's model output.

    Department assistants are forbidden; doctors are restricted to their active department.
    No identifiable patient information is accepted or sent to external LLM providers.
    """
    request_id = get_request_id(request)
    if not get_settings().rag_enabled:
        raise ModelNotAvailableError(
            payload.specialty,
            "Clinical Explanation Engine is disabled (MEDIXAI_RAG_ENABLED=false).",
        )

    enforce_doctor_department(user, payload.specialty, allow_admin=True)
    engine = get_explanation_engine()

    try:
        result = await engine.explain(payload)
    except MediXAIError:
        raise
    except Exception as exc:
        logger.error(
            "Clinical explanation generation failed (%s)",
            type(exc).__name__,
            extra={"request_id": request_id},
        )
        raise MediXAIError("Clinical explanation generation failed.", code="internal_error") from exc

    logger.info(
        "Clinical explanation generated: specialty=%s modality=%s mode=%s abstained=%s "
        "citations=%d cache_hit=%s latency_ms=%.1f",
        result.specialty,
        result.modality,
        result.generation_mode,
        result.abstained,
        len(result.supporting_references),
        result.cache_hit,
        result.retrieval_trace.latency_ms,
        extra={"request_id": request_id},
    )

    return {
        "status": "success",
        "data": result.model_dump(),
        "meta": {
            "request_id": request_id,
            "generation_mode": result.generation_mode,
            "cache_hit": result.cache_hit,
            "kb_version": result.kb_version,
        },
    }


@router.post(
    "/assessments/{assessment_id}",
    summary="Generate grounded Hybrid RAG explanation for a persisted assessment",
)
async def generate_explanation_for_assessment(
    assessment_id: str,
    request: Request,
    force_refresh: bool = False,
    user: dict[str, Any] = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    """Load a persisted assessment, strip all PII, and run Hybrid RAG explanation generation."""
    request_id = get_request_id(request)
    if not get_settings().rag_enabled:
        raise ModelNotAvailableError(
            "rag",
            "Clinical Explanation Engine is disabled (MEDIXAI_RAG_ENABLED=false).",
        )

    enforce_doctor_department(user, None, allow_admin=True)
    assessment = await AssessmentRepository(db).get_by_id(assessment_id)
    if assessment is None:
        raise ResourceNotFoundError(f"Assessment '{assessment_id}' not found.")

    enforce_doctor_department(user, assessment.specialty, allow_admin=True)
    engine = get_explanation_engine()
    rag_req = engine.build_request_from_assessment(assessment)
    rag_req.force_refresh = bool(force_refresh)

    result = await engine.explain(rag_req)
    return {
        "status": "success",
        "data": result.model_dump(),
        "meta": {
            "request_id": request_id,
            "generation_mode": result.generation_mode,
            "cache_hit": result.cache_hit,
            "kb_version": result.kb_version,
        },
    }


@router.post(
    "/retrieve",
    summary="Run diagnostic Hybrid RAG retrieval without explanation generation",
)
async def retrieve_evidence_chunks(
    payload: RetrieveRequest,
    request: Request,
    user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    """Inspect BM25, dense FAISS, RRF, and cross-encoder candidates for evaluation/auditing."""
    request_id = get_request_id(request)
    if not get_settings().rag_enabled:
        raise ModelNotAvailableError(
            "rag",
            "Clinical Explanation Engine is disabled (MEDIXAI_RAG_ENABLED=false).",
        )

    enforce_doctor_department(user, payload.specialty, allow_admin=True)
    engine = get_explanation_engine()
    citations, trace = engine.retrieve_only(payload)
    return {
        "status": "success",
        "data": {
            "references": [c.model_dump() for c in citations],
            "retrieval_trace": trace.model_dump(),
        },
        "meta": {"request_id": request_id},
    }
