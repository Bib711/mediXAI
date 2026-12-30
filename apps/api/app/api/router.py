from fastapi import APIRouter

from app.api.routes.health import router as health_router
from app.api.routes.auth import router as auth_router
from app.api.routes.patients import router as patients_router
from app.api.routes.ecg import router as ecg_router
from app.api.routes.reconciliation import router as reconciliation_router
from app.api.routes.osteology import router as osteology_router
from app.api.routes.pulmonology import router as pulmonology_router
from app.api.routes.specialties import router as specialties_router
from app.api.routes.documents import router as documents_router
from app.api.routes.predictions import router as assessments_router
from app.api.routes.feedback import router as feedback_router
from app.api.routes.reports import router as reports_router
from app.api.routes.admin import router as admin_router
from app.api.routes.explanations import router as explanations_router


def build_router() -> APIRouter:
    router = APIRouter(prefix="/api/v1")
    router.include_router(health_router)
    router.include_router(auth_router)
    router.include_router(patients_router)
    router.include_router(ecg_router)
    router.include_router(reconciliation_router)
    router.include_router(specialties_router)
    router.include_router(osteology_router)
    router.include_router(pulmonology_router)
    router.include_router(documents_router)
    router.include_router(assessments_router)
    router.include_router(feedback_router)
    router.include_router(reports_router)
    router.include_router(explanations_router)
    router.include_router(admin_router)
    return router
