"""MediXAI API -- FastAPI application entry point.

Architecture matches the SRS System Architecture diagram:
  Client Layer -> Application/Backend -> AI/ML Services -> Database & Model Management
"""
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.router import build_router
from app.core.config import get_settings
from app.core.errors import MediXAIError, medixai_error_handler, unexpected_error_handler
from app.core.logging import configure_logging
from app.core.middleware import RequestIDMiddleware
from app.database import async_session_factory, close_db, init_db

settings = get_settings()

# Configure structured logging
configure_logging(settings.log_level)
logger = logging.getLogger("medixai")


async def _seed_model_registry_record(
    module,
    *,
    model_key: str | None = None,
    input_type_override: str | None = None,
    status_override: str | None = None,
) -> None:
    """Ensure registered specialty/modality module has matching Model & ModelVersion DB rows."""
    from app.repository.model_repo import ModelRepository, ModelVersionRepository

    meta = module.get_metadata()
    resolved_key = model_key or (
        "cardiology_clinical"
        if meta.specialty == "cardiology"
        else "pulmonology_cxr"
        if meta.specialty == "pulmonology"
        else f"{meta.specialty}_default"
    )
    async with async_session_factory() as session:
        model_repo = ModelRepository(session)
        version_repo = ModelVersionRepository(session)

        input_type = input_type_override or (
            "image" if meta.specialty in {"pulmonology", "neurology", "osteology"} else "clinical"
        )
        framework = "pytorch" if "PyTorch" in meta.model_type else "scikit-learn"
        description = (
            ", ".join(meta.supported_conditions)
            if meta.supported_conditions
            else f"Research demo ({meta.model_type})"
        )
        version_status = status_override or (
            "draft" if meta.specialty in {"pulmonology", "osteology"} and meta.status != "deployed" else "deployed"
        )

        db_model = await model_repo.get_by_key(meta.specialty, resolved_key)
        if not db_model:
            db_model = await model_repo.create({
                "model_name": f"{meta.specialty.title()} {meta.model_type}",
                "specialty": meta.specialty,
                "model_key": resolved_key,
                "input_type": input_type,
                "description": description,
                "framework": framework,
                "is_active": True,
            })
            existing_versions: set[str] = set()
        else:
            existing_versions = {v.version_number for v in (db_model.versions or [])}
        if meta.model_version not in existing_versions:
            await version_repo.create({
                "model_id": db_model.model_id,
                "version_number": meta.model_version,
                "training_data_info": {
                    "dataset_name": meta.dataset_name,
                    "dataset_source": meta.dataset_source,
                    "dataset_size": meta.dataset_size,
                    "class_distribution": meta.class_distribution,
                },
                "evaluation_metrics": meta.metrics,
                "status": version_status,
                "artifact_hash": meta.artifact_hash,
            })

        await session.commit()


async def _seed_ecg_registry_record(ecg_engine) -> None:
    """Register the Cardiology 12-lead ECG model under specialty='cardiology', model_key='cardiology_ecg'."""
    from app.repository.model_repo import ModelRepository, ModelVersionRepository

    meta = ecg_engine.get_public_metadata()
    eval_macro = ((meta.get("evaluation") or {}).get("macro_metrics")) or {}
    async with async_session_factory() as session:
        model_repo = ModelRepository(session)
        version_repo = ModelVersionRepository(session)
        db_model = await model_repo.get_by_key("cardiology", "cardiology_ecg")
        if not db_model:
            db_model = await model_repo.create({
                "model_name": f"Cardiology {meta.get('model_type') or '12-Lead ECG ResNet1D18'}",
                "specialty": "cardiology",
                "model_key": "cardiology_ecg",
                "input_type": "ecg",
                "description": ", ".join(meta.get("ordered_labels") or []),
                "framework": "pytorch",
                "is_active": True,
            })
            existing_versions: set[str] = set()
        else:
            existing_versions = {v.version_number for v in (db_model.versions or [])}

        if meta["model_version"] not in existing_versions:
            await version_repo.create({
                "model_id": db_model.model_id,
                "version_number": meta["model_version"],
                "training_data_info": {
                    "dataset_name": meta.get("dataset_name"),
                    "dataset_source": meta.get("dataset_source"),
                    "dataset_size": meta.get("dataset_size"),
                    "release_status": meta.get("release_status"),
                },
                "evaluation_metrics": eval_macro,
                "status": "draft",
                "artifact_hash": meta.get("artifact_hash_sha256"),
            })
        await session.commit()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan: startup and shutdown events."""
    live_settings = get_settings()
    live_settings.validate_security()

    # Import all domain models so they register with Base.metadata
    import app.domain.models  # noqa: F401

    # Create all tables
    await init_db()

    # Seed default doctor and admin users (skipped in production mode)
    from app.services.auth_service import AuthService
    if not live_settings.is_production:
        async with async_session_factory() as session:
            auth = AuthService(session)
            await auth.seed_default_users()

    # Register specialty modules
    from app.core.registry import registry
    from app.documents.registry import document_registry
    from app.specialties.cardiology.documents import CardiologyDocumentExtractor

    if not document_registry.has("cardiology"):
        document_registry.register(CardiologyDocumentExtractor())

    try:
        from app.specialties.cardiology.module import CardiologyModule
        cardiology = CardiologyModule()
        if not registry.has("cardiology"):
            registry.register("cardiology", cardiology)
        await _seed_model_registry_record(cardiology)
        logger.info("Cardiology module registered successfully")
    except FileNotFoundError as e:
        logger.warning(f"Cardiology model not found, skipping: {e}")
    except Exception as e:
        logger.error(f"Failed to load cardiology module: {e}")

    if live_settings.ecg_enabled:
        try:
            from pathlib import Path
            from app.specialties.cardiology.ecg.engine import init_ecg_engine

            api_root = Path(__file__).resolve().parents[1]
            ecg_model_path = (api_root / live_settings.ecg_model_dir).resolve()
            ecg_eval_path = (api_root / live_settings.ecg_evaluation_dir).resolve()
            ecg_engine = init_ecg_engine(
                model_dir=ecg_model_path,
                evaluation_dir=ecg_eval_path,
                device=live_settings.ecg_device,
            )
            if ecg_engine is not None:
                await _seed_ecg_registry_record(ecg_engine)
                logger.info(
                    "Cardiology ECG artifact verified (lazy CPU load): version=%s labels=%d",
                    ecg_engine.model_version,
                    len(ecg_engine.ordered_labels),
                )
        except FileNotFoundError as e:
            logger.warning(f"Cardiology ECG artifact not found, skipping: {e}")
        except Exception as e:
            logger.error(f"Failed to verify Cardiology ECG artifact: {e}")

    if live_settings.pulmonology_demo_enabled:
        try:
            from app.specialties.pulmonology.module import PulmonologyModule

            pulm = (
                registry.get("pulmonology")
                if registry.has("pulmonology")
                else PulmonologyModule(allow_research_demo=True)
            )
            if not registry.has("pulmonology"):
                registry.register("pulmonology", pulm)
            await _seed_model_registry_record(pulm)
            logger.info("Pulmonology research demo module registered successfully")
        except FileNotFoundError as e:
            logger.warning(f"Pulmonology model not found, skipping registration: {e}")
        except ModuleNotFoundError as e:
            logger.warning(
                f"Pulmonology DL dependency missing ({e}); install with "
                "'pip install --index-url https://download.pytorch.org/whl/cpu -r requirements-dl.txt'"
            )
        except Exception as e:
            logger.error(f"Failed to load pulmonology module: {e}")

    if live_settings.osteology_demo_enabled:
        try:
            from app.specialties.osteology.module import OsteologyModule

            osteo = (
                registry.get("osteology")
                if registry.has("osteology")
                else OsteologyModule(allow_research_demo=True)
            )
            if not registry.has("osteology"):
                registry.register("osteology", osteo)
            await _seed_model_registry_record(osteo)
            logger.info("Osteology research demo module registered successfully")
        except FileNotFoundError as e:
            logger.warning(f"Osteology model not found, skipping registration: {e}")
        except ModuleNotFoundError as e:
            logger.warning(
                f"Osteology DL dependency missing ({e}); install with "
                "'pip install --index-url https://download.pytorch.org/whl/cpu -r requirements-dl.txt'"
            )
        except Exception as e:
            logger.error(f"Failed to load osteology module: {e}")

    yield

    # Shutdown
    await close_db()


def _cors_origins() -> list[str]:
    origins = list(settings.allowed_origin_list)
    if (
        not settings.is_production
        and "http://localhost:5173" in origins
        and "http://127.0.0.1:5173" not in origins
    ):
        origins.append("http://127.0.0.1:5173")
    return origins


app = FastAPI(
    title=settings.app_name,
    version=settings.api_version,
    lifespan=lifespan,
)

# Exception handlers
app.add_exception_handler(MediXAIError, medixai_error_handler)
app.add_exception_handler(Exception, unexpected_error_handler)

# Middleware (order matters: outermost first)
app.add_middleware(RequestIDMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins(),
    allow_credentials=False,
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization", "X-Request-ID"],
    expose_headers=["X-Request-ID"],
)

# Routes
app.include_router(build_router())
