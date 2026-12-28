"""Admin governance service aggregating de-identified reviews and training queues.

PRIVACY INVARIANT:
Admin views and exports MUST NEVER include patient identifiers
(patient_id, patient_name, patient_code, date_of_birth, phone, address, or image filenames).
"""
from datetime import datetime, timezone
import logging
from typing import Any
from uuid import uuid4

from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.core.errors import (
    FeedbackError,
    ForbiddenError,
    InputValidationError,
    MediXAIError,
    RateLimitExceededError,
    ResourceNotFoundError,
)
from app.domain.models import Assessment, Feedback, RetrainingData
from app.repository.audit_repo import AuditLogRepository
from app.services.auth_service import AuthService, get_enabled_departments
from app.services.rate_limiter import (
    admin_password_reset_limiter,
    target_password_reset_limiter,
)
from app.specialties.osteology.review_store import get_osteology_feedback_repo
from app.specialties.pulmonology.review_store import get_pulmonology_feedback_repo

logger = logging.getLogger("medixai")

_PII_KEY_BLOCKLIST = {
    "patient_id",
    "patient_name",
    "patient_code",
    "date_of_birth",
    "dob",
    "phone",
    "address",
    "filename",
    "image_filename",
}


def _strip_pii_dict(raw: dict[str, Any] | None) -> dict[str, Any]:
    """Return a clean dict excluding any patient-identifying keys."""
    if not isinstance(raw, dict):
        return {}
    return {
        str(k): v
        for k, v in raw.items()
        if str(k).lower() not in _PII_KEY_BLOCKLIST
    }


class AdminService:
    """Provides privacy-preserving clinician review verification and training queue access."""

    def __init__(self, db: AsyncSession) -> None:
        self._db = db
        self._audit_repo = AuditLogRepository(db)

    async def list_reviews(
        self,
        *,
        specialty: str | None = None,
        review_status: str | None = None,
    ) -> list[dict[str, Any]]:
        """Aggregate de-identified reviews across Cardiology and Pulmonology."""
        items: list[dict[str, Any]] = []
        spec_filter = specialty.strip().lower() if specialty else None
        status_filter = review_status.strip().lower() if review_status else None

        if spec_filter in (None, "", "cardiology"):
            stmt = (
                select(Feedback)
                .options(
                    selectinload(Feedback.assessment).selectinload(Assessment.model_version),
                    selectinload(Feedback.doctor),
                )
                .order_by(Feedback.created_at.desc())
            )
            if status_filter:
                stmt = stmt.where(Feedback.review_status == status_filter)
            result = await self._db.execute(stmt)
            for fb in result.scalars().all():
                a = fb.assessment
                # Explicitly omit a.patient and a.patient_id to enforce zero patient PII
                items.append(
                    {
                        "specialty": "cardiology",
                        "feedback_id": fb.feedback_id,
                        "source_ref": fb.assessment_id,
                        "decision": fb.decision,
                        "predicted_label": a.prediction if a else "Cardiology Prediction",
                        "predicted_score": round(float(a.probability), 2) if a else None,
                        "corrected_label": fb.corrected_diagnosis,
                        "comments": fb.comments,
                        "review_status": fb.review_status,
                        "doctor_ref": fb.doctor.name if fb.doctor else fb.doctor_id,
                        "model_version": (
                            a.model_version.version_number if a and a.model_version else None
                        ),
                        "clinical_snapshot": _strip_pii_dict(a.input_summary if a else None),
                        "created_at": fb.created_at.isoformat() if fb.created_at else None,
                    }
                )

        if spec_filter in (None, "", "pulmonology"):
            pulm_repo = get_pulmonology_feedback_repo()
            for row in pulm_repo.list_feedback(status=status_filter or None):
                items.append(
                    {
                        "specialty": "pulmonology",
                        "feedback_id": row["feedback_id"],
                        "source_ref": row["review_id"],
                        "decision": row["decision"],
                        "predicted_label": row["finding_display_name"],
                        "predicted_score": round(float(row["score"]) * 100.0, 2),
                        "corrected_label": row["corrected_finding"],
                        "comments": row["comments"],
                        "review_status": row["review_status"],
                        "doctor_ref": row["reviewer_id"],
                        "model_version": row["model_version"],
                        "clinical_snapshot": {
                            "finding_label_id": row["finding_label_id"],
                            "calibrated_probability_pct": round(float(row["score"]) * 100.0, 2),
                            "artifact_hash_prefix": str(row["artifact_hash"])[:12],
                        },
                        "created_at": row["created_at"],
                    }
                )

        if spec_filter in (None, "", "osteology"):
            osteo_repo = get_osteology_feedback_repo()
            for row in osteo_repo.list_feedback(status=status_filter or None):
                items.append(
                    {
                        "specialty": "osteology",
                        "feedback_id": row["feedback_id"],
                        "source_ref": row["review_id"],
                        "decision": row["decision"],
                        "predicted_label": f"{row['task_display_name']}: {row['predicted_label']}",
                        "predicted_score": round(float(row["score"]) * 100.0, 2),
                        "corrected_label": row["corrected_finding"],
                        "comments": row["comments"],
                        "review_status": row["review_status"],
                        "doctor_ref": row["reviewer_id"],
                        "model_version": row["model_version"],
                        "clinical_snapshot": {
                            "task_id": row["task_id"],
                            "target_label": row["target_label"],
                            "score_pct": round(float(row["score"]) * 100.0, 2),
                            "artifact_hash_prefix": str(row["artifact_hash"])[:12],
                        },
                        "created_at": row["created_at"],
                    }
                )

        items.sort(key=lambda r: r.get("created_at") or "", reverse=True)
        return items

    async def verify_review(
        self,
        *,
        specialty: str,
        feedback_id: str,
        review_status: str,
        admin_user: dict[str, Any],
        ip_address: str | None = None,
    ) -> dict[str, Any]:
        """Approve (verified -> store for future training) or reject a doctor's review."""
        cleaned_spec = specialty.strip().lower()
        cleaned_status = review_status.strip().lower()
        if cleaned_status not in {"verified", "rejected"}:
            raise FeedbackError("Admin decision must be 'verified' or 'rejected'.")

        if cleaned_spec == "cardiology":
            stmt = (
                select(Feedback)
                .options(selectinload(Feedback.assessment))
                .where(Feedback.feedback_id == feedback_id)
            )
            result = await self._db.execute(stmt)
            fb = result.scalar_one_or_none()
            if fb is None:
                raise ResourceNotFoundError(f"Cardiology feedback '{feedback_id}' not found.")

            fb.review_status = cleaned_status
            if cleaned_status == "verified":
                existing_td = await self._db.execute(
                    select(RetrainingData).where(RetrainingData.feedback_id == fb.feedback_id)
                )
                if existing_td.scalar_one_or_none() is None:
                    assessment = fb.assessment
                    target_label = fb.corrected_diagnosis or (
                        assessment.prediction if assessment else fb.decision
                    )
                    self._db.add(
                        RetrainingData(
                            feedback_id=fb.feedback_id,
                            data_type="clinical",
                            data_path=f"deidentified://cardiology/{fb.feedback_id}",
                            label=target_label,
                        )
                    )
            await self._db.flush()

            await self._audit_repo.create(
                {
                    "user_id": admin_user["id"],
                    "action": f"admin_review_{cleaned_status}",
                    "entity_type": "cardiology_feedback",
                    "entity_id": fb.feedback_id,
                    "ip_address": ip_address,
                }
            )
            return {
                "specialty": "cardiology",
                "feedback_id": fb.feedback_id,
                "review_status": fb.review_status,
            }

        if cleaned_spec == "pulmonology":
            now_iso = datetime.now(timezone.utc).isoformat()
            pulm_repo = get_pulmonology_feedback_repo()
            await self._audit_repo.create(
                {
                    "user_id": admin_user["id"],
                    "action": f"admin_review_{cleaned_status}",
                    "entity_type": "pulmonology_feedback",
                    "entity_id": feedback_id,
                    "ip_address": ip_address,
                }
            )
            updated = pulm_repo.verify_feedback(
                feedback_id,
                new_status=cleaned_status,
                verified_by=str(admin_user["id"]),
                data_id=f"ptd_{uuid4().hex[:16]}",
                added_at=now_iso,
            )
            return {
                "specialty": "pulmonology",
                "feedback_id": updated["feedback_id"],
                "review_status": updated["review_status"],
            }

        if cleaned_spec == "osteology":
            now_iso = datetime.now(timezone.utc).isoformat()
            osteo_repo = get_osteology_feedback_repo()
            await self._audit_repo.create(
                {
                    "user_id": admin_user["id"],
                    "action": f"admin_review_{cleaned_status}",
                    "entity_type": "osteology_feedback",
                    "entity_id": feedback_id,
                    "ip_address": ip_address,
                }
            )
            updated = osteo_repo.verify_feedback(
                feedback_id,
                new_status=cleaned_status,
                verified_by=str(admin_user["id"]),
                data_id=f"otd_{uuid4().hex[:16]}",
                added_at=now_iso,
            )
            return {
                "specialty": "osteology",
                "feedback_id": updated["feedback_id"],
                "review_status": updated["review_status"],
            }

        raise ResourceNotFoundError(f"Unknown review specialty '{specialty}'.")

    async def list_training_data(self) -> dict[str, Any]:
        """Return de-identified reviews queued for future model retraining across specialties."""
        entries: list[dict[str, Any]] = []

        stmt = (
            select(RetrainingData)
            .options(
                selectinload(RetrainingData.feedback)
                .selectinload(Feedback.assessment)
                .selectinload(Assessment.model_version)
            )
            .order_by(RetrainingData.added_at.desc())
        )
        res = await self._db.execute(stmt)
        cardio_rows = list(res.scalars().all())
        for td in cardio_rows:
            fb = td.feedback
            a = fb.assessment if fb else None
            entries.append(
                {
                    "data_id": td.data_id,
                    "specialty": "cardiology",
                    "feedback_id": td.feedback_id,
                    "source_ref": fb.assessment_id if fb else None,
                    "data_type": td.data_type,
                    "target_label": td.label,
                    "original_prediction": a.prediction if a else None,
                    "predicted_score": round(float(a.probability), 2) if a else None,
                    "decision": fb.decision if fb else None,
                    "comments": fb.comments if fb else None,
                    "model_version": (
                        a.model_version.version_number if a and a.model_version else None
                    ),
                    "clinical_snapshot": _strip_pii_dict(a.input_summary if a else None),
                    "added_at": td.added_at.isoformat() if td.added_at else None,
                }
            )

        pulm_rows = get_pulmonology_feedback_repo().list_training_data()
        for row in pulm_rows:
            entries.append(
                {
                    "data_id": row["data_id"],
                    "specialty": "pulmonology",
                    "feedback_id": row["feedback_id"],
                    "source_ref": None,
                    "data_type": "image",
                    "target_label": row["target_label"],
                    "original_prediction": row["finding_display_name"],
                    "predicted_score": round(float(row["score"]) * 100.0, 2),
                    "decision": row["decision"],
                    "comments": row["comments"],
                    "model_version": row["model_version"],
                    "clinical_snapshot": {
                        "finding_label_id": row["finding_label_id"],
                        "artifact_hash_prefix": str(row["artifact_hash"])[:12],
                    },
                    "added_at": row["added_at"],
                }
            )

        osteo_rows = get_osteology_feedback_repo().list_training_data()
        for row in osteo_rows:
            entries.append(
                {
                    "data_id": row["data_id"],
                    "specialty": "osteology",
                    "feedback_id": row["feedback_id"],
                    "source_ref": None,
                    "data_type": "image",
                    "target_label": row["target_label"],
                    "original_prediction": f"{row['task_display_name']}: {row['predicted_label']}",
                    "predicted_score": round(float(row["score"]) * 100.0, 2),
                    "decision": row["decision"],
                    "comments": row["comments"],
                    "model_version": row["model_version"],
                    "clinical_snapshot": {
                        "task_id": row["task_id"],
                        "artifact_hash_prefix": str(row["artifact_hash"])[:12],
                    },
                    "added_at": row["added_at"],
                }
            )

        entries.sort(key=lambda r: r.get("added_at") or "", reverse=True)
        return {
            "items": entries,
            "summary": {
                "total": len(entries),
                "cardiology_count": len(cardio_rows),
                "pulmonology_count": len(pulm_rows),
                "osteology_count": len(osteo_rows),
            },
        }

    async def list_doctors(self) -> dict[str, Any]:
        """List registered clinical doctors along with enabled department IDs."""
        doctors = await AuthService(self._db).list_doctors()
        return {
            "items": doctors,
            "enabled_departments": get_enabled_departments(),
        }

    async def create_doctor(
        self,
        *,
        name: str,
        email: str,
        password: str,
        department: str,
        authorized_departments: list[str] | None = None,
        registration_number: str | None = None,
        phone: str | None = None,
        admin_user: dict[str, Any],
        ip_address: str | None = None,
    ) -> dict[str, Any]:
        """Create a doctor account assigned to a department (requiring first-login confirmation)."""
        doctor = await AuthService(self._db).register(
            name=name,
            email=email,
            password=password,
            role="doctor",
            department=department,
            authorized_departments=authorized_departments,
            registration_number=registration_number,
            phone=phone,
            department_confirmed=False,
        )
        await self._audit_repo.create(
            {
                "user_id": admin_user["id"],
                "action": "admin_doctor_created",
                "entity_type": "user",
                "entity_id": doctor["user_id"],
                "ip_address": ip_address,
            }
        )
        return doctor

    async def list_assistants(self) -> dict[str, Any]:
        """List registered department assistants along with enabled department IDs."""
        assistants = await AuthService(self._db).list_assistants()
        return {
            "items": assistants,
            "enabled_departments": get_enabled_departments(),
        }

    async def create_assistant(
        self,
        *,
        name: str,
        email: str,
        password: str,
        department: str,
        registration_number: str | None = None,
        phone: str | None = None,
        admin_user: dict[str, Any],
        ip_address: str | None = None,
    ) -> dict[str, Any]:
        """Create a department assistant account assigned to an enabled clinical department."""
        assistant = await AuthService(self._db).register(
            name=name,
            email=email,
            password=password,
            role="assistant",
            department=department,
            registration_number=registration_number,
            phone=phone,
            department_confirmed=True,
        )
        await self._audit_repo.create(
            {
                "user_id": admin_user["id"],
                "action": "admin_assistant_created",
                "entity_type": "user",
                "entity_id": assistant["user_id"],
                "ip_address": ip_address,
            }
        )
        return assistant

    async def assign_assistant_department(
        self,
        *,
        user_id: str,
        department: str,
        admin_user: dict[str, Any],
        ip_address: str | None = None,
    ) -> dict[str, Any]:
        """Assign or reassign a department assistant account to a department."""
        updated = await AuthService(self._db).assign_assistant_department(
            user_id=user_id,
            department=department,
        )
        await self._audit_repo.create(
            {
                "user_id": admin_user["id"],
                "action": "admin_assistant_department_assigned",
                "entity_type": "user",
                "entity_id": user_id,
                "ip_address": ip_address,
            }
        )
        return updated

    async def _audit_password_reset(
        self,
        *,
        admin_id: str,
        target_user_id: str,
        target_role: str,
        succeeded: bool,
        ip_address: str | None,
        commit_immediately: bool = False,
    ) -> None:
        safe_role = (target_role or "unknown").strip().lower() or "unknown"
        try:
            await self._audit_repo.create(
                {
                    "user_id": admin_id,
                    "action": (
                        "admin_password_reset_succeeded"
                        if succeeded
                        else "admin_password_reset_failed"
                    ),
                    "entity_type": f"user:{safe_role}",
                    "entity_id": target_user_id,
                    "ip_address": ip_address,
                }
            )
            if commit_immediately:
                await self._db.commit()
        except SQLAlchemyError as exc:
            await self._db.rollback()
            logger.error(
                "Unable to persist password reset audit log: admin_id=%s target_user_id=%s err=%s",
                admin_id,
                target_user_id,
                type(exc).__name__,
            )
            if succeeded:
                raise MediXAIError(
                    "Database update failed while recording the password change. Please try again.",
                    code="database_error",
                ) from exc

    async def reset_user_password(
        self,
        *,
        user_id: str,
        new_password: str,
        confirm_password: str,
        admin_user: dict[str, Any],
        ip_address: str | None = None,
    ) -> dict[str, Any]:
        """Rate-limit, validate, reset a doctor/assistant password, and audit outcome."""
        admin_id = str(admin_user["id"])
        clean_target_id = user_id.strip()

        auth = AuthService(self._db)
        target_user = await auth.get_user_by_id(clean_target_id)
        target_role = (target_user.role if target_user else "unknown").lower()

        admin_allowed, admin_retry = admin_password_reset_limiter.check_and_record(
            f"admin:{admin_id}"
        )
        if not admin_allowed:
            logger.warning(
                "Admin password reset rate-limited: admin_id=%s target_user_id=%s target_role=%s",
                admin_id,
                clean_target_id,
                target_role,
            )
            await self._audit_password_reset(
                admin_id=admin_id,
                target_user_id=clean_target_id,
                target_role=target_role,
                succeeded=False,
                ip_address=ip_address,
                commit_immediately=True,
            )
            raise RateLimitExceededError(
                f"Too many password reset attempts. Please wait {admin_retry} seconds.",
                retry_after_seconds=admin_retry,
            )

        target_allowed, target_retry = target_password_reset_limiter.check_and_record(
            f"target:{admin_id}:{clean_target_id}"
        )
        if not target_allowed:
            logger.warning(
                "Target password reset rate-limited: admin_id=%s target_user_id=%s target_role=%s",
                admin_id,
                clean_target_id,
                target_role,
            )
            await self._audit_password_reset(
                admin_id=admin_id,
                target_user_id=clean_target_id,
                target_role=target_role,
                succeeded=False,
                ip_address=ip_address,
                commit_immediately=True,
            )
            raise RateLimitExceededError(
                f"Too many password reset attempts for this user. Please wait {target_retry} seconds.",
                retry_after_seconds=target_retry,
            )

        try:
            result = await auth.admin_reset_password(
                user_id=clean_target_id,
                new_password=new_password,
                confirm_password=confirm_password,
            )
        except LookupError as exc:
            logger.warning(
                "Admin password reset failed (not found): admin_id=%s target_user_id=%s",
                admin_id,
                clean_target_id,
            )
            await self._audit_password_reset(
                admin_id=admin_id,
                target_user_id=clean_target_id,
                target_role="unknown",
                succeeded=False,
                ip_address=ip_address,
                commit_immediately=True,
            )
            raise ResourceNotFoundError(str(exc)) from exc
        except PermissionError as exc:
            logger.warning(
                "Admin password reset blocked (forbidden role): admin_id=%s target_user_id=%s target_role=%s",
                admin_id,
                clean_target_id,
                target_role,
            )
            await self._audit_password_reset(
                admin_id=admin_id,
                target_user_id=clean_target_id,
                target_role=target_role,
                succeeded=False,
                ip_address=ip_address,
                commit_immediately=True,
            )
            raise ForbiddenError(str(exc)) from exc
        except ValueError as exc:
            logger.warning(
                "Admin password reset failed (validation): admin_id=%s target_user_id=%s target_role=%s",
                admin_id,
                clean_target_id,
                target_role,
            )
            await self._audit_password_reset(
                admin_id=admin_id,
                target_user_id=clean_target_id,
                target_role=target_role,
                succeeded=False,
                ip_address=ip_address,
                commit_immediately=True,
            )
            raise InputValidationError(str(exc)) from exc
        except SQLAlchemyError as exc:
            await self._db.rollback()
            logger.error(
                "Admin password reset database error: admin_id=%s target_user_id=%s err=%s",
                admin_id,
                clean_target_id,
                type(exc).__name__,
            )
            raise MediXAIError(
                "Database update failed while saving the new password. Please try again.",
                code="database_error",
            ) from exc

        await self._audit_password_reset(
            admin_id=admin_id,
            target_user_id=result["user_id"],
            target_role=result["role"],
            succeeded=True,
            ip_address=ip_address,
            commit_immediately=True,
        )
        return result
