"""Service layer for authenticated Pulmonology clinician research reviews."""
from __future__ import annotations

from datetime import datetime, timezone
import logging
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.errors import (
    ConflictError,
    FeedbackError,
    ResourceNotFoundError,
    UnauthorizedError,
)
from app.repository.audit_repo import AuditLogRepository
from app.specialties.pulmonology.review_store import (
    PulmonologyFeedbackRepository,
    PulmonologyReviewTicketStore,
    get_pulmonology_feedback_repo,
    get_pulmonology_ticket_store,
)

logger = logging.getLogger("medixai")

VALID_DECISIONS = ("accept", "reject", "correct")
MAX_CORRECTED_FINDING_LEN = 120
MAX_COMMENTS_LEN = 2000


class PulmonologyFeedbackRequest(BaseModel):
    """Clinician review submission bound server-side to an opaque ``review_id``."""

    model_config = ConfigDict(extra="ignore")

    review_id: str = Field(..., min_length=1, max_length=128)
    decision: str = Field(..., description="accept | reject | correct")
    corrected_finding: str | None = Field(default=None, max_length=256)
    comments: str | None = Field(default=None, max_length=4000)


def _clean_optional_text(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = value.strip()
    return cleaned if cleaned else None


class PulmonologyFeedbackService:
    """Validates, server-binds, persists, and audits Pulmonology clinician reviews."""

    def __init__(
        self,
        db: AsyncSession,
        ticket_store: PulmonologyReviewTicketStore | None = None,
        feedback_repo: PulmonologyFeedbackRepository | None = None,
    ) -> None:
        self._db = db
        self._audit_repo = AuditLogRepository(db)
        self._tickets = ticket_store or get_pulmonology_ticket_store()
        self._repo = feedback_repo or get_pulmonology_feedback_repo()

    async def submit_feedback(
        self,
        payload: PulmonologyFeedbackRequest,
        reviewer: dict[str, Any],
        ip_address: str | None = None,
    ) -> dict[str, Any]:
        """Validate and persist one clinician review bound to the server inference ticket."""
        review_id = payload.review_id.strip()
        if not review_id:
            raise FeedbackError("Review ID is required.")

        decision = payload.decision.strip().lower()
        if decision not in VALID_DECISIONS:
            raise FeedbackError("Decision must be 'accept', 'reject', or 'correct'.")

        comments = _clean_optional_text(payload.comments)
        if comments is not None and len(comments) > MAX_COMMENTS_LEN:
            raise FeedbackError(f"Comments must be {MAX_COMMENTS_LEN} characters or fewer.")

        corrected_finding = _clean_optional_text(payload.corrected_finding)
        if decision == "reject" and not comments:
            raise FeedbackError("A clinical reason in comments is required when rejecting a finding.")

        if decision == "correct":
            if not corrected_finding:
                raise FeedbackError(
                    "A corrected finding is required when submitting a correction."
                )
            if len(corrected_finding) > MAX_CORRECTED_FINDING_LEN or any(
                ord(ch) < 32 for ch in corrected_finding
            ):
                raise FeedbackError(
                    f"Corrected finding must be a single line of {MAX_CORRECTED_FINDING_LEN} characters or fewer."
                )
        else:
            corrected_finding = None

        existing = self._repo.get_by_review_id(review_id)
        if existing is not None:
            raise ConflictError(
                "Feedback has already been recorded for this Pulmonology inference."
            )

        ticket = self._tickets.get_ticket(review_id)
        if ticket is None:
            raise ResourceNotFoundError(
                "Unknown or expired Pulmonology review ID. Re-run chest X-ray inference to submit feedback."
            )

        if (
            ticket.issued_to_reviewer_id is not None
            and ticket.issued_to_reviewer_id != reviewer["id"]
        ):
            raise UnauthorizedError(
                "Signed-in clinician does not match the session bound to this inference."
            )

        record = {
            "feedback_id": f"pfb_{uuid4().hex[:16]}",
            "review_id": ticket.review_id,
            "finding_label_id": ticket.finding_label_id,
            "finding_display_name": ticket.finding_display_name,
            "score": round(float(ticket.score), 6),
            "model_version": ticket.model_version,
            "artifact_hash": ticket.artifact_hash,
            "decision": decision,
            "corrected_finding": corrected_finding,
            "comments": comments,
            "reviewer_id": str(reviewer["id"]),
            "review_status": "pending",
            "created_at": datetime.now(timezone.utc).isoformat(),
        }

        # Record strictly non-PII operational audit metadata in the shared AuditLog
        # before writing to the isolated feedback DB so any SQL error rolls back cleanly.
        await self._audit_repo.create(
            {
                "user_id": str(reviewer["id"]),
                "action": "pulmonology_feedback_submitted",
                "entity_type": "pulmonology_feedback",
                "entity_id": record["feedback_id"],
                "ip_address": ip_address,
            }
        )

        saved = self._repo.insert_feedback(record)

        # Operational log excludes comments, corrected text, images, filenames, overlays, and symptoms.
        logger.info(
            "Pulmonology clinician review recorded: feedback_id=%s review_id=%s finding=%s decision=%s reviewer_id=%s model_version=%s",
            saved["feedback_id"],
            saved["review_id"],
            saved["finding_label_id"],
            saved["decision"],
            saved["reviewer_id"],
            saved["model_version"],
        )

        return saved

    def get_feedback_for_review(self, review_id: str) -> dict[str, Any]:
        """Retrieve an already-recorded review by its opaque ``review_id``."""
        cleaned = review_id.strip()
        if not cleaned:
            raise FeedbackError("Review ID is required.")
        existing = self._repo.get_by_review_id(cleaned)
        if existing is None:
            raise ResourceNotFoundError("No clinician review recorded for this review ID.")
        return existing
