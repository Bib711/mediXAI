"""Feedback service — captures doctor feedback on assessments.

This milestone: stores with review_status='pending'. No verification yet.
Future pipeline: pending -> verified -> rejected
Verified feedback flows into RetrainingData.
"""
import logging
from typing import Any

from app.repository.feedback_repo import FeedbackRepository
from app.repository.assessment_repo import AssessmentRepository
from app.repository.audit_repo import AuditLogRepository

logger = logging.getLogger("medixai")


class FeedbackService:
    def __init__(
        self,
        feedback_repo: FeedbackRepository,
        assessment_repo: AssessmentRepository,
        audit_repo: AuditLogRepository | None = None,
    ):
        self._feedback_repo = feedback_repo
        self._assessment_repo = assessment_repo
        self._audit_repo = audit_repo

    async def submit_feedback(
        self,
        assessment_id: str,
        doctor_id: str,
        decision: str,
        corrected_diagnosis: str | None = None,
        comments: str | None = None,
        request_id: str | None = None,
    ) -> dict[str, Any]:
        # Validate decision
        if decision not in ("accept", "reject", "correct"):
            raise ValueError(f"Invalid decision: '{decision}'. Must be 'accept', 'reject', or 'correct'.")

        if decision == "correct" and not corrected_diagnosis:
            raise ValueError("Corrected diagnosis is required when decision is 'correct'.")

        # Verify assessment exists
        assessment = await self._assessment_repo.get_by_id(assessment_id)
        if not assessment:
            raise ValueError(f"Assessment '{assessment_id}' not found.")

        # Check for existing feedback
        existing = await self._feedback_repo.get_by_assessment_id(assessment_id)
        if existing:
            raise ValueError(f"Feedback already submitted for assessment '{assessment_id}'.")

        # Store feedback
        feedback = await self._feedback_repo.create({
            "assessment_id": assessment_id,
            "doctor_id": doctor_id,
            "decision": decision,
            "corrected_diagnosis": corrected_diagnosis,
            "comments": comments,
            "review_status": "pending",
        })

        # Audit
        if self._audit_repo:
            await self._audit_repo.create({
                "user_id": doctor_id,
                "action": "feedback_submitted",
                "entity_type": "feedback",
                "entity_id": feedback.feedback_id,
            })

        logger.info(f"Feedback: {decision} for assessment {assessment_id}")

        return {
            "status": "success",
            "data": {
                "feedback_id": feedback.feedback_id,
                "assessment_id": assessment_id,
                "decision": decision,
                "review_status": "pending",
            },
            "meta": {"request_id": request_id},
        }
