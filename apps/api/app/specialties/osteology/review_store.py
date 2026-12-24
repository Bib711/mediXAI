"""Ephemeral review ticket store and isolated SQLite repository for Osteology feedback.

Mirrors the Pulmonology HITL review design:
- Each ``/specialties/osteology/predict-image`` call issues an opaque server-side
  ``review_id`` (``orvw_*``) bound in memory to that exact inference's primary task,
  predicted label, score, model version, and SHA-256 artifact hash.
- Clinician reviews are stored in an isolated SQLite database
  (``osteology_feedback.db`` by default, gitignored via ``*.db``) with a strict
  ``UNIQUE(review_id)`` constraint to prevent duplicate submissions.
- Images, filenames, Grad-CAM/LIME overlays, and client-side symptom inputs are never
  stored or logged by this module.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import math
from pathlib import Path
import secrets
import sqlite3
import threading
import time
from typing import Any

from app.core.config import get_settings
from app.core.errors import ConflictError, FeedbackError, ResourceNotFoundError

_API_ROOT = Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class OsteologyReviewTicket:
    """Server-side binding for one Osteology radiograph inference result."""

    review_id: str
    task_id: str
    task_display_name: str
    predicted_label: str
    target_label: str
    score: float
    model_version: str
    artifact_hash: str
    issued_to_reviewer_id: str | None
    created_at_monotonic: float


class OsteologyReviewTicketStore:
    """Thread-safe bounded LRU/TTL store for server-issued Osteology review tickets."""

    def __init__(self, *, max_entries: int = 2048, ttl_seconds: float = 86_400.0) -> None:
        self._max_entries = max(16, int(max_entries))
        self._ttl_seconds = max(60.0, float(ttl_seconds))
        self._lock = threading.Lock()
        self._tickets: OrderedDict[str, OsteologyReviewTicket] = OrderedDict()

    def _purge_expired_locked(self, now: float) -> None:
        expired = [
            key
            for key, ticket in self._tickets.items()
            if (now - ticket.created_at_monotonic) > self._ttl_seconds
        ]
        for key in expired:
            self._tickets.pop(key, None)

    def issue_from_prediction(
        self,
        prediction: dict[str, Any],
        *,
        reviewer_id: str | None = None,
    ) -> OsteologyReviewTicket:
        """Issue an opaque ``review_id`` bound to the primary task result."""
        results = prediction.get("results") or []
        if not results or not isinstance(results[0], dict):
            raise FeedbackError("Cannot issue review ticket without an Osteology task result.")
        primary = results[0]

        task_id = str(primary.get("task_id", "")).strip()
        task_display_name = str(primary.get("display_name", "")).strip() or task_id
        predicted_label = str(primary.get("predicted_label", "")).strip()
        target_label = str(primary.get("target_label", "")).strip() or predicted_label
        raw_score = primary.get("target_score", primary.get("predicted_score"))
        if not task_id or not predicted_label or raw_score is None:
            raise FeedbackError("Cannot issue review ticket from incomplete Osteology output.")
        score = float(raw_score)
        if not math.isfinite(score):
            raise FeedbackError("Prediction score must be finite to issue a review ticket.")

        model_version = str(prediction.get("model_version", "")).strip()
        artifact_hash = str(primary.get("artifact_hash") or prediction.get("artifact_hash") or "").strip()
        if not model_version or not artifact_hash:
            raise FeedbackError("Cannot issue review ticket without checkpoint version and hash.")

        now = time.monotonic()
        ticket = OsteologyReviewTicket(
            review_id=f"orvw_{secrets.token_urlsafe(24)}",
            task_id=task_id,
            task_display_name=task_display_name,
            predicted_label=predicted_label,
            target_label=target_label,
            score=round(score, 6),
            model_version=model_version,
            artifact_hash=artifact_hash,
            issued_to_reviewer_id=reviewer_id,
            created_at_monotonic=now,
        )

        with self._lock:
            self._purge_expired_locked(now)
            self._tickets[ticket.review_id] = ticket
            while len(self._tickets) > self._max_entries:
                self._tickets.popitem(last=False)

        return ticket

    def get_ticket(self, review_id: str) -> OsteologyReviewTicket | None:
        if not review_id:
            return None
        now = time.monotonic()
        with self._lock:
            self._purge_expired_locked(now)
            ticket = self._tickets.get(review_id)
            if ticket is not None:
                self._tickets.move_to_end(review_id)
            return ticket


class OsteologyFeedbackRepository:
    """Thread-safe SQLite store for de-identified Osteology clinician reviews."""

    def __init__(self, db_path: Path | str) -> None:
        self._db_path = Path(db_path).resolve()
        self._lock = threading.Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self._db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS osteology_feedback (
                    feedback_id TEXT PRIMARY KEY,
                    review_id TEXT NOT NULL UNIQUE,
                    task_id TEXT NOT NULL,
                    task_display_name TEXT NOT NULL,
                    predicted_label TEXT NOT NULL,
                    target_label TEXT NOT NULL,
                    score REAL NOT NULL,
                    model_version TEXT NOT NULL,
                    artifact_hash TEXT NOT NULL,
                    decision TEXT NOT NULL CHECK(decision IN ('accept', 'reject', 'correct')),
                    corrected_finding TEXT,
                    comments TEXT,
                    reviewer_id TEXT NOT NULL,
                    review_status TEXT NOT NULL DEFAULT 'pending',
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS osteology_training_queue (
                    data_id TEXT PRIMARY KEY,
                    feedback_id TEXT NOT NULL UNIQUE,
                    task_id TEXT NOT NULL,
                    task_display_name TEXT NOT NULL,
                    predicted_label TEXT NOT NULL,
                    target_label TEXT NOT NULL,
                    score REAL NOT NULL,
                    decision TEXT NOT NULL,
                    comments TEXT,
                    model_version TEXT NOT NULL,
                    artifact_hash TEXT NOT NULL,
                    verified_by TEXT NOT NULL,
                    added_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def save_feedback(self, record: dict[str, Any]) -> dict[str, Any]:
        try:
            with self._lock, self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO osteology_feedback (
                        feedback_id, review_id, task_id, task_display_name,
                        predicted_label, target_label, score, model_version,
                        artifact_hash, decision, corrected_finding, comments,
                        reviewer_id, review_status, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        record["feedback_id"],
                        record["review_id"],
                        record["task_id"],
                        record["task_display_name"],
                        record["predicted_label"],
                        record["target_label"],
                        record["score"],
                        record["model_version"],
                        record["artifact_hash"],
                        record["decision"],
                        record.get("corrected_finding"),
                        record.get("comments"),
                        record["reviewer_id"],
                        record.get("review_status", "pending"),
                        record["created_at"],
                    ),
                )
                conn.commit()
        except sqlite3.IntegrityError as exc:
            raise ConflictError(
                "Feedback has already been recorded for this Osteology inference."
            ) from exc
        return dict(record)

    def get_by_review_id(self, review_id: str) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM osteology_feedback WHERE review_id = ?",
                (review_id,),
            ).fetchone()
            return dict(row) if row else None

    def get_by_feedback_id(self, feedback_id: str) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM osteology_feedback WHERE feedback_id = ?",
                (feedback_id,),
            ).fetchone()
            return dict(row) if row else None

    def list_feedback(self, *, status: str | None = None) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            if status:
                rows = conn.execute(
                    "SELECT * FROM osteology_feedback WHERE review_status = ? ORDER BY created_at DESC",
                    (status,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM osteology_feedback ORDER BY created_at DESC"
                ).fetchall()
            return [dict(r) for r in rows]

    def verify_feedback(
        self,
        feedback_id: str,
        *,
        new_status: str,
        verified_by: str,
        data_id: str,
        added_at: str,
    ) -> dict[str, Any]:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM osteology_feedback WHERE feedback_id = ?",
                (feedback_id,),
            ).fetchone()
            if not row:
                raise ResourceNotFoundError(f"Osteology feedback '{feedback_id}' not found.")
            conn.execute(
                "UPDATE osteology_feedback SET review_status = ? WHERE feedback_id = ?",
                (new_status, feedback_id),
            )
            if new_status == "verified":
                target_label = (
                    row["corrected_finding"]
                    if row["decision"] == "correct" and row["corrected_finding"]
                    else row["predicted_label"]
                )
                conn.execute(
                    """
                    INSERT OR IGNORE INTO osteology_training_queue (
                        data_id, feedback_id, task_id, task_display_name,
                        predicted_label, target_label, score, decision,
                        comments, model_version, artifact_hash, verified_by, added_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        data_id,
                        feedback_id,
                        row["task_id"],
                        row["task_display_name"],
                        row["predicted_label"],
                        target_label,
                        row["score"],
                        row["decision"],
                        row["comments"],
                        row["model_version"],
                        row["artifact_hash"],
                        verified_by,
                        added_at,
                    ),
                )
            else:
                conn.execute(
                    "DELETE FROM osteology_training_queue WHERE feedback_id = ?",
                    (feedback_id,),
                )
            conn.commit()
            updated = conn.execute(
                "SELECT * FROM osteology_feedback WHERE feedback_id = ?",
                (feedback_id,),
            ).fetchone()
            return dict(updated) if updated else dict(row)

    def list_training_data(self) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM osteology_training_queue ORDER BY added_at DESC"
            ).fetchall()
            return [dict(r) for r in rows]


_ticket_store: OsteologyReviewTicketStore | None = None
_feedback_repo: OsteologyFeedbackRepository | None = None
_singleton_lock = threading.Lock()


def _resolve_feedback_db_path() -> Path:
    raw = get_settings().osteology_feedback_db_path
    p = Path(raw)
    return p if p.is_absolute() else (_API_ROOT / p).resolve()


def get_osteology_ticket_store() -> OsteologyReviewTicketStore:
    global _ticket_store
    with _singleton_lock:
        if _ticket_store is None:
            _ticket_store = OsteologyReviewTicketStore()
        return _ticket_store


def get_osteology_feedback_repo() -> OsteologyFeedbackRepository:
    global _feedback_repo
    with _singleton_lock:
        if _feedback_repo is None:
            _feedback_repo = OsteologyFeedbackRepository(_resolve_feedback_db_path())
        return _feedback_repo
