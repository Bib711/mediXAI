"""Ephemeral review ticket store and isolated SQLite repository for Pulmonology feedback.

Architecture note:
- Pulmonary image inference is ephemeral and does not create rows in the shared
  11-table SRS clinical database (``assessments`` / ``feedback``).
- Each ``/specialties/pulmonology/predict-image`` call issues an opaque server-side
  ``review_id`` bound in memory to that exact inference's top finding, calibrated score,
  model checkpoint version, and SHA-256 artifact hash.
- Clinician reviews are persisted in a dedicated isolated SQLite database
  (``pulmonology_feedback.db`` by default, gitignored via ``*.db``) with a strict
  ``UNIQUE(review_id)`` constraint to prevent duplicate submissions.
- Images, filenames, Grad-CAM/LIME overlays, and client-side symptom inputs are never
  accepted, stored, or logged by this module.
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
class PulmonologyReviewTicket:
    """Server-side binding for one ephemeral Pulmonology inference result."""

    review_id: str
    finding_label_id: str
    finding_display_name: str
    score: float
    model_version: str
    artifact_hash: str
    issued_to_reviewer_id: str | None
    created_at_monotonic: float


class PulmonologyReviewTicketStore:
    """Thread-safe bounded LRU/TTL store for server-issued Pulmonology review tickets."""

    def __init__(self, *, max_entries: int = 2048, ttl_seconds: float = 86_400.0) -> None:
        self._max_entries = max(16, int(max_entries))
        self._ttl_seconds = max(60.0, float(ttl_seconds))
        self._lock = threading.Lock()
        self._tickets: OrderedDict[str, PulmonologyReviewTicket] = OrderedDict()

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
    ) -> PulmonologyReviewTicket:
        """Issue an opaque ``review_id`` bound to the exact inference summary."""
        summary = prediction.get("summary") or {}
        top_finding = summary.get("top_finding")
        if not isinstance(top_finding, dict):
            raise FeedbackError("Cannot issue review ticket without a ranked top finding.")

        label_id = str(top_finding.get("label_id", "")).strip()
        display_name = str(top_finding.get("display_name", "")).strip() or label_id
        raw_score = top_finding.get("calibrated_score")
        if not label_id or raw_score is None:
            raise FeedbackError("Cannot issue review ticket from incomplete top finding metadata.")
        score = float(raw_score)
        if not math.isfinite(score):
            raise FeedbackError("Top finding score must be finite to issue a review ticket.")

        model_version = str(prediction.get("model_version", "")).strip()
        artifact_hash = str(prediction.get("artifact_hash", "")).strip()
        if not model_version or not artifact_hash:
            raise FeedbackError("Cannot issue review ticket without checkpoint version and hash.")

        now = time.monotonic()
        ticket = PulmonologyReviewTicket(
            review_id=f"prvw_{secrets.token_urlsafe(24)}",
            finding_label_id=label_id,
            finding_display_name=display_name,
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

    def get_ticket(self, review_id: str) -> PulmonologyReviewTicket | None:
        """Return an active server-bound ticket for ``review_id`` or None if missing/expired."""
        if not review_id:
            return None
        now = time.monotonic()
        with self._lock:
            self._purge_expired_locked(now)
            ticket = self._tickets.get(review_id)
            if ticket is not None:
                self._tickets.move_to_end(review_id)
            return ticket

    def clear(self) -> None:
        """Clear all in-memory tickets (intended for test isolation)."""
        with self._lock:
            self._tickets.clear()


class PulmonologyFeedbackRepository:
    """Thread-safe SQLite store for persisted Pulmonology clinician research reviews."""

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        self._lock = threading.Lock()
        self._initialized = False

    @property
    def db_path(self) -> Path:
        return self._db_path

    def _connect(self) -> sqlite3.Connection:
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self._db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _ensure_schema_locked(self, conn: sqlite3.Connection) -> None:
        if self._initialized:
            return
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS pulmonology_feedback (
                feedback_id TEXT PRIMARY KEY,
                review_id TEXT NOT NULL UNIQUE,
                finding_label_id TEXT NOT NULL,
                finding_display_name TEXT NOT NULL,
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
            "CREATE INDEX IF NOT EXISTS idx_pulm_fb_reviewer ON pulmonology_feedback(reviewer_id)"
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS pulmonology_training_queue (
                data_id TEXT PRIMARY KEY,
                feedback_id TEXT NOT NULL UNIQUE,
                finding_label_id TEXT NOT NULL,
                finding_display_name TEXT NOT NULL,
                score REAL NOT NULL,
                model_version TEXT NOT NULL,
                artifact_hash TEXT NOT NULL,
                decision TEXT NOT NULL,
                target_label TEXT NOT NULL,
                comments TEXT,
                verified_by TEXT NOT NULL,
                added_at TEXT NOT NULL
            )
            """
        )
        conn.commit()
        self._initialized = True

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "feedback_id": str(row["feedback_id"]),
            "review_id": str(row["review_id"]),
            "finding_label_id": str(row["finding_label_id"]),
            "finding_display_name": str(row["finding_display_name"]),
            "score": float(row["score"]),
            "model_version": str(row["model_version"]),
            "artifact_hash": str(row["artifact_hash"]),
            "decision": str(row["decision"]),
            "corrected_finding": (
                str(row["corrected_finding"]) if row["corrected_finding"] is not None else None
            ),
            "comments": str(row["comments"]) if row["comments"] is not None else None,
            "reviewer_id": str(row["reviewer_id"]),
            "review_status": str(row["review_status"]),
            "created_at": str(row["created_at"]),
        }

    def get_by_review_id(self, review_id: str) -> dict[str, Any] | None:
        with self._lock:
            conn = self._connect()
            try:
                self._ensure_schema_locked(conn)
                row = conn.execute(
                    "SELECT * FROM pulmonology_feedback WHERE review_id = ?",
                    (review_id,),
                ).fetchone()
                return self._row_to_dict(row) if row is not None else None
            finally:
                conn.close()

    def insert_feedback(self, record: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            conn = self._connect()
            try:
                self._ensure_schema_locked(conn)
                try:
                    conn.execute(
                        """
                        INSERT INTO pulmonology_feedback (
                            feedback_id,
                            review_id,
                            finding_label_id,
                            finding_display_name,
                            score,
                            model_version,
                            artifact_hash,
                            decision,
                            corrected_finding,
                            comments,
                            reviewer_id,
                            review_status,
                            created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            record["feedback_id"],
                            record["review_id"],
                            record["finding_label_id"],
                            record["finding_display_name"],
                            float(record["score"]),
                            record["model_version"],
                            record["artifact_hash"],
                            record["decision"],
                            record["corrected_finding"],
                            record["comments"],
                            record["reviewer_id"],
                            record["review_status"],
                            record["created_at"],
                        ),
                    )
                    conn.commit()
                except sqlite3.IntegrityError as exc:
                    conn.rollback()
                    raise ConflictError(
                        "Feedback has already been recorded for this Pulmonology inference."
                    ) from exc

                row = conn.execute(
                    "SELECT * FROM pulmonology_feedback WHERE feedback_id = ?",
                    (record["feedback_id"],),
                ).fetchone()
                if row is None:
                    raise RuntimeError("Inserted Pulmonology feedback row could not be read back.")
                return self._row_to_dict(row)
            finally:
                conn.close()

    def list_feedback(self, status: str | None = None) -> list[dict[str, Any]]:
        """List de-identified Pulmonology clinician reviews newest-first."""
        with self._lock:
            conn = self._connect()
            try:
                self._ensure_schema_locked(conn)
                if status:
                    rows = conn.execute(
                        "SELECT * FROM pulmonology_feedback WHERE review_status = ? ORDER BY created_at DESC",
                        (status,),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        "SELECT * FROM pulmonology_feedback ORDER BY created_at DESC"
                    ).fetchall()
                return [self._row_to_dict(r) for r in rows]
            finally:
                conn.close()

    def verify_feedback(
        self,
        feedback_id: str,
        *,
        new_status: str,
        verified_by: str,
        data_id: str,
        added_at: str,
    ) -> dict[str, Any]:
        """Update Pulmonology review verification status and enqueue verified labels for future training."""
        if new_status not in {"verified", "rejected"}:
            raise FeedbackError("Verification status must be 'verified' or 'rejected'.")

        with self._lock:
            conn = self._connect()
            try:
                self._ensure_schema_locked(conn)
                row = conn.execute(
                    "SELECT * FROM pulmonology_feedback WHERE feedback_id = ?",
                    (feedback_id,),
                ).fetchone()
                if row is None:
                    raise ResourceNotFoundError(
                        f"Pulmonology feedback '{feedback_id}' not found."
                    )

                conn.execute(
                    "UPDATE pulmonology_feedback SET review_status = ? WHERE feedback_id = ?",
                    (new_status, feedback_id),
                )

                if new_status == "verified":
                    target_label = (
                        str(row["corrected_finding"]).strip()
                        if row["corrected_finding"]
                        else str(row["finding_display_name"])
                    )
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO pulmonology_training_queue (
                            data_id,
                            feedback_id,
                            finding_label_id,
                            finding_display_name,
                            score,
                            model_version,
                            artifact_hash,
                            decision,
                            target_label,
                            comments,
                            verified_by,
                            added_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            data_id,
                            str(row["feedback_id"]),
                            str(row["finding_label_id"]),
                            str(row["finding_display_name"]),
                            float(row["score"]),
                            str(row["model_version"]),
                            str(row["artifact_hash"]),
                            str(row["decision"]),
                            target_label,
                            str(row["comments"]) if row["comments"] is not None else None,
                            verified_by,
                            added_at,
                        ),
                    )
                conn.commit()
                updated = conn.execute(
                    "SELECT * FROM pulmonology_feedback WHERE feedback_id = ?",
                    (feedback_id,),
                ).fetchone()
                return self._row_to_dict(updated)  # type: ignore[arg-type]
            finally:
                conn.close()

    def list_training_data(self) -> list[dict[str, Any]]:
        """List verified Pulmonology entries queued for future retraining (zero patient PII)."""
        with self._lock:
            conn = self._connect()
            try:
                self._ensure_schema_locked(conn)
                rows = conn.execute(
                    "SELECT * FROM pulmonology_training_queue ORDER BY added_at DESC"
                ).fetchall()
                return [
                    {
                        "data_id": str(r["data_id"]),
                        "feedback_id": str(r["feedback_id"]),
                        "finding_label_id": str(r["finding_label_id"]),
                        "finding_display_name": str(r["finding_display_name"]),
                        "score": float(r["score"]),
                        "model_version": str(r["model_version"]),
                        "artifact_hash": str(r["artifact_hash"]),
                        "decision": str(r["decision"]),
                        "target_label": str(r["target_label"]),
                        "comments": str(r["comments"]) if r["comments"] is not None else None,
                        "verified_by": str(r["verified_by"]),
                        "added_at": str(r["added_at"]),
                    }
                    for r in rows
                ]
            finally:
                conn.close()


_CACHE_LOCK = threading.Lock()
_TICKET_STORE = PulmonologyReviewTicketStore()
_REPO_CACHE: dict[Path, PulmonologyFeedbackRepository] = {}


def resolve_pulmonology_feedback_db_path() -> Path:
    """Resolve the configured SQLite database path for Pulmonology reviews."""
    raw = get_settings().pulmonology_feedback_db_path
    path = Path(raw)
    if not path.is_absolute():
        path = _API_ROOT / path
    return path.resolve()


def get_pulmonology_ticket_store() -> PulmonologyReviewTicketStore:
    """Return the process-wide Pulmonology review ticket store."""
    return _TICKET_STORE


def get_pulmonology_feedback_repo() -> PulmonologyFeedbackRepository:
    """Return a repository bound to the currently configured Pulmonology feedback DB path."""
    db_path = resolve_pulmonology_feedback_db_path()
    with _CACHE_LOCK:
        repo = _REPO_CACHE.get(db_path)
        if repo is None:
            repo = PulmonologyFeedbackRepository(db_path)
            _REPO_CACHE[db_path] = repo
        return repo


def reset_pulmonology_review_caches() -> None:
    """Clear in-memory review tickets and cached SQLite repository handles (tests only)."""
    _TICKET_STORE.clear()
    with _CACHE_LOCK:
        _REPO_CACHE.clear()
