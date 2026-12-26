"""Tests for Osteology image quality checks, review tickets, and SQLite HITL feedback."""
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from app.core.errors import ConflictError, ResourceNotFoundError
from app.specialties.osteology.review_store import (
    OsteologyFeedbackRepository,
    OsteologyReviewTicketStore,
)
from app.specialties.osteology.validator import inspect_xray_quality


def _make_png(size: tuple[int, int] = (240, 240)) -> bytes:
    arr = np.linspace(30, 220, size[0], dtype=np.float32)[:, None]
    arr = np.broadcast_to(arr, size).copy()
    arr[size[0] // 3 : 2 * size[0] // 3, size[1] // 3 : 2 * size[1] // 3] = 240
    buf = BytesIO()
    Image.fromarray(arr.astype(np.uint8), mode="L").save(buf, format="PNG")
    return buf.getvalue()


def test_inspect_xray_quality_reports_ok_and_low_res_warning() -> None:
    good = inspect_xray_quality(_make_png((256, 256)))
    assert good["width"] == 256
    assert good["height"] == 256
    assert good["status"] in {"ok", "warning"}

    tiny = inspect_xray_quality(_make_png((80, 80)))
    assert tiny["status"] == "warning"
    assert any("Low resolution" in w for w in tiny["warnings"])


def test_review_ticket_and_feedback_repo_lifecycle(tmp_path: Path) -> None:
    tickets = OsteologyReviewTicketStore()
    repo = OsteologyFeedbackRepository(tmp_path / "osteo_feedback.db")

    prediction = {
        "model_version": "1.0.0-osteology2-resnet18",
        "artifact_hash": "ec0eeb378708",
        "results": [
            {
                "task_id": "fracture",
                "display_name": "Limb Fracture Detection",
                "predicted_label": "Fracture",
                "target_label": "Fracture",
                "target_score": 0.78,
                "artifact_hash": "ec0eeb378708",
            }
        ],
    }
    ticket = tickets.issue_from_prediction(prediction, reviewer_id="demo-osteology")
    assert ticket.review_id.startswith("orvw_")
    assert tickets.get_ticket(ticket.review_id) is ticket

    rec = {
        "feedback_id": "ofb_test1",
        "review_id": ticket.review_id,
        "task_id": ticket.task_id,
        "task_display_name": ticket.task_display_name,
        "predicted_label": ticket.predicted_label,
        "target_label": ticket.target_label,
        "score": ticket.score,
        "model_version": ticket.model_version,
        "artifact_hash": ticket.artifact_hash,
        "decision": "correct",
        "corrected_finding": "No Fracture",
        "comments": "Hairline artifact only",
        "reviewer_id": "demo-osteology",
        "review_status": "pending",
        "created_at": "2026-12-24T17:00:00+00:00",
    }
    saved = repo.save_feedback(rec)
    assert saved["review_status"] == "pending"

    with pytest.raises(ConflictError):
        repo.save_feedback(rec)

    updated = repo.verify_feedback(
        "ofb_test1",
        new_status="verified",
        verified_by="admin-user",
        data_id="otd_1",
        added_at="2026-12-24T17:05:00+00:00",
    )
    assert updated["review_status"] == "verified"

    queue = repo.list_training_data()
    assert len(queue) == 1
    assert queue[0]["target_label"] == "No Fracture"

    with pytest.raises(ResourceNotFoundError):
        repo.verify_feedback(
            "missing",
            new_status="rejected",
            verified_by="admin-user",
            data_id="otd_2",
            added_at="2026-12-24T17:06:00+00:00",
        )
