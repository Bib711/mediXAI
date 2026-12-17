"""Integration and security tests for authenticated Pulmonology clinician review."""
from io import BytesIO
import logging
from pathlib import Path
import sqlite3
from typing import Iterator

import numpy as np
from PIL import Image
import pytest
from sqlalchemy import func, select

from app.core.config import get_settings
from app.core.registry import registry
from app.domain.models import Assessment, AuditLog, Feedback
from app.specialties.pulmonology.module import PulmonologyModule
from app.specialties.pulmonology.review_store import reset_pulmonology_review_caches

REPO_ROOT = Path(__file__).resolve().parents[3]
JOINT15_TBX11K_DIR = REPO_ROOT / "models" / "artifacts" / "pulmonology" / "joint15-tbx11k"
SAMPLE_CXR = (
    REPO_ROOT
    / "data"
    / "pulmonology"
    / "raw"
    / "montgomery_tb"
    / "MontgomerySet"
    / "CXR_png"
    / "MCUCXR_0001_0.png"
)


def _sample_cxr_bytes() -> bytes:
    if SAMPLE_CXR.is_file():
        return SAMPLE_CXR.read_bytes()
    rng = np.random.default_rng(13)
    arr = rng.integers(30, 210, size=(256, 256), dtype=np.uint8)
    buf = BytesIO()
    Image.fromarray(arr, mode="L").save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def isolated_pulmonology_review_env(tmp_path: Path, monkeypatch) -> Iterator[Path]:
    """Ensure Pulmonology model is registered with an isolated temp feedback SQLite DB."""
    if not JOINT15_TBX11K_DIR.is_dir():
        pytest.skip("Local joint15-tbx11k model directory not extracted.")

    feedback_db = tmp_path / "test_pulmonology_feedback.db"
    monkeypatch.setenv("MEDIXAI_PULMONOLOGY_DEMO_ENABLED", "true")
    monkeypatch.setenv("MEDIXAI_PULMONOLOGY_MODEL_DIR", str(JOINT15_TBX11K_DIR))
    monkeypatch.setenv("MEDIXAI_PULMONOLOGY_DEVICE", "cpu")
    monkeypatch.setenv("MEDIXAI_PULMONOLOGY_FEEDBACK_DB_PATH", str(feedback_db))
    monkeypatch.setenv("MEDIXAI_ENVIRONMENT", "development")
    get_settings.cache_clear()
    reset_pulmonology_review_caches()

    prev = registry._modules.pop("pulmonology", None)
    module = PulmonologyModule(model_dir=JOINT15_TBX11K_DIR, device="cpu", allow_research_demo=True)
    registry.register("pulmonology", module)
    try:
        yield feedback_db
    finally:
        reset_pulmonology_review_caches()
        registry._modules.pop("pulmonology", None)
        if prev is not None:
            registry._modules["pulmonology"] = prev
        get_settings.cache_clear()


@pytest.mark.asyncio
async def test_pulmonology_predict_issues_opaque_review_id_and_stays_ephemeral(
    api_client, db_session, isolated_pulmonology_review_env: Path
) -> None:
    cxr_bytes = _sample_cxr_bytes()
    res1 = await api_client.post(
        "/api/v1/specialties/pulmonology/predict-image",
        files={"file": ("PATIENT_ALPHA.png", cxr_bytes, "image/png")},
    )
    res2 = await api_client.post(
        "/api/v1/specialties/pulmonology/predict-image",
        files={"file": ("PATIENT_ALPHA.png", cxr_bytes, "image/png")},
    )
    assert res1.status_code == 200
    assert res2.status_code == 200

    rid1 = res1.json()["data"]["review_id"]
    rid2 = res2.json()["data"]["review_id"]
    assert isinstance(rid1, str) and rid1.startswith("prvw_") and len(rid1) >= 24
    assert isinstance(rid2, str) and rid2.startswith("prvw_")
    assert rid1 != rid2
    assert "PATIENT_ALPHA" not in rid1

    assert (await db_session.execute(select(func.count(Assessment.assessment_id)))).scalar_one() == 0
    assert (await db_session.execute(select(func.count(Feedback.feedback_id)))).scalar_one() == 0
    assert not isolated_pulmonology_review_env.exists()


@pytest.mark.asyncio
async def test_pulmonology_feedback_requires_authentication(
    api_client, monkeypatch, isolated_pulmonology_review_env: Path
) -> None:
    res = await api_client.post(
        "/api/v1/specialties/pulmonology/predict-image",
        files={"file": ("sample.png", _sample_cxr_bytes(), "image/png")},
    )
    review_id = res.json()["data"]["review_id"]

    # Missing header
    no_auth = await api_client.post(
        "/api/v1/specialties/pulmonology/feedback",
        json={"review_id": review_id, "decision": "accept"},
    )
    assert no_auth.status_code == 401
    assert no_auth.json()["error"]["code"] == "unauthorized"

    # Bad schemes / bogus tokens / nonexistent users
    for header in [
        "Basic dXNlcjpwYXNz",
        "Bearer ",
        "Bearer forged-token",
        "Bearer demo-token-does-not-exist",
    ]:
        bad_auth = await api_client.post(
            "/api/v1/specialties/pulmonology/feedback",
            headers={"Authorization": header},
            json={"review_id": review_id, "decision": "accept"},
        )
        assert bad_auth.status_code == 401

    get_no_auth = await api_client.get(f"/api/v1/specialties/pulmonology/feedback/{review_id}")
    assert get_no_auth.status_code == 401

    # Demo session disabled outside development environment
    monkeypatch.setenv("MEDIXAI_ENVIRONMENT", "production")
    get_settings.cache_clear()
    prod_demo = await api_client.post("/api/v1/specialties/pulmonology/demo-session")
    assert prod_demo.status_code == 401

    # Demo session succeeds in development and returns valid token
    monkeypatch.setenv("MEDIXAI_ENVIRONMENT", "development")
    get_settings.cache_clear()
    dev_demo = await api_client.post("/api/v1/specialties/pulmonology/demo-session")
    assert dev_demo.status_code == 200
    token = dev_demo.json()["data"]["token"]
    assert token.startswith("demo-token-")


@pytest.mark.asyncio
async def test_pulmonology_feedback_approve_reject_correct_and_validation(
    api_client, db_session, isolated_pulmonology_review_env: Path
) -> None:
    session_res = await api_client.post("/api/v1/specialties/pulmonology/demo-session")
    assert session_res.status_code == 200
    auth_headers = {"Authorization": f"Bearer {session_res.json()['data']['token']}"}

    cxr_bytes = _sample_cxr_bytes()

    # 1. Approve flow (optional comments)
    pred1 = (
        await api_client.post(
            "/api/v1/specialties/pulmonology/predict-image",
            headers=auth_headers,
            files={"file": ("cxr1.png", cxr_bytes, "image/png")},
        )
    ).json()["data"]
    top1 = pred1["summary"]["top_finding"]

    ok_accept = await api_client.post(
        "/api/v1/specialties/pulmonology/feedback",
        headers=auth_headers,
        json={
            "review_id": pred1["review_id"],
            "decision": "accept",
            "comments": "Consistent with radiographic appearance.",
        },
    )
    assert ok_accept.status_code == 200
    acc_data = ok_accept.json()["data"]
    assert acc_data["review_id"] == pred1["review_id"]
    assert acc_data["finding_label_id"] == top1["label_id"]
    assert acc_data["score"] == pytest.approx(top1["calibrated_score"], abs=1e-6)
    assert acc_data["model_version"] == pred1["model_version"]
    assert acc_data["artifact_hash"] == pred1["artifact_hash"]
    assert acc_data["decision"] == "accept"
    assert acc_data["corrected_finding"] is None
    assert acc_data["comments"] == "Consistent with radiographic appearance."
    assert acc_data["reviewer_id"] == "demo-doctor"
    assert acc_data["review_status"] == "pending"
    assert acc_data["created_at"]

    # GET endpoint retrieves recorded review cleanly
    fetched = await api_client.get(
        f"/api/v1/specialties/pulmonology/feedback/{pred1['review_id']}",
        headers=auth_headers,
    )
    assert fetched.status_code == 200
    assert fetched.json()["data"]["feedback_id"] == acc_data["feedback_id"]

    # 2. Reject requires non-empty comments
    pred2 = (
        await api_client.post(
            "/api/v1/specialties/pulmonology/predict-image",
            headers=auth_headers,
            files={"file": ("cxr2.png", cxr_bytes, "image/png")},
        )
    ).json()["data"]

    missing_reason = await api_client.post(
        "/api/v1/specialties/pulmonology/feedback",
        headers=auth_headers,
        json={"review_id": pred2["review_id"], "decision": "reject", "comments": "   "},
    )
    assert missing_reason.status_code == 400
    assert missing_reason.json()["error"]["code"] == "feedback_error"

    ok_reject = await api_client.post(
        "/api/v1/specialties/pulmonology/feedback",
        headers=auth_headers,
        json={
            "review_id": pred2["review_id"],
            "decision": "reject",
            "comments": "Artifact from scapular border mimics opacity.",
        },
    )
    assert ok_reject.status_code == 200
    assert ok_reject.json()["data"]["decision"] == "reject"
    assert ok_reject.json()["data"]["review_status"] == "pending"

    # 3. Correct requires corrected_finding
    pred3 = (
        await api_client.post(
            "/api/v1/specialties/pulmonology/predict-image",
            headers=auth_headers,
            files={"file": ("cxr3.png", cxr_bytes, "image/png")},
        )
    ).json()["data"]

    missing_corr = await api_client.post(
        "/api/v1/specialties/pulmonology/feedback",
        headers=auth_headers,
        json={"review_id": pred3["review_id"], "decision": "correct", "corrected_finding": "  "},
    )
    assert missing_corr.status_code == 400
    assert missing_corr.json()["error"]["code"] == "feedback_error"

    ok_correct = await api_client.post(
        "/api/v1/specialties/pulmonology/feedback",
        headers=auth_headers,
        json={
            "review_id": pred3["review_id"],
            "decision": "correct",
            "corrected_finding": "Pleural effusion",
            "comments": "Costophrenic blunting supports effusion over top score.",
        },
    )
    assert ok_correct.status_code == 200
    corr_data = ok_correct.json()["data"]
    assert corr_data["decision"] == "correct"
    assert corr_data["corrected_finding"] == "Pleural effusion"
    assert corr_data["review_status"] == "pending"

    # Invalid decision rejected cleanly
    bad_decision = await api_client.post(
        "/api/v1/specialties/pulmonology/feedback",
        headers=auth_headers,
        json={"review_id": pred3["review_id"], "decision": "approve_for_release"},
    )
    assert bad_decision.status_code == 400

    # Verify AuditLog entries in medixai.db without PII or comments
    logs = (
        await db_session.execute(
            select(AuditLog).where(AuditLog.entity_type == "pulmonology_feedback")
        )
    ).scalars().all()
    assert len(logs) == 3
    for entry in logs:
        assert entry.action == "pulmonology_feedback_submitted"
        assert entry.user_id == "demo-doctor"
        assert entry.entity_id.startswith("pfb_")


@pytest.mark.asyncio
async def test_pulmonology_feedback_duplicate_retry_unknown_id_and_server_binding(
    api_client, isolated_pulmonology_review_env: Path
) -> None:
    # Admin creates and logs in a separate pulmonology clinician who confirms department
    adm_login = await api_client.post(
        "/api/v1/auth/login",
        json={"email": "admin@medixai.local", "password": "admin123"},
    )
    assert adm_login.status_code == 200
    adm_headers = {"Authorization": f"Bearer {adm_login.json()['data']['token']}"}

    reg = await api_client.post(
        "/api/v1/auth/register",
        headers=adm_headers,
        json={
            "name": "Dr. Pulm Tester",
            "email": "pulm.tester@medixai.local",
            "password": "testpassword123",
            "role": "doctor",
            "department": "pulmonology",
        },
    )
    assert reg.status_code == 200
    login = await api_client.post(
        "/api/v1/auth/login",
        json={"email": "pulm.tester@medixai.local", "password": "testpassword123"},
    )
    assert login.status_code == 200
    ada_id = login.json()["data"]["user"]["user_id"]
    ada_headers = {"Authorization": f"Bearer {login.json()['data']['token']}"}
    confirm = await api_client.post(
        "/api/v1/auth/confirm-department",
        headers=ada_headers,
        json={"department": "pulmonology"},
    )
    assert confirm.status_code == 200

    pred = (
        await api_client.post(
            "/api/v1/specialties/pulmonology/predict-image",
            headers=ada_headers,
            files={"file": ("scan.png", _sample_cxr_bytes(), "image/png")},
        )
    ).json()["data"]
    top = pred["summary"]["top_finding"]

    # Another clinician cannot hijack Dr. Ada's issued review_id
    demo_token = (await api_client.post("/api/v1/specialties/pulmonology/demo-session")).json()[
        "data"
    ]["token"]
    hijack = await api_client.post(
        "/api/v1/specialties/pulmonology/feedback",
        headers={"Authorization": f"Bearer {demo_token}"},
        json={"review_id": pred["review_id"], "decision": "accept"},
    )
    assert hijack.status_code == 401

    # Client spoofing extra fields cannot alter server-bound inference/reviewer metadata
    ok = await api_client.post(
        "/api/v1/specialties/pulmonology/feedback",
        headers=ada_headers,
        json={
            "review_id": pred["review_id"],
            "decision": "accept",
            "finding_label_id": "forged_label",
            "score": 0.9999,
            "model_version": "tampered-checkpoint",
            "reviewer_id": "forged_admin",
            "review_status": "approved",
            "filename": "SECRET_NAME.png",
            "symptoms": {"cough": "present"},
        },
    )
    assert ok.status_code == 200
    saved = ok.json()["data"]
    assert saved["finding_label_id"] == top["label_id"]
    assert saved["score"] == pytest.approx(top["calibrated_score"], abs=1e-6)
    assert saved["model_version"] == pred["model_version"]
    assert saved["reviewer_id"] == ada_id
    assert saved["review_status"] == "pending"

    # Duplicate retry returns 409 Conflict and leaves only 1 DB row
    dup = await api_client.post(
        "/api/v1/specialties/pulmonology/feedback",
        headers=ada_headers,
        json={"review_id": pred["review_id"], "decision": "accept"},
    )
    assert dup.status_code == 409
    assert dup.json()["error"]["code"] == "conflict"

    conn = sqlite3.connect(str(isolated_pulmonology_review_env))
    try:
        count = conn.execute("SELECT COUNT(*) FROM pulmonology_feedback").fetchone()[0]
        assert count == 1
    finally:
        conn.close()

    # Unknown review_id returns 404
    unknown = await api_client.post(
        "/api/v1/specialties/pulmonology/feedback",
        headers=ada_headers,
        json={"review_id": "prvw_unknown_ticket_id", "decision": "accept"},
    )
    assert unknown.status_code == 404
    assert unknown.json()["error"]["code"] == "not_found"


@pytest.mark.asyncio
async def test_pulmonology_feedback_privacy_excludes_image_filename_overlays_and_symptoms(
    api_client, db_session, caplog, isolated_pulmonology_review_env: Path
) -> None:
    session_res = await api_client.post("/api/v1/specialties/pulmonology/demo-session")
    auth_headers = {"Authorization": f"Bearer {session_res.json()['data']['token']}"}

    with caplog.at_level(logging.INFO, logger="medixai"):
        pred = (
            await api_client.post(
                "/api/v1/specialties/pulmonology/predict-image?explain=true",
                headers=auth_headers,
                files={"file": ("PRIVATE_JANE_DOE_CXR.png", _sample_cxr_bytes(), "image/png")},
            )
        ).json()["data"]

        fb = await api_client.post(
            "/api/v1/specialties/pulmonology/feedback",
            headers=auth_headers,
            json={
                "review_id": pred["review_id"],
                "decision": "reject",
                "comments": "PRIVATE_NOTE_TOKEN_442 no infiltrate visible",
            },
        )
        assert fb.status_code == 200

    # Operational logs must never contain filename, comment text, image overlays, or symptoms
    log_text = caplog.text
    assert "PRIVATE_JANE_DOE_CXR" not in log_text
    assert "PRIVATE_NOTE_TOKEN_442" not in log_text
    assert "iVBORw0KGgo" not in log_text

    # SQLite schema & persisted rows must never contain image, filename, overlays, or symptoms
    conn = sqlite3.connect(str(isolated_pulmonology_review_env))
    conn.row_factory = sqlite3.Row
    try:
        cols = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(pulmonology_feedback)").fetchall()
        }
        assert cols == {
            "feedback_id",
            "review_id",
            "finding_label_id",
            "finding_display_name",
            "score",
            "model_version",
            "artifact_hash",
            "decision",
            "corrected_finding",
            "comments",
            "reviewer_id",
            "review_status",
            "created_at",
        }
        row = dict(conn.execute("SELECT * FROM pulmonology_feedback").fetchone())
        assert "PRIVATE_JANE_DOE_CXR" not in str(row)
        assert row["comments"] == "PRIVATE_NOTE_TOKEN_442 no infiltrate visible"
    finally:
        conn.close()

    # AuditLog records only entity metadata without comments or filenames
    audit_row = (
        await db_session.execute(
            select(AuditLog).where(AuditLog.entity_type == "pulmonology_feedback")
        )
    ).scalar_one()
    assert audit_row.action == "pulmonology_feedback_submitted"
    assert audit_row.entity_id == fb.json()["data"]["feedback_id"]
