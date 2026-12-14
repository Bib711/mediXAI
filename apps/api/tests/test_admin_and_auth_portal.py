"""Integration tests for RBAC DB auth, Pulmonology patient persistence, and privacy-safe Admin APIs."""
import json
from io import BytesIO

import numpy as np
from PIL import Image
import pytest
from httpx import AsyncClient

from app.core.config import get_settings
from app.core.registry import registry
from app.specialties.pulmonology.module import PulmonologyModule
from app.specialties.pulmonology.review_store import reset_pulmonology_review_caches
from tests.test_api_workflow import VALID_HIGH_RISK


def _make_clean_png_cxr_bytes() -> bytes:
    arr = np.linspace(30, 220, 224 * 224, dtype=np.uint8).reshape(224, 224)
    img = Image.fromarray(arr, mode="L").convert("RGB")
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


@pytest.mark.asyncio
async def test_auth_login_me_and_admin_rbac_enforcement(api_client: AsyncClient):
    # Register a doctor and an admin cleanly in DB
    doc_reg = await api_client.post(
        "/api/v1/auth/register",
        json={
            "name": "Dr. Sarah Jenkins",
            "email": "sarah.doctor@medixai.local",
            "password": "doctorpass123",
            "role": "doctor",
            "department": "Cardiology",
        },
    )
    assert doc_reg.status_code == 200

    adm_reg = await api_client.post(
        "/api/v1/auth/register",
        json={
            "name": "Alex Admin",
            "email": "alex.admin@medixai.local",
            "password": "adminpass123",
            "role": "admin",
            "department": "Governance",
        },
    )
    assert adm_reg.status_code == 200

    doc_login = await api_client.post(
        "/api/v1/auth/login",
        json={"email": "sarah.doctor@medixai.local", "password": "doctorpass123"},
    )
    assert doc_login.status_code == 200
    doc_token = doc_login.json()["data"]["token"]

    adm_login = await api_client.post(
        "/api/v1/auth/login",
        json={"email": "alex.admin@medixai.local", "password": "adminpass123"},
    )
    assert adm_login.status_code == 200
    adm_token = adm_login.json()["data"]["token"]

    # Unauthenticated /auth/me and /admin/reviews fail closed (401)
    assert (await api_client.get("/api/v1/auth/me")).status_code == 401
    assert (await api_client.get("/api/v1/admin/reviews")).status_code == 401

    # /auth/me resolves active DB user profile
    me_res = await api_client.get(
        "/api/v1/auth/me",
        headers={"Authorization": f"Bearer {doc_token}"},
    )
    assert me_res.status_code == 200
    assert me_res.json()["data"]["email"] == "sarah.doctor@medixai.local"
    assert me_res.json()["data"]["role"] == "doctor"

    # Doctor role cannot access Admin endpoints (403 Forbidden)
    doc_admin = await api_client.get(
        "/api/v1/admin/reviews",
        headers={"Authorization": f"Bearer {doc_token}"},
    )
    assert doc_admin.status_code == 403
    assert doc_admin.json()["error"]["code"] == "forbidden"

    # Admin role accesses Admin endpoints cleanly (200)
    adm_res = await api_client.get(
        "/api/v1/admin/reviews",
        headers={"Authorization": f"Bearer {adm_token}"},
    )
    assert adm_res.status_code == 200


@pytest.mark.asyncio
async def test_pulmonology_patient_save_and_zero_pii_admin_verification_queue(
    api_client: AsyncClient,
    monkeypatch,
    tmp_path,
):
    from pathlib import Path

    joint15_dir = Path(__file__).resolve().parents[3] / "models" / "artifacts" / "pulmonology" / "joint15-tbx11k"
    if not joint15_dir.is_dir():
        pytest.skip("joint15-tbx11k model directory not present.")

    reset_pulmonology_review_caches()
    monkeypatch.setenv("MEDIXAI_PULMONOLOGY_DEMO_ENABLED", "true")
    monkeypatch.setenv("MEDIXAI_PULMONOLOGY_MODEL_DIR", str(joint15_dir))
    monkeypatch.setenv("MEDIXAI_PULMONOLOGY_DEVICE", "cpu")
    monkeypatch.setenv("MEDIXAI_PULMONOLOGY_FEEDBACK_DB_PATH", str(tmp_path / "pulm_fb.db"))
    get_settings.cache_clear()

    prev = registry._modules.pop("pulmonology", None)
    pulm_mod = PulmonologyModule(model_dir=joint15_dir, device="cpu", allow_research_demo=True)
    registry.register("pulmonology", pulm_mod)

    try:
        # 1. Seed doctor & admin credentials
        await api_client.post(
            "/api/v1/auth/register",
            json={
                "name": "Dr. Portal",
                "email": "dr.portal@medixai.local",
                "password": "secret123",
                "role": "doctor",
            },
        )
        await api_client.post(
            "/api/v1/auth/register",
            json={
                "name": "Chief Admin",
                "email": "chief.admin@medixai.local",
                "password": "admin123",
                "role": "admin",
            },
        )
        doc_token = (
            await api_client.post(
                "/api/v1/auth/login",
                json={"email": "dr.portal@medixai.local", "password": "secret123"},
            )
        ).json()["data"]["token"]
        adm_token = (
            await api_client.post(
                "/api/v1/auth/login",
                json={"email": "chief.admin@medixai.local", "password": "admin123"},
            )
        ).json()["data"]["token"]

        # 2. Create two distinct patients in Doctor Portal
        cardio_pat = (
            await api_client.post(
                "/api/v1/patients",
                json={
                    "name": "Cardio Secret Patient",
                    "patient_code": "PAT-CARDIO-991",
                    "gender": "male",
                    "phone": "555-0101",
                },
                headers={"Authorization": f"Bearer {doc_token}"},
            )
        ).json()["data"]
        pulm_pat = (
            await api_client.post(
                "/api/v1/patients",
                json={
                    "name": "Pulm Secret Patient",
                    "patient_code": "PAT-PULM-992",
                    "gender": "female",
                    "phone": "555-0102",
                },
                headers={"Authorization": f"Bearer {doc_token}"},
            )
        ).json()["data"]

        # 3. Doctor runs Cardiology assessment + submits feedback
        c_pred = (
            await api_client.post(
                "/api/v1/specialties/cardiology/predict",
                json={
                    "patient_id": cardio_pat["patient_id"],
                    "specialty": "cardiology",
                    "input_data": VALID_HIGH_RISK,
                },
                headers={"Authorization": f"Bearer {doc_token}"},
            )
        ).json()["data"]
        c_fb_res = await api_client.post(
            f"/api/v1/assessments/{c_pred['assessment_id']}/feedback",
            json={"decision": "accept", "comments": "ECG matches predicted elevated risk."},
            headers={"Authorization": f"Bearer {doc_token}"},
        )
        assert c_fb_res.status_code == 200
        c_fb_id = c_fb_res.json()["data"]["feedback_id"]

        # 4. Doctor runs Pulmonology assessment WITH patient_id -> persisted in Doctor Portal
        cxr_bytes = _make_clean_png_cxr_bytes()
        p_pred_res = await api_client.post(
            f"/api/v1/specialties/pulmonology/predict-image?patient_id={pulm_pat['patient_id']}",
            files={"file": ("patient_cxr_secret.png", cxr_bytes, "image/png")},
            headers={"Authorization": f"Bearer {doc_token}"},
        )
        assert p_pred_res.status_code == 200
        p_data = p_pred_res.json()["data"]
        assert p_data["assessment_id"]
        assert p_data["patient"]["name"] == "Pulm Secret Patient"

        # Verify Doctor Portal sees saved Pulmonology assessment + Patient details
        detail = (
            await api_client.get(f"/api/v1/assessments/{p_data['assessment_id']}")
        ).json()["data"]
        assert detail["specialty"] == "pulmonology"
        assert detail["patient"]["name"] == "Pulm Secret Patient"
        assert detail["patient"]["patient_code"] == "PAT-PULM-992"

        # Doctor submits Pulmonology clinician review
        p_fb_res = await api_client.post(
            "/api/v1/specialties/pulmonology/feedback",
            json={
                "review_id": p_data["review_id"],
                "decision": "correct",
                "corrected_finding": "Tuberculosis",
                "comments": "Right upper lobe cavity confirmed on follow-up.",
            },
            headers={"Authorization": f"Bearer {doc_token}"},
        )
        assert p_fb_res.status_code == 200
        p_fb_id = p_fb_res.json()["data"]["feedback_id"]

        # 5. Admin inspects unified reviews -> MUST see both reviews & ZERO patient PII!
        adm_reviews_res = await api_client.get(
            "/api/v1/admin/reviews",
            headers={"Authorization": f"Bearer {adm_token}"},
        )
        assert adm_reviews_res.status_code == 200
        reviews_payload = adm_reviews_res.json()["data"]
        assert len(reviews_payload) >= 2
        serialized = json.dumps(reviews_payload)
        for sensitive in (
            "Cardio Secret Patient",
            "Pulm Secret Patient",
            "PAT-CARDIO-991",
            "PAT-PULM-992",
            cardio_pat["patient_id"],
            pulm_pat["patient_id"],
            "555-0101",
            "555-0102",
            "patient_cxr_secret.png",
        ):
            assert sensitive not in serialized

        # 6. Admin verifies both reviews for future model training
        assert (
            await api_client.post(
                f"/api/v1/admin/reviews/cardiology/{c_fb_id}/verify",
                json={"review_status": "verified"},
                headers={"Authorization": f"Bearer {adm_token}"},
            )
        ).status_code == 200
        assert (
            await api_client.post(
                f"/api/v1/admin/reviews/pulmonology/{p_fb_id}/verify",
                json={"review_status": "verified"},
                headers={"Authorization": f"Bearer {adm_token}"},
            )
        ).status_code == 200

        # 7. Admin inspects training queue -> BOTH stored without patient details!
        td_res = await api_client.get(
            "/api/v1/admin/training-data",
            headers={"Authorization": f"Bearer {adm_token}"},
        )
        assert td_res.status_code == 200
        td_data = td_res.json()["data"]
        assert td_data["summary"]["cardiology_count"] >= 1
        assert td_data["summary"]["pulmonology_count"] >= 1
        td_serialized = json.dumps(td_data)
        assert "Cardio Secret Patient" not in td_serialized
        assert "Pulm Secret Patient" not in td_serialized
        assert "PAT-CARDIO-991" not in td_serialized
        assert "PAT-PULM-992" not in td_serialized

        # 8. Admin Patient Directory CRUD + Cascade Delete (Doctors blocked 403)
        assert (
            await api_client.get(
                "/api/v1/admin/patients",
                headers={"Authorization": f"Bearer {doc_token}"},
            )
        ).status_code == 403

        list_p_res = await api_client.get(
            "/api/v1/admin/patients",
            params={"search": "Cardio Secret"},
            headers={"Authorization": f"Bearer {adm_token}"},
        )
        assert list_p_res.status_code == 200
        assert any(
            p["patient_id"] == cardio_pat["patient_id"]
            for p in list_p_res.json()["data"]
        )

        upd_res = await api_client.put(
            f"/api/v1/admin/patients/{cardio_pat['patient_id']}",
            json={
                "name": "Cardio Updated Name",
                "patient_code": "PAT-CARDIO-991-REV",
                "gender": "other",
                "date_of_birth": "1972-08-19",
                "phone": "555-9999",
                "address": "Updated Ward 4",
                "medical_history": "Hypertension",
            },
            headers={"Authorization": f"Bearer {adm_token}"},
        )
        assert upd_res.status_code == 200
        upd_data = upd_res.json()["data"]
        assert upd_data["name"] == "Cardio Updated Name"
        assert upd_data["patient_code"] == "PAT-CARDIO-991-REV"
        assert upd_data["gender"] == "other"
        assert upd_data["phone"] == "555-9999"

        # Cascade delete patient who already has assessment + feedback + training entry + report
        del_res = await api_client.delete(
            f"/api/v1/admin/patients/{cardio_pat['patient_id']}",
            headers={"Authorization": f"Bearer {adm_token}"},
        )
        assert del_res.status_code == 200
        del_data = del_res.json()["data"]
        assert del_data["patient_id"] == cardio_pat["patient_id"]
        assert del_data["deleted_assessments"] == 1
        assert del_data["deleted_feedback"] == 1

        # Verify patient and linked assessment no longer exist cleanly
        assert (
            await api_client.get(f"/api/v1/patients/{cardio_pat['patient_id']}")
        ).status_code == 404
        assert (
            await api_client.get(f"/api/v1/assessments/{c_pred['assessment_id']}")
        ).status_code == 404
    finally:
        reset_pulmonology_review_caches()
        registry._modules.pop("pulmonology", None)
        if prev is not None:
            registry._modules["pulmonology"] = prev
        get_settings.cache_clear()
