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
async def test_auth_login_me_and_admin_rbac_enforcement(api_client: AsyncClient, monkeypatch):
    # Public /auth/register and /admin/doctors fail closed without admin authentication (401)
    assert (
        await api_client.post(
            "/api/v1/auth/register",
            json={
                "name": "Unauth Doc",
                "email": "unauth.doc@medixai.local",
                "password": "password123",
                "role": "doctor",
                "department": "cardiology",
            },
        )
    ).status_code == 401
    assert (
        await api_client.post(
            "/api/v1/admin/doctors",
            json={
                "name": "Unauth Doc 2",
                "email": "unauth.doc2@medixai.local",
                "password": "password123",
                "department": "cardiology",
            },
        )
    ).status_code == 401

    # Sign in as seeded System Admin
    adm_login = await api_client.post(
        "/api/v1/auth/login",
        json={"email": "admin@medixai.local", "password": "admin123"},
    )
    assert adm_login.status_code == 200
    adm_token = adm_login.json()["data"]["token"]
    adm_headers = {"Authorization": f"Bearer {adm_token}"}

    # Admin creates a Cardiology doctor via /admin/doctors (requires first-login confirmation)
    doc_reg = await api_client.post(
        "/api/v1/admin/doctors",
        headers=adm_headers,
        json={
            "name": "Dr. Sarah Jenkins",
            "email": "sarah.doctor@medixai.local",
            "password": "doctorpass123",
            "department": "Cardiology",
            "registration_number": "GMC-CARD-402",
        },
    )
    assert doc_reg.status_code == 200
    doc_created = doc_reg.json()["data"]
    assert doc_created["department"] == "cardiology"
    assert doc_created["authorized_departments"] == ["cardiology"]
    assert doc_created["department_confirmed"] is False
    assert doc_created["registration_number"] == "GMC-CARD-402"

    # Duplicate email (case-insensitive) and unenabled departments are rejected
    dup_res = await api_client.post(
        "/api/v1/admin/doctors",
        headers=adm_headers,
        json={
            "name": "Duplicate Sarah",
            "email": "SARAH.DOCTOR@medixai.local",
            "password": "doctorpass123",
            "department": "cardiology",
        },
    )
    assert dup_res.status_code == 422

    bad_dept_res = await api_client.post(
        "/api/v1/admin/doctors",
        headers=adm_headers,
        json={
            "name": "Invalid Dept",
            "email": "neuro.doc@medixai.local",
            "password": "doctorpass123",
            "department": "neurology",
        },
    )
    assert bad_dept_res.status_code == 422

    # Admin doctors directory lists seeded demo doctors and newly created doctor
    doctors_list_res = await api_client.get("/api/v1/admin/doctors", headers=adm_headers)
    assert doctors_list_res.status_code == 200
    listed_emails = {d["email"] for d in doctors_list_res.json()["data"]}
    assert "sarah.doctor@medixai.local" in listed_emails
    assert "cardiology.demo@medixai.local" in listed_emails
    assert "demo@medixai.local" not in listed_emails

    # Doctor logs in -> department_confirmed is False; workspace blocked until confirmed
    doc_login = await api_client.post(
        "/api/v1/auth/login",
        json={"email": "sarah.doctor@medixai.local", "password": "doctorpass123"},
    )
    assert doc_login.status_code == 200
    doc_token = doc_login.json()["data"]["token"]
    doc_headers = {"Authorization": f"Bearer {doc_token}"}
    assert doc_login.json()["data"]["user"]["department_confirmed"] is False

    # Unconfirmed doctor cannot confirm an unauthorized department (403)
    bad_confirm = await api_client.post(
        "/api/v1/auth/confirm-department",
        headers=doc_headers,
        json={"department": "pulmonology"},
    )
    assert bad_confirm.status_code == 403

    # Unconfirmed doctor is blocked from clinical routes until department confirmation
    pre_confirm_pred = await api_client.post(
        "/api/v1/specialties/cardiology/predict",
        headers=doc_headers,
        json={
            "patient_id": "any-patient",
            "specialty": "cardiology",
            "input_data": VALID_HIGH_RISK,
        },
    )
    assert pre_confirm_pred.status_code == 403

    # Confirm authorized department
    ok_confirm = await api_client.post(
        "/api/v1/auth/confirm-department",
        headers=doc_headers,
        json={"department": "cardiology"},
    )
    assert ok_confirm.status_code == 200
    assert ok_confirm.json()["data"]["department_confirmed"] is True
    assert ok_confirm.json()["data"]["department"] == "cardiology"

    # Unauthenticated /auth/me and /admin/reviews fail closed (401)
    assert (await api_client.get("/api/v1/auth/me")).status_code == 401
    assert (await api_client.get("/api/v1/admin/reviews")).status_code == 401

    # /auth/me resolves active DB user profile
    me_res = await api_client.get("/api/v1/auth/me", headers=doc_headers)
    assert me_res.status_code == 200
    assert me_res.json()["data"]["email"] == "sarah.doctor@medixai.local"
    assert me_res.json()["data"]["role"] == "doctor"
    assert me_res.json()["data"]["department"] == "cardiology"
    assert me_res.json()["data"]["department_confirmed"] is True

    # Doctor role cannot access Admin endpoints or register doctors (403 Forbidden)
    assert (await api_client.get("/api/v1/admin/reviews", headers=doc_headers)).status_code == 403
    assert (await api_client.get("/api/v1/admin/doctors", headers=doc_headers)).status_code == 403
    assert (
        await api_client.post(
            "/api/v1/auth/register",
            headers=doc_headers,
            json={
                "name": "Doctor Attempt",
                "email": "attempt@medixai.local",
                "password": "password123",
                "role": "doctor",
                "department": "cardiology",
            },
        )
    ).status_code == 403

    # Admin accesses Admin endpoints cleanly (200)
    assert (await api_client.get("/api/v1/admin/reviews", headers=adm_headers)).status_code == 200

    # Demo accounts endpoint shows Cardiology demo in development + hides when disabled
    demo_res = await api_client.get("/api/v1/auth/demo-accounts")
    assert demo_res.status_code == 200
    assert demo_res.json()["data"]["demo_mode"] is True
    demo_emails = {acc["email"] for acc in demo_res.json()["data"]["accounts"]}
    assert "cardiology.demo@medixai.local" in demo_emails
    assert "admin@medixai.local" in demo_emails

    monkeypatch.setenv("MEDIXAI_DEMO_MODE", "false")
    get_settings.cache_clear()
    try:
        hidden_demo = await api_client.get("/api/v1/auth/demo-accounts")
        assert hidden_demo.status_code == 200
        assert hidden_demo.json()["data"]["demo_mode"] is False
        assert hidden_demo.json()["data"]["accounts"] == []
    finally:
        monkeypatch.delenv("MEDIXAI_DEMO_MODE", raising=False)
        get_settings.cache_clear()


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
        # 1. Seeded Admin logs in and creates one Cardiology doctor and one multi-dept doctor confirming Pulmonology
        adm_token = (
            await api_client.post(
                "/api/v1/auth/login",
                json={"email": "admin@medixai.local", "password": "admin123"},
            )
        ).json()["data"]["token"]
        adm_headers = {"Authorization": f"Bearer {adm_token}"}

        assert (
            await api_client.post(
                "/api/v1/admin/doctors",
                headers=adm_headers,
                json={
                    "name": "Dr. Cardio Portal",
                    "email": "cardio.portal@medixai.local",
                    "password": "secret123",
                    "department": "cardiology",
                },
            )
        ).status_code == 200
        assert (
            await api_client.post(
                "/api/v1/admin/doctors",
                headers=adm_headers,
                json={
                    "name": "Dr. Multi Pulm",
                    "email": "multi.pulm@medixai.local",
                    "password": "secret123",
                    "department": "cardiology",
                    "authorized_departments": ["pulmonology"],
                },
            )
        ).status_code == 200

        cardio_token = (
            await api_client.post(
                "/api/v1/auth/login",
                json={"email": "cardio.portal@medixai.local", "password": "secret123"},
            )
        ).json()["data"]["token"]
        pulm_token = (
            await api_client.post(
                "/api/v1/auth/login",
                json={"email": "multi.pulm@medixai.local", "password": "secret123"},
            )
        ).json()["data"]["token"]

        cardio_headers = {"Authorization": f"Bearer {cardio_token}"}
        pulm_headers = {"Authorization": f"Bearer {pulm_token}"}

        assert (
            await api_client.post(
                "/api/v1/auth/confirm-department",
                headers=cardio_headers,
                json={"department": "cardiology"},
            )
        ).status_code == 200
        # Multi-department doctor chooses Pulmonology on first sign-in
        confirm_pulm = await api_client.post(
            "/api/v1/auth/confirm-department",
            headers=pulm_headers,
            json={"department": "pulmonology"},
        )
        assert confirm_pulm.status_code == 200
        assert confirm_pulm.json()["data"]["department"] == "pulmonology"

        # /specialties list and direct cross-department access are enforced server-side
        cardio_specs = await api_client.get("/api/v1/specialties", headers=cardio_headers)
        assert [s["name"] for s in cardio_specs.json()["data"]] == ["cardiology"]
        assert (
            await api_client.get(
                "/api/v1/specialties/pulmonology/schema", headers=cardio_headers
            )
        ).status_code == 403
        assert (
            await api_client.get(
                "/api/v1/specialties/cardiology/schema", headers=pulm_headers
            )
        ).status_code == 403

        # 2. Create two distinct patients in shared Doctor Portal
        cardio_pat = (
            await api_client.post(
                "/api/v1/patients",
                json={
                    "name": "Cardio Secret Patient",
                    "patient_code": "PAT-CARDIO-991",
                    "gender": "male",
                    "phone": "555-0101",
                },
                headers=cardio_headers,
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
                headers=pulm_headers,
            )
        ).json()["data"]

        # 3. Cardiology doctor runs Cardiology assessment + submits feedback; blocked from Pulmonology
        cxr_bytes = _make_clean_png_cxr_bytes()
        assert (
            await api_client.post(
                "/api/v1/specialties/pulmonology/predict-image",
                files={"file": ("blocked.png", cxr_bytes, "image/png")},
                headers=cardio_headers,
            )
        ).status_code == 403

        c_pred = (
            await api_client.post(
                "/api/v1/specialties/cardiology/predict",
                json={
                    "patient_id": cardio_pat["patient_id"],
                    "specialty": "cardiology",
                    "input_data": VALID_HIGH_RISK,
                },
                headers=cardio_headers,
            )
        ).json()["data"]
        c_fb_res = await api_client.post(
            f"/api/v1/assessments/{c_pred['assessment_id']}/feedback",
            json={"decision": "accept", "comments": "ECG matches predicted elevated risk."},
            headers=cardio_headers,
        )
        assert c_fb_res.status_code == 200
        c_fb_id = c_fb_res.json()["data"]["feedback_id"]

        # 4. Pulmonology doctor runs Pulmonology assessment WITH patient_id; blocked from Cardiology
        assert (
            await api_client.post(
                "/api/v1/specialties/cardiology/predict",
                json={
                    "patient_id": pulm_pat["patient_id"],
                    "specialty": "cardiology",
                    "input_data": VALID_HIGH_RISK,
                },
                headers=pulm_headers,
            )
        ).status_code == 403

        p_pred_res = await api_client.post(
            f"/api/v1/specialties/pulmonology/predict-image?patient_id={pulm_pat['patient_id']}",
            files={"file": ("patient_cxr_secret.png", cxr_bytes, "image/png")},
            headers=pulm_headers,
        )
        assert p_pred_res.status_code == 200
        p_data = p_pred_res.json()["data"]
        assert p_data["assessment_id"]
        assert p_data["patient"]["name"] == "Pulm Secret Patient"

        # Assessment history filters by doctor's active department & blocks cross-department detail
        assert (
            await api_client.get(
                f"/api/v1/assessments/{c_pred['assessment_id']}",
                headers=pulm_headers,
            )
        ).status_code == 403
        pulm_history = await api_client.get("/api/v1/assessments", headers=pulm_headers)
        assert all(row["specialty"] == "pulmonology" for row in pulm_history.json()["data"])
        assert (
            await api_client.get(
                "/api/v1/assessments?specialty=cardiology", headers=pulm_headers
            )
        ).status_code == 403

        # Verify Pulmonology doctor sees saved Pulmonology assessment + Patient details
        detail = (
            await api_client.get(
                f"/api/v1/assessments/{p_data['assessment_id']}", headers=pulm_headers
            )
        ).json()["data"]
        assert detail["specialty"] == "pulmonology"
        assert detail["patient"]["name"] == "Pulm Secret Patient"
        assert detail["patient"]["patient_code"] == "PAT-PULM-992"
        assert 0.0 <= detail["probability"] <= 1.0
        assert all(0.0 <= v <= 1.0 for v in detail["class_probabilities"].values())

        # Pulmonology doctor submits Pulmonology clinician review
        p_fb_res = await api_client.post(
            "/api/v1/specialties/pulmonology/feedback",
            json={
                "review_id": p_data["review_id"],
                "decision": "correct",
                "corrected_finding": "Tuberculosis",
                "comments": "Right upper lobe cavity confirmed on follow-up.",
            },
            headers=pulm_headers,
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
                headers=cardio_headers,
            )
        ).status_code == 403

        # Seeded per-department demo logins: own department works, other dept & admin blocked
        cardio_demo_login = await api_client.post(
            "/api/v1/auth/login",
            json={"email": "cardiology.demo@medixai.local", "password": "cardio123"},
        )
        assert cardio_demo_login.status_code == 200
        cardio_demo_hdrs = {"Authorization": f"Bearer {cardio_demo_login.json()['data']['token']}"}
        assert (
            await api_client.get("/api/v1/specialties/cardiology/schema", headers=cardio_demo_hdrs)
        ).status_code == 200
        assert (
            await api_client.get("/api/v1/specialties/pulmonology/schema", headers=cardio_demo_hdrs)
        ).status_code == 403
        assert (
            await api_client.get("/api/v1/admin/doctors", headers=cardio_demo_hdrs)
        ).status_code == 403

        pulm_demo_login = await api_client.post(
            "/api/v1/auth/login",
            json={"email": "pulmonology.demo@medixai.local", "password": "pulm123"},
        )
        assert pulm_demo_login.status_code == 200
        pulm_demo_hdrs = {"Authorization": f"Bearer {pulm_demo_login.json()['data']['token']}"}
        assert (
            await api_client.get("/api/v1/specialties/pulmonology/schema", headers=pulm_demo_hdrs)
        ).status_code == 200
        assert (
            await api_client.get("/api/v1/specialties/cardiology/schema", headers=pulm_demo_hdrs)
        ).status_code == 403
        assert (
            await api_client.get("/api/v1/admin/doctors", headers=pulm_demo_hdrs)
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
