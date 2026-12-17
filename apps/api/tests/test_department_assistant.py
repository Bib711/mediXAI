"""Integration tests for Department Assistant role, handoff, permissions, and reassignment."""
from io import BytesIO

import numpy as np
import pytest
from httpx import AsyncClient
from PIL import Image

from app.core.config import get_settings
from app.core.registry import registry
from app.specialties.pulmonology.module import PulmonologyModule
from app.specialties.pulmonology.review_store import reset_pulmonology_review_caches
from tests.test_api_workflow import VALID_HIGH_RISK
from tests.test_documents_engine import build_digital_pdf_bytes


def _make_clean_cxr_png() -> bytes:
    arr = np.linspace(40, 210, 224 * 224, dtype=np.uint8).reshape(224, 224)
    img = Image.fromarray(arr, mode="L").convert("RGB")
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


@pytest.mark.asyncio
async def test_department_assistant_handoff_permissions_and_reassignment(
    api_client: AsyncClient,
    monkeypatch,
    tmp_path,
) -> None:
    from pathlib import Path

    joint15_dir = (
        Path(__file__).resolve().parents[3]
        / "models"
        / "artifacts"
        / "pulmonology"
        / "joint15-tbx11k"
    )
    if not joint15_dir.is_dir():
        pytest.skip("joint15-tbx11k model directory not present.")

    reset_pulmonology_review_caches()
    monkeypatch.setenv("MEDIXAI_PULMONOLOGY_DEMO_ENABLED", "true")
    monkeypatch.setenv("MEDIXAI_PULMONOLOGY_MODEL_DIR", str(joint15_dir))
    monkeypatch.setenv("MEDIXAI_PULMONOLOGY_DEVICE", "cpu")
    monkeypatch.setenv("MEDIXAI_PULMONOLOGY_FEEDBACK_DB_PATH", str(tmp_path / "pulm_fb.db"))
    monkeypatch.setenv("MEDIXAI_INTAKE_UPLOAD_DIR", str(tmp_path / "intake_uploads"))
    get_settings.cache_clear()

    prev = registry._modules.pop("pulmonology", None)
    pulm_mod = PulmonologyModule(model_dir=joint15_dir, device="cpu", allow_research_demo=True)
    registry.register("pulmonology", pulm_mod)

    try:
        # 1. Admin authentication & admin-only assistant provisioning checks
        assert (await api_client.get("/api/v1/admin/assistants")).status_code == 401
        assert (
            await api_client.post(
                "/api/v1/admin/assistants",
                json={
                    "name": "Unauth Asst",
                    "email": "unauth.asst@medixai.local",
                    "password": "password123",
                    "department": "pulmonology",
                },
            )
        ).status_code == 401

        adm_token = (
            await api_client.post(
                "/api/v1/auth/login",
                json={"email": "admin@medixai.local", "password": "admin123"},
            )
        ).json()["data"]["token"]
        adm_headers = {"Authorization": f"Bearer {adm_token}"}

        cardio_doc_token = (
            await api_client.post(
                "/api/v1/auth/login",
                json={"email": "cardiology.demo@medixai.local", "password": "cardio123"},
            )
        ).json()["data"]["token"]
        cardio_doc_headers = {"Authorization": f"Bearer {cardio_doc_token}"}

        pulm_doc_token = (
            await api_client.post(
                "/api/v1/auth/login",
                json={"email": "pulmonology.demo@medixai.local", "password": "pulm123"},
            )
        ).json()["data"]["token"]
        pulm_doc_headers = {"Authorization": f"Bearer {pulm_doc_token}"}

        # Doctors cannot create or reassign assistants (403)
        assert (
            await api_client.post(
                "/api/v1/admin/assistants",
                headers=cardio_doc_headers,
                json={
                    "name": "Blocked Asst",
                    "email": "blocked.asst@medixai.local",
                    "password": "password123",
                    "department": "cardiology",
                },
            )
        ).status_code == 403

        # Admin creates Pulmonology assistant & Cardiology assistant
        pulm_asst_res = await api_client.post(
            "/api/v1/admin/assistants",
            headers=adm_headers,
            json={
                "name": "Maya Pulm Intake",
                "email": "maya.pulm.intake@medixai.local",
                "password": "intake123",
                "department": "pulmonology",
                "registration_number": "AST-PULM-01",
            },
        )
        assert pulm_asst_res.status_code == 200
        pulm_asst = pulm_asst_res.json()["data"]
        assert pulm_asst["role"] == "assistant"
        assert pulm_asst["department"] == "pulmonology"
        assert pulm_asst["is_active"] is True

        cardio_asst_res = await api_client.post(
            "/api/v1/admin/assistants",
            headers=adm_headers,
            json={
                "name": "Arjun Cardio Intake",
                "email": "arjun.cardio.intake@medixai.local",
                "password": "intake123",
                "department": "cardiology",
                "registration_number": "AST-CARD-02",
            },
        )
        assert cardio_asst_res.status_code == 200

        # Duplicate email & invalid department rejected
        assert (
            await api_client.post(
                "/api/v1/admin/assistants",
                headers=adm_headers,
                json={
                    "name": "Dup Asst",
                    "email": "MAYA.PULM.INTAKE@medixai.local",
                    "password": "intake123",
                    "department": "pulmonology",
                },
            )
        ).status_code == 422
        assert (
            await api_client.post(
                "/api/v1/admin/assistants",
                headers=adm_headers,
                json={
                    "name": "Bad Dept Asst",
                    "email": "baddept@medixai.local",
                    "password": "intake123",
                    "department": "neurology",
                },
            )
        ).status_code == 422

        listed_assts = await api_client.get("/api/v1/admin/assistants", headers=adm_headers)
        assert listed_assts.status_code == 200
        assert len(listed_assts.json()["data"]) >= 2

        # Assistants sign in cleanly
        pulm_asst_token = (
            await api_client.post(
                "/api/v1/auth/login",
                json={"email": "maya.pulm.intake@medixai.local", "password": "intake123"},
            )
        ).json()["data"]["token"]
        pulm_asst_headers = {"Authorization": f"Bearer {pulm_asst_token}"}

        cardio_asst_token = (
            await api_client.post(
                "/api/v1/auth/login",
                json={"email": "arjun.cardio.intake@medixai.local", "password": "intake123"},
            )
        ).json()["data"]["token"]
        cardio_asst_headers = {"Authorization": f"Bearer {cardio_asst_token}"}

        # 2. Pulmonology handoff: assistant creates & updates fictional patient -> Pulmonology doctor assesses
        p_create = await api_client.post(
            "/api/v1/patients",
            headers=pulm_asst_headers,
            json={
                "name": "Fictional Intake Delta",
                "patient_code": "PAT-FICT-PULM-1",
                "gender": "female",
                "date_of_birth": "1982-05-14",
                "medical_history": "Initial cough intake note",
            },
        )
        assert p_create.status_code == 200
        pulm_patient = p_create.json()["data"]
        assert pulm_patient["department"] == "pulmonology"

        p_upd = await api_client.put(
            f"/api/v1/patients/{pulm_patient['patient_id']}",
            headers=pulm_asst_headers,
            json={
                "phone": "555-0191",
                "address": "Intake Ward A",
                "medical_history": "Updated intake: persistent cough for 3 weeks",
            },
        )
        assert p_upd.status_code == 200
        assert "persistent cough" in p_upd.json()["data"]["medical_history"]

        # Pulmonology doctor sees patient in selection list & runs X-ray assessment
        doc_pulm_list = await api_client.get("/api/v1/patients", headers=pulm_doc_headers)
        assert any(
            row["patient_id"] == pulm_patient["patient_id"]
            for row in doc_pulm_list.json()["data"]
        )

        cxr_bytes = _make_clean_cxr_png()
        pulm_pred_res = await api_client.post(
            f"/api/v1/specialties/pulmonology/predict-image?patient_id={pulm_patient['patient_id']}",
            headers=pulm_doc_headers,
            files={"file": ("fictional_pulm_scan.png", cxr_bytes, "image/png")},
        )
        assert pulm_pred_res.status_code == 200
        pulm_pred = pulm_pred_res.json()["data"]
        pulm_assess_id = pulm_pred["assessment_id"]
        pulm_review_id = pulm_pred["review_id"]

        # 3. Cardiology handoff: Cardiology assistant creates & updates patient -> Cardiology doctor assesses
        c_create = await api_client.post(
            "/api/v1/patients",
            headers=cardio_asst_headers,
            json={
                "name": "Fictional Intake Vega",
                "patient_code": "PAT-FICT-CARD-1",
                "gender": "male",
                "date_of_birth": "1974-11-02",
                "medical_history": "Elevated resting BP at triage",
            },
        )
        assert c_create.status_code == 200
        cardio_patient = c_create.json()["data"]
        assert cardio_patient["department"] == "cardiology"

        # Cardiology doctor sees Cardio intake patient, does NOT see Pulmonology patient
        doc_cardio_list = await api_client.get("/api/v1/patients", headers=cardio_doc_headers)
        doc_cardio_ids = {row["patient_id"] for row in doc_cardio_list.json()["data"]}
        assert cardio_patient["patient_id"] in doc_cardio_ids
        assert pulm_patient["patient_id"] not in doc_cardio_ids

        # Cardiology doctor cannot assess Pulmonology patient even directly by patient_id (403)
        assert (
            await api_client.post(
                "/api/v1/specialties/cardiology/predict",
                headers=cardio_doc_headers,
                json={
                    "patient_id": pulm_patient["patient_id"],
                    "specialty": "cardiology",
                    "input_data": VALID_HIGH_RISK,
                },
            )
        ).status_code == 403

        cardio_pred_res = await api_client.post(
            "/api/v1/specialties/cardiology/predict",
            headers=cardio_doc_headers,
            json={
                "patient_id": cardio_patient["patient_id"],
                "specialty": "cardiology",
                "input_data": VALID_HIGH_RISK,
            },
        )
        assert cardio_pred_res.status_code == 200
        cardio_assess_id = cardio_pred_res.json()["data"]["assessment_id"]

        # 4. Server-side assistant permission enforcement (403 Forbidden across clinical/admin APIs)
        for headers, own_pat, other_pat in (
            (pulm_asst_headers, pulm_patient, cardio_patient),
            (cardio_asst_headers, cardio_patient, pulm_patient),
        ):
            assert (
                await api_client.post(
                    "/api/v1/specialties/cardiology/predict",
                    headers=headers,
                    json={
                        "patient_id": own_pat["patient_id"],
                        "specialty": "cardiology",
                        "input_data": VALID_HIGH_RISK,
                    },
                )
            ).status_code == 403
            assert (
                await api_client.post(
                    "/api/v1/specialties/pulmonology/predict-image",
                    headers=headers,
                    files={"file": ("blocked_asst.png", cxr_bytes, "image/png")},
                )
            ).status_code == 403
            assert (
                await api_client.post(
                    f"/api/v1/specialties/pulmonology/predict-image?patient_id={own_pat['patient_id']}",
                    headers=headers,
                    files={"file": ("blocked_asst.png", cxr_bytes, "image/png")},
                )
            ).status_code == 403
            assert (
                await api_client.get("/api/v1/assessments", headers=headers)
            ).status_code == 403
            assert (
                await api_client.get(f"/api/v1/assessments/{cardio_assess_id}", headers=headers)
            ).status_code == 403
            assert (
                await api_client.get(f"/api/v1/assessments/{pulm_assess_id}", headers=headers)
            ).status_code == 403
            assert (
                await api_client.post(
                    f"/api/v1/assessments/{cardio_assess_id}/feedback",
                    headers=headers,
                    json={"decision": "accept"},
                )
            ).status_code == 403
            assert (
                await api_client.post(
                    "/api/v1/specialties/pulmonology/feedback",
                    headers=headers,
                    json={"review_id": pulm_review_id, "decision": "accept"},
                )
            ).status_code == 403
            assert (
                await api_client.post(
                    f"/api/v1/assessments/{cardio_assess_id}/report",
                    headers=headers,
                )
            ).status_code == 403
            assert (
                await api_client.get("/api/v1/specialties/cardiology/schema", headers=headers)
            ).status_code == 403
            assert (
                await api_client.get("/api/v1/admin/assistants", headers=headers)
            ).status_code == 403

            # Cross-department patient isolation
            other_id = other_pat["patient_id"]
            assert (
                await api_client.get(f"/api/v1/patients/{other_id}", headers=headers)
            ).status_code == 403
            assert (
                await api_client.put(
                    f"/api/v1/patients/{other_id}",
                    headers=headers,
                    json={"address": "Cross-dept write attempt"},
                )
            ).status_code == 403
            list_ids = {
                row["patient_id"]
                for row in (await api_client.get("/api/v1/patients", headers=headers)).json()["data"]
            }
            assert own_pat["patient_id"] in list_ids
            assert other_id not in list_ids
            # Cannot spoof department during create
            assert (
                await api_client.post(
                    "/api/v1/patients",
                    headers=headers,
                    json={
                        "name": "Spoof Dept",
                        "department": other_pat["department"],
                    },
                )
            ).status_code == 403

        # 4b. Intake report uploads, extraction, handoff retrieval & department isolation
        # Unauthenticated report read fails closed (401)
        assert (
            await api_client.get(f"/api/v1/patients/{pulm_patient['patient_id']}/reports")
        ).status_code == 401

        # Invalid file format rejected on Pulmonology intake upload
        bad_upload = await api_client.post(
            f"/api/v1/patients/{pulm_patient['patient_id']}/reports/upload",
            headers=pulm_asst_headers,
            files={"file": ("notes.txt", b"not an image", "text/plain")},
        )
        assert bad_upload.status_code in {400, 415}

        # Valid Pulmonology intake CXR upload succeeds WITHOUT creating an assessment
        cxr_upload = await api_client.post(
            f"/api/v1/patients/{pulm_patient['patient_id']}/reports/upload",
            headers=pulm_asst_headers,
            files={"file": ("intake_cxr.png", _make_clean_cxr_png(), "image/png")},
            data={"symptoms": '{"Cough": "present", "Fever": "absent"}'},
        )
        assert cxr_upload.status_code == 200
        cxr_report = cxr_upload.json()["data"]["reports"][0]
        assert cxr_report["report_kind"] == "chest_xray"
        assert cxr_report["has_file"] is True
        assert cxr_report["confirmed_fields"]["symptoms"] == {"Cough": "present", "Fever": "absent"}

        # Cross-department doctor/assistant cannot view or download Pulmonology reports (403)
        assert (
            await api_client.get(
                f"/api/v1/patients/{pulm_patient['patient_id']}/reports",
                headers=cardio_asst_headers,
            )
        ).status_code == 403
        assert (
            await api_client.get(
                f"/api/v1/patients/{pulm_patient['patient_id']}/reports/{cxr_report['report_id']}/file",
                headers=cardio_doc_headers,
            )
        ).status_code == 403

        # Pulmonology doctor sees the attached CXR & downloads clean bytes
        pulm_reports = await api_client.get(
            f"/api/v1/patients/{pulm_patient['patient_id']}/reports",
            headers=pulm_doc_headers,
        )
        assert pulm_reports.status_code == 200
        assert len(pulm_reports.json()["data"]) == 1
        pulm_file_resp = await api_client.get(
            f"/api/v1/patients/{pulm_patient['patient_id']}/reports/{cxr_report['report_id']}/file",
            headers=pulm_doc_headers,
        )
        assert pulm_file_resp.status_code == 200
        assert pulm_file_resp.headers["content-type"].startswith("image/png")

        # Cardiology assistant accesses Cardiology document extraction, saves reviewed fields to intake
        assert (
            await api_client.get(
                "/api/v1/specialties/cardiology/documents/profile",
                headers=cardio_asst_headers,
            )
        ).status_code == 200
        assert (
            await api_client.get(
                "/api/v1/specialties/cardiology/documents/profile",
                headers=pulm_asst_headers,
            )
        ).status_code == 403

        cardio_pdf = build_digital_pdf_bytes(
            [
                [
                    "Lipid Profile Report",
                    "Report Date: 2026-12-10",
                    "Age: 61 years",
                    "Sex: Male",
                    "Total Cholesterol: 245 mg/dL",
                ]
            ]
        )
        assert (
            await api_client.post(
                "/api/v1/specialties/cardiology/documents/extract",
                headers=pulm_asst_headers,
                files=[("files", ("lipid.pdf", cardio_pdf, "application/pdf"))],
            )
        ).status_code == 403

        ext_resp = await api_client.post(
            "/api/v1/specialties/cardiology/documents/extract",
            headers=cardio_asst_headers,
            files=[("files", ("lipid.pdf", cardio_pdf, "application/pdf"))],
        )
        assert ext_resp.status_code == 200
        ext_batch = ext_resp.json()["data"]
        assert ext_batch["suggested_values"] == {"age": 61, "sex": 1, "chol": 245}

        save_cardio_rep = await api_client.post(
            f"/api/v1/patients/{cardio_patient['patient_id']}/reports",
            headers=cardio_asst_headers,
            json={
                "specialty": "cardiology",
                "documents": ext_batch["documents"],
                "confirmed_fields": ext_batch["suggested_values"],
            },
        )
        assert save_cardio_rep.status_code == 200

        # Cardiology doctor retrieves saved report + confirmed fields for assessment
        cardio_doc_reports = await api_client.get(
            f"/api/v1/patients/{cardio_patient['patient_id']}/reports",
            headers=cardio_doc_headers,
        )
        assert cardio_doc_reports.status_code == 200
        rep_items = cardio_doc_reports.json()["data"]
        assert len(rep_items) == 1
        assert rep_items[0]["confirmed_fields"] == {"age": 61, "sex": 1, "chol": 245}

        # Pulmonology assistant cannot read/save Cardiology patient reports
        assert (
            await api_client.get(
                f"/api/v1/patients/{cardio_patient['patient_id']}/reports",
                headers=pulm_asst_headers,
            )
        ).status_code == 403

        # 5. Reassign Pulmonology assistant -> Cardiology: immediately revokes Pulmonology access!
        assert (
            await api_client.put(
                f"/api/v1/admin/assistants/{pulm_asst['user_id']}/department",
                headers=cardio_doc_headers,
                json={"department": "cardiology"},
            )
        ).status_code == 403

        reassign = await api_client.put(
            f"/api/v1/admin/assistants/{pulm_asst['user_id']}/department",
            headers=adm_headers,
            json={"department": "cardiology"},
        )
        assert reassign.status_code == 200
        assert reassign.json()["data"]["department"] == "cardiology"

        # Using the SAME existing token, Maya now sees Cardiology and is 403 on Pulmonology
        me_after = (await api_client.get("/api/v1/auth/me", headers=pulm_asst_headers)).json()[
            "data"
        ]
        assert me_after["department"] == "cardiology"

        after_list_ids = {
            row["patient_id"]
            for row in (
                await api_client.get("/api/v1/patients", headers=pulm_asst_headers)
            ).json()["data"]
        }
        assert cardio_patient["patient_id"] in after_list_ids
        assert pulm_patient["patient_id"] not in after_list_ids

        assert (
            await api_client.get(
                f"/api/v1/patients/{pulm_patient['patient_id']}",
                headers=pulm_asst_headers,
            )
        ).status_code == 403
        assert (
            await api_client.put(
                f"/api/v1/patients/{pulm_patient['patient_id']}",
                headers=pulm_asst_headers,
                json={"medical_history": "Revoked edit attempt"},
            )
        ).status_code == 403
        assert (
            await api_client.get(
                f"/api/v1/patients/{cardio_patient['patient_id']}",
                headers=pulm_asst_headers,
            )
        ).status_code == 200
        assert (
            await api_client.get(
                f"/api/v1/patients/{pulm_patient['patient_id']}/reports",
                headers=pulm_asst_headers,
            )
        ).status_code == 403
    finally:
        reset_pulmonology_review_caches()
        registry._modules.pop("pulmonology", None)
        if prev is not None:
            registry._modules["pulmonology"] = prev
        get_settings.cache_clear()
