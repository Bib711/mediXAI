"""Integration tests for Cardiology medical report upload, extraction, and prediction workflow."""
import pytest
from httpx import AsyncClient
from sqlalchemy import select

from app.domain.models import AuditLog
from tests.test_api_workflow import VALID_HIGH_RISK
from tests.test_documents_engine import (
    build_digital_pdf_bytes,
    build_report_image,
    build_scanned_pdf_bytes,
)


@pytest.mark.asyncio
async def test_cardiology_document_profile_endpoint(api_client: AsyncClient):
    resp = await api_client.get("/api/v1/specialties/cardiology/documents/profile")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "success"
    data = body["data"]
    assert data["specialty"] == "cardiology"
    cat_ids = {c["category_id"] for c in data["supported_categories"]}
    assert {"ecg_report", "lipid_profile", "blood_investigation", "cardiac_clinical_summary"} <= cat_ids
    field_names = {f["field_name"] for f in data["extractable_fields"]}
    assert len(field_names) == 13


@pytest.mark.asyncio
async def test_extract_digital_pdf_report_and_no_invented_values(api_client: AsyncClient):
    pdf = build_digital_pdf_bytes(
        [
            [
                "Lipid Profile Report",
                "Report Date: 2026-11-12",
                "Age: 59 years",
                "Sex: Male",
                "Total Cholesterol: 248 mg/dL",
                "LDL Cholesterol: 165 mg/dL",
                "HDL Cholesterol: 39 mg/dL",
            ]
        ]
    )

    resp = await api_client.post(
        "/api/v1/specialties/cardiology/documents/extract",
        files=[("files", ("lipid_panel.pdf", pdf, "application/pdf"))],
    )
    assert resp.status_code == 200
    data = resp.json()["data"]
    assert data["document_count"] == 1
    doc = data["documents"][0]
    assert doc["status"] == "processed"
    assert doc["document_category"] == "lipid_profile"
    assert doc["extraction_method"] == "digital_text"
    assert doc["report_date"] == "2026-11-12"

    # Only values explicitly present are mapped; missing features must NOT be fabricated
    suggested = data["suggested_values"]
    assert suggested == {"age": 59, "sex": 1, "chol": 248}
    assert "trestbps" not in suggested
    assert "thal" not in suggested

    # LDL & HDL remain informational additional findings, not model inputs
    extra_names = {item["name"] for item in data["additional_findings"]}
    assert "LDL Cholesterol" in extra_names
    assert "HDL Cholesterol" in extra_names


@pytest.mark.asyncio
async def test_extract_scanned_pdf_and_png_image_via_real_ocr(api_client: AsyncClient):
    scanned_pdf = build_scanned_pdf_bytes(
        [
            "Exercise Stress ECG Report",
            "Maximum Heart Rate: 162 bpm",
            "ST Depression: 2.4 mm",
            "ST Slope: Downsloping",
            "Exercise Induced Angina: Yes",
        ]
    )
    png_bytes = build_report_image(
        [
            "Blood Investigation Panel",
            "Fasting Blood Sugar: 142 mg/dL",
            "Total Cholesterol: 236 mg/dL",
        ],
        fmt="PNG",
    )

    resp = await api_client.post(
        "/api/v1/specialties/cardiology/documents/extract",
        files=[
            ("files", ("scanned_ecg.pdf", scanned_pdf, "application/pdf")),
            ("files", ("blood_lab.png", png_bytes, "image/png")),
        ],
    )
    assert resp.status_code == 200
    data = resp.json()["data"]
    assert data["document_count"] == 2
    assert data["documents"][0]["extraction_method"] == "ocr"
    assert data["documents"][1]["extraction_method"] == "ocr"

    suggested = data["suggested_values"]
    assert suggested["thalach"] == 162
    assert suggested["oldpeak"] == pytest.approx(2.4, abs=0.1)
    assert suggested["slope"] == 3
    assert suggested["exang"] == 1
    assert suggested["fbs"] == 1
    assert suggested["chol"] == 236


@pytest.mark.asyncio
async def test_extract_jpeg_image_report_and_unit_conversions(api_client: AsyncClient):
    jpg_bytes = build_report_image(
        [
            "Cardiology Clinical Lab Report",
            "Total Cholesterol: 6.2 mmol/L",
            "Fasting Glucose: 7.5 mmol/L",
            "Resting BP: 146/92 mmHg",
        ],
        fmt="JPEG",
    )

    resp = await api_client.post(
        "/api/v1/specialties/cardiology/documents/extract",
        files=[("files", ("vitals_photo.jpg", jpg_bytes, "image/jpeg"))],
    )
    assert resp.status_code == 200
    data = resp.json()["data"]
    suggested = data["suggested_values"]
    assert suggested["chol"] == pytest.approx(239.8, abs=0.2)
    assert suggested["fbs"] == 1
    assert suggested["trestbps"] == 146


@pytest.mark.asyncio
async def test_unsupported_file_and_irrelevant_pdf_content(api_client: AsyncClient):
    # Unsupported file extension -> HTTP 415
    bad_ext = await api_client.post(
        "/api/v1/specialties/cardiology/documents/extract",
        files=[("files", ("notes.txt", b"random notes", "text/plain"))],
    )
    assert bad_ext.status_code == 415
    assert bad_ext.json()["error"]["code"] == "unsupported_media_type"

    # Valid PDF whose text is unrelated to Cardiology -> flagged unsupported_content
    receipt_pdf = build_digital_pdf_bytes(
        [
            [
                "Downtown Coffee Roasters",
                "Invoice #4421",
                "Espresso Latte: $5.50",
                "Total Paid: $6.05",
            ]
        ]
    )
    irrelevant = await api_client.post(
        "/api/v1/specialties/cardiology/documents/extract",
        files=[("files", ("coffee_receipt.pdf", receipt_pdf, "application/pdf"))],
    )
    assert irrelevant.status_code == 200
    data = irrelevant.json()["data"]
    assert data["documents"][0]["status"] == "unsupported_content"
    assert data["documents"][0]["document_category"] == "unsupported_document"
    assert data["documents"][0]["is_relevant_to_specialty"] is False
    assert data["extracted_fields"] == []
    assert data["suggested_values"] == {}
    assert len(data["warnings"]) >= 1


@pytest.mark.asyncio
async def test_multi_report_conflict_detection_and_out_of_range_guard(api_client: AsyncClient):
    ecg_pdf = build_digital_pdf_bytes(
        [
            [
                "Cardiology ECG Report",
                "Resting BP: 134/84 mmHg",
                "Resting ECG: ST-T Wave Abnormality",
                "Thallium Scan: Reversible Defect",
                "Major Vessels: 2",
            ]
        ]
    )
    consult_pdf = build_digital_pdf_bytes(
        [
            [
                "Cardiology Consultation Note",
                "Resting Blood Pressure: 158/96 mmHg",
                "Total Cholesterol: 950 mg/dL",
                "Chest Pain Type: Typical Angina",
            ]
        ]
    )

    resp = await api_client.post(
        "/api/v1/specialties/cardiology/documents/extract",
        files=[
            ("files", ("ecg.pdf", ecg_pdf, "application/pdf")),
            ("files", ("consult.pdf", consult_pdf, "application/pdf")),
        ],
    )
    assert resp.status_code == 200
    data = resp.json()["data"]

    # Conflicting trestbps (134 vs 158) MUST NOT be silently guessed into suggested_values
    conflict_fields = {c["field_name"]: c for c in data["conflicts"]}
    assert "trestbps" in conflict_fields
    assert len(conflict_fields["trestbps"]["candidates"]) == 2
    assert "trestbps" not in data["suggested_values"]

    # Out-of-range chol (950 > 700 max) MUST be flagged and excluded from suggested_values
    chol_fields = [f for f in data["extracted_fields"] if f["field_name"] == "chol"]
    assert len(chol_fields) == 1
    assert chol_fields[0]["validation_status"] == "out_of_range"
    assert "chol" not in data["suggested_values"]

    # Non-conflicting valid fields merge cleanly
    assert data["suggested_values"]["restecg"] == 1
    assert data["suggested_values"]["thal"] == 7
    assert data["suggested_values"]["ca"] == 2
    assert data["suggested_values"]["cp"] == 1


@pytest.mark.asyncio
async def test_end_to_end_extract_merge_and_predict_plus_audit_no_pii(
    api_client: AsyncClient, db_session
):
    ecg_pdf = build_digital_pdf_bytes(
        [
            [
                "Exercise Stress ECG Report",
                "Patient Name: John Doe Confidential",
                "Age: 62 years",
                "Sex: Male",
                "Chest Pain Type: Asymptomatic",
                "Resting ECG: Left Ventricular Hypertrophy",
                "Maximum Heart Rate: 125 bpm",
                "Exercise Induced Angina: Yes",
                "ST Depression: 2.6 mm",
                "ST Slope: Downsloping",
            ]
        ]
    )
    lab_pdf = build_digital_pdf_bytes(
        [
            [
                "Lipid & Cardiac Panel",
                "Resting BP: 155/92 mmHg",
                "Total Cholesterol: 268 mg/dL",
                "Fasting Blood Sugar: 145 mg/dL",
                "Major Vessels: 2",
                "Thallium Test: Reversible Defect",
            ]
        ]
    )

    extract_resp = await api_client.post(
        "/api/v1/specialties/cardiology/documents/extract",
        files=[
            ("files", ("john_doe_ecg.pdf", ecg_pdf, "application/pdf")),
            ("files", ("john_doe_lipid.pdf", lab_pdf, "application/pdf")),
        ],
    )
    assert extract_resp.status_code == 200
    suggested = extract_resp.json()["data"]["suggested_values"]
    assert len(suggested) == 13

    # Create patient cleanly for the existing prediction workflow
    patient_resp = await api_client.post(
        "/api/v1/patients",
        json={"name": "Synthetic Cardio Test Patient", "gender": "male"},
    )
    assert patient_resp.status_code in (200, 201)
    patient_id = patient_resp.json()["data"]["patient_id"]

    # Clinician overrides one extracted reading manually before predicting
    merged_inputs = {**suggested, "chol": 272}
    pred_resp = await api_client.post(
        "/api/v1/specialties/cardiology/predict",
        json={
            "patient_id": patient_id,
            "specialty": "cardiology",
            "input_data": merged_inputs,
        },
    )
    assert pred_resp.status_code == 200
    pred_data = pred_resp.json()["data"]
    assert pred_data["specialty"] == "cardiology"
    assert "prediction" in pred_data
    assert len(pred_data["explanation"]["feature_contributions"]) > 0

    # Verify manual-only prediction still works identically without upload
    manual_resp = await api_client.post(
        "/api/v1/specialties/cardiology/predict",
        json={
            "patient_id": patient_id,
            "specialty": "cardiology",
            "input_data": VALID_HIGH_RISK,
        },
    )
    assert manual_resp.status_code == 200

    # Verify AuditLog records batch_id cleanly and leaks ZERO filename or patient PII
    logs_res = await db_session.execute(
        select(AuditLog).where(AuditLog.action == "document_extracted")
    )
    logs = list(logs_res.scalars().all())
    assert len(logs) == 1
    assert logs[0].entity_type == "specialty_document_batch"
    assert "John Doe" not in logs[0].entity_id
    assert "john_doe" not in logs[0].entity_id


@pytest.mark.asyncio
async def test_multipage_hospital_checkup_demotes_resting_hr_and_avoids_stage_age_false_match(
    api_client: AsyncClient,
):
    hospital_pdf = build_digital_pdf_bytes(
        [
            [
                "METRO HEART & VASCULAR HOSPITAL",
                "Patient Name: Rajesh Kumar (Synthetic)",
                "Patient ID: PAT-HOSP-4108",
                "Age: 61 years  |  Sex: Male  |  Date of Birth: 1965-03-18",
                "Report Date: 2026-12-08",
                "Resting Blood Pressure: 152/94 mmHg (Stage 2 hypertension)",
                "Resting Heart Rate: 76 bpm",
                "Total Cholesterol: 258 mg/dL",
            ],
            [
                "Exercise Stress ECG (Bruce Protocol Stage 2)",
                "Maximum Heart Rate: 126 bpm",
                "ST Depression: 2.4 mm",
                "ST Slope: Downsloping",
                "Exercise Induced Angina: Yes",
            ],
        ]
    )

    resp = await api_client.post(
        "/api/v1/specialties/cardiology/documents/extract",
        files=[("files", ("hospital_checkup.pdf", hospital_pdf, "application/pdf"))],
    )
    assert resp.status_code == 200
    data = resp.json()["data"]
    assert data["conflicts"] == []
    assert data["suggested_values"]["age"] == 61
    assert data["suggested_values"]["thalach"] == 126
    assert data["suggested_values"]["trestbps"] == 152

    extras = {item["name"]: item["value"] for item in data["additional_findings"]}
    assert extras["Patient Name"] == "Rajesh Kumar (Synthetic)"
    assert extras["Patient ID"] == "PAT-HOSP-4108"
    assert extras["Date of Birth"] == "1965-03-18"
    assert extras["Resting Heart Rate"] == "76"
