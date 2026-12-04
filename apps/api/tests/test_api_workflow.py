"""End-to-end API workflow and failure scenario tests."""
from unittest.mock import patch

import pytest

from app.core.registry import registry


VALID_HIGH_RISK = {
    "age": 63, "sex": 1, "cp": 4, "trestbps": 145, "chol": 233,
    "fbs": 1, "restecg": 2, "thalach": 125, "exang": 1, "oldpeak": 2.3,
    "slope": 2, "ca": 2, "thal": 7,
}


@pytest.mark.asyncio
async def test_full_clinical_assessment_workflow_e2e(api_client) -> None:
    # 1. Specialties list contains active cardiology + 3 planned departments
    specs_res = await api_client.get("/api/v1/specialties")
    assert specs_res.status_code == 200
    assert specs_res.headers.get("X-Request-ID")
    spec_map = {s["name"]: s for s in specs_res.json()["data"]}
    assert set(spec_map.keys()) >= {"cardiology", "neurology", "pulmonology", "osteology"}
    assert "dermatology" not in spec_map
    assert spec_map["cardiology"]["status"] == "active"
    assert spec_map["neurology"]["status"] == "planned"

    # 2. Create patient & verify search
    pat_res = await api_client.post(
        "/api/v1/patients",
        json={"name": "Workflow Subject", "gender": "Male", "date_of_birth": "1961-04-12"},
    )
    assert pat_res.status_code == 200
    patient_id = pat_res.json()["data"]["patient_id"]

    # 3. Schema + Metadata + Evaluation PNG endpoints
    schema_res = await api_client.get("/api/v1/specialties/cardiology/schema")
    assert schema_res.status_code == 200
    assert "ui:options" in schema_res.json()["data"]["properties"]["cp"]

    meta_res = await api_client.get("/api/v1/specialties/cardiology/metadata")
    assert meta_res.status_code == 200
    assert meta_res.json()["data"]["xai_method"] == "shap"

    plot_res = await api_client.get("/api/v1/specialties/cardiology/evaluation/roc_curve")
    assert plot_res.status_code == 200
    assert plot_res.headers["content-type"] == "image/png"

    # 4. Run prediction
    pred_res = await api_client.post(
        "/api/v1/specialties/cardiology/predict",
        json={"patient_id": patient_id, "specialty": "cardiology", "input_data": VALID_HIGH_RISK},
    )
    assert pred_res.status_code == 200
    pred_data = pred_res.json()["data"]
    assessment_id = pred_data["assessment_id"]
    assert pred_data["prediction"]["label"] == "Heart Disease Detected"
    assert len(pred_data["explanation"]["feature_contributions"]) == 13

    # 5. Duplicate submission returns cached result with explanation preserved
    dup_res = await api_client.post(
        "/api/v1/specialties/cardiology/predict",
        json={"patient_id": patient_id, "specialty": "cardiology", "input_data": VALID_HIGH_RISK},
    )
    assert dup_res.status_code == 200
    assert dup_res.json()["meta"].get("cached") is True
    assert dup_res.json()["data"]["assessment_id"] == assessment_id
    assert dup_res.json()["data"]["explanation"] is not None

    # 6. History & Detail
    hist_res = await api_client.get("/api/v1/assessments")
    assert hist_res.status_code == 200
    assert hist_res.json()["total"] == 1
    assert hist_res.json()["data"][0]["patient_name"] == "Workflow Subject"

    detail_res = await api_client.get(f"/api/v1/assessments/{assessment_id}")
    assert detail_res.status_code == 200
    assert detail_res.json()["data"]["patient"]["patient_id"] == patient_id

    # 7. Submit feedback + Generate report
    fb_res = await api_client.post(
        f"/api/v1/assessments/{assessment_id}/feedback",
        json={"decision": "accept", "comments": "Matches ECG findings"},
    )
    assert fb_res.status_code == 200
    assert fb_res.json()["data"]["review_status"] == "pending"

    rep_res = await api_client.post(f"/api/v1/assessments/{assessment_id}/report")
    assert rep_res.status_code == 200
    assert rep_res.json()["data"]["assessment_id"] == assessment_id


@pytest.mark.asyncio
async def test_failure_scenarios_graceful_handling(api_client) -> None:
    # Unknown specialty -> 404
    res_404 = await api_client.get("/api/v1/specialties/dermatology/schema")
    assert res_404.status_code == 404

    # Nonexistent assessment -> 404
    res_missing = await api_client.get("/api/v1/assessments/does-not-exist")
    assert res_missing.status_code == 404

    # Malformed JSON -> 422
    res_bad_json = await api_client.post(
        "/api/v1/specialties/cardiology/predict",
        content="not json",
        headers={"Content-Type": "application/json"},
    )
    assert res_bad_json.status_code == 422

    # Nonexistent patient ID -> 422 validation error
    res_no_pat = await api_client.post(
        "/api/v1/specialties/cardiology/predict",
        json={"patient_id": "nonexistent", "specialty": "cardiology", "input_data": VALID_HIGH_RISK},
    )
    assert res_no_pat.status_code == 422

    # Out-of-range clinical input -> 422
    pat_res = await api_client.post("/api/v1/patients", json={"name": "Edge Case", "gender": "female"})
    patient_id = pat_res.json()["data"]["patient_id"]
    bad_inputs = dict(VALID_HIGH_RISK, chol=-10)
    res_oob = await api_client.post(
        "/api/v1/specialties/cardiology/predict",
        json={"patient_id": patient_id, "specialty": "cardiology", "input_data": bad_inputs},
    )
    assert res_oob.status_code == 422

    # Correct feedback missing corrected_diagnosis -> 400
    cardiology_mod = registry.get("cardiology")
    with patch.object(cardiology_mod, "explain", side_effect=RuntimeError("SHAP failure")):
        res_no_expl = await api_client.post(
            "/api/v1/specialties/cardiology/predict",
            json={"patient_id": patient_id, "specialty": "cardiology", "input_data": VALID_HIGH_RISK},
        )
    # Prediction succeeds gracefully even when SHAP fails!
    assert res_no_expl.status_code == 200
    assert res_no_expl.json()["data"]["prediction"]["label"] == "Heart Disease Detected"
    assert res_no_expl.json()["data"]["explanation"] is None

    aid = res_no_expl.json()["data"]["assessment_id"]
    res_bad_fb = await api_client.post(
        f"/api/v1/assessments/{aid}/feedback",
        json={"decision": "correct"},
    )
    assert res_bad_fb.status_code == 400
