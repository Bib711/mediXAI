"""Phase 1 architecture tests: registry, error envelope, auth seam, repositories, extensibility."""
import pytest
from fastapi import Request
from pydantic import BaseModel, Field

from app.core.errors import (
    FeedbackError,
    InputValidationError,
    ModelNotAvailableError,
    PredictionError,
    SpecialtyNotFoundError,
    medixai_error_handler,
    unexpected_error_handler,
)
from app.core.registry import SpecialtyRegistry
from app.repository.assessment_repo import AssessmentRepository
from app.repository.audit_repo import AuditLogRepository
from app.repository.feedback_repo import FeedbackRepository
from app.repository.patient_repo import PatientRepository
from app.repository.report_repo import ReportRepository
from app.services.auth_service import AuthService
from app.specialties.base import (
    ExplanationResult,
    ModelMetadata,
    PredictionResult,
    SpecialtyModule,
)


class _DummyInput(BaseModel):
    marker: float = Field(ge=0.0, le=100.0)


class _MockSpecialtyModule(SpecialtyModule):
    """Minimal second specialty module proving contract extensibility."""

    def get_input_schema(self) -> type[BaseModel]:
        return _DummyInput

    def predict(self, validated_input: BaseModel) -> PredictionResult:
        val = float(getattr(validated_input, "marker"))
        cls = 1 if val >= 50.0 else 0
        prob = 0.88 if cls == 1 else 0.82
        return PredictionResult(
            case_id="PULM-TEST01",
            specialty="pulmonology_mock",
            model_version="0.1.0",
            prediction_label="Condition Suspected" if cls else "Normal",
            prediction_class=cls,
            class_probabilities={"normal": 1 - prob if cls else prob, "suspected": prob if cls else 1 - prob},
            probability_display=prob,
            low_confidence_flag=False,
            flag_threshold=0.65,
            input_summary={"marker": val},
        )

    def explain(self, validated_input: BaseModel, prediction: PredictionResult) -> ExplanationResult:
        return ExplanationResult(
            method="grad_cam",
            heatmap_base64="ZmFrZV9oZWF0bWFw",
            explanation_text="Grad-CAM region attribution generated.",
        )

    def get_metadata(self) -> ModelMetadata:
        return ModelMetadata(
            specialty="pulmonology_mock",
            model_version="0.1.0",
            model_type="MockCNN",
            training_date="2026-01-01T00:00:00Z",
            dataset_name="Mock Chest X-Ray",
            dataset_source="internal-test",
            dataset_size=10,
            class_distribution={"normal": 5, "suspected": 5},
            metrics={"accuracy": 0.85, "roc_auc": 0.90},
            supported_conditions=["Mock Condition"],
            known_limitations=["Test mock only"],
            xai_method="grad_cam",
            preprocessing_steps=["Normalize"],
            artifact_hash="abc123",
            status="candidate",
        )

    def get_flag_threshold(self) -> float:
        return 0.65


def test_registry_register_get_list_and_errors() -> None:
    reg = SpecialtyRegistry()
    assert reg.count() == 0
    assert reg.list_specialties() == []
    assert not reg.has("cardiology")

    mod = _MockSpecialtyModule()
    reg.register("pulmonology_mock", mod)

    assert reg.count() == 1
    assert reg.has("pulmonology_mock")
    assert reg.get("pulmonology_mock") is mod
    assert reg.list_specialties() == ["pulmonology_mock"]

    with pytest.raises(ValueError, match="already registered"):
        reg.register("pulmonology_mock", mod)

    with pytest.raises(KeyError, match="not registered"):
        reg.get("missing")


@pytest.mark.asyncio
async def test_error_handlers_map_all_custom_exceptions_cleanly() -> None:
    scope = {"type": "http", "method": "GET", "path": "/test", "headers": []}
    req = Request(scope)
    req.state.request_id = "req-test-123"

    cases = [
        (SpecialtyNotFoundError("dermatology"), 404, "specialty_not_found"),
        (ModelNotAvailableError("cardiology"), 503, "model_not_available"),
        (InputValidationError("Invalid value"), 422, "validation_error"),
        (PredictionError("Inference failed"), 500, "prediction_error"),
        (FeedbackError("Duplicate feedback"), 400, "feedback_error"),
    ]
    for exc, expected_status, expected_code in cases:
        resp = await medixai_error_handler(req, exc)
        assert resp.status_code == expected_status
        assert expected_code in resp.body.decode()
        assert "req-test-123" in resp.body.decode()

    unhandled = await unexpected_error_handler(req, RuntimeError("secret db path"))
    assert unhandled.status_code == 500
    body = unhandled.body.decode()
    assert "secret db path" not in body
    assert "internal_error" in body


@pytest.mark.asyncio
async def test_auth_seam_register_and_login(db_session) -> None:
    from app.core.registry import registry

    added_temp = False
    if not registry.has("cardiology"):
        registry._modules["cardiology"] = _MockSpecialtyModule()
        added_temp = True
    try:
        auth = AuthService(db_session)
        with pytest.raises(ValueError, match="Department is required"):
            await auth.register(
                name="Dr. NoDept", email="nodept@medixai.local", password="securepassword", role="doctor"
            )

        created = await auth.register(
            name="Dr. Ada",
            email="ada@medixai.local",
            password="securepassword",
            role="doctor",
            department="cardiology",
        )
        assert created["email"] == "ada@medixai.local"
        assert created["department"] == "cardiology"

        with pytest.raises(ValueError, match="already registered"):
            await auth.register(
                name="Dup",
                email="ada@medixai.local",
                password="securepassword",
                department="cardiology",
            )

        login_ok = await auth.login("ada@medixai.local", "securepassword")
        assert login_ok["user"]["name"] == "Dr. Ada"
        # Signed HS256 JWT has 3 dot-separated base64url segments
        assert len(login_ok["token"].split(".")) == 3
        assert login_ok["token_type"] == "bearer"

        with pytest.raises(ValueError, match="Invalid email or password"):
            await auth.login("ada@medixai.local", "wrongpassword")
    finally:
        if added_temp:
            registry._modules.pop("cardiology", None)


@pytest.mark.asyncio
async def test_repositories_crud_roundtrip(db_session) -> None:
    patient_repo = PatientRepository(db_session)
    assessment_repo = AssessmentRepository(db_session)
    feedback_repo = FeedbackRepository(db_session)
    report_repo = ReportRepository(db_session)
    audit_repo = AuditLogRepository(db_session)

    patient = await patient_repo.create({"name": "Subject One", "gender": "female"})
    assert patient.patient_code.startswith("PAT-")

    assessment = await assessment_repo.create({
        "patient_id": patient.patient_id,
        "doctor_id": "demo-doctor",
        "specialty": "cardiology",
        "input_type": "clinical",
        "prediction": "No Heart Disease Detected",
        "prediction_class": 0,
        "probability": 0.91,
        "class_probabilities": {"no_disease": 0.91, "disease": 0.09},
        "low_confidence_flag": False,
        "flag_threshold": 0.65,
    })
    await assessment_repo.save_explanation({
        "assessment_id": assessment.assessment_id,
        "method": "shap",
        "feature_contributions": [{"feature": "thal", "display_name": "Thalassemia", "value": -0.1, "direction": "negative"}],
        "explanation_text": "Test explanation",
    })
    fb = await feedback_repo.create({
        "assessment_id": assessment.assessment_id,
        "doctor_id": "demo-doctor",
        "decision": "accept",
        "review_status": "pending",
    })
    rep = await report_repo.create({
        "assessment_id": assessment.assessment_id,
        "report_path": "reports/test.pdf",
    })
    await audit_repo.create({
        "user_id": "demo-doctor",
        "action": "test_event",
        "entity_type": "assessment",
        "entity_id": assessment.assessment_id,
    })

    loaded = await assessment_repo.get_by_id(assessment.assessment_id)
    assert loaded is not None
    assert loaded.explanation is not None
    assert loaded.feedback.feedback_id == fb.feedback_id
    assert loaded.report.report_id == rep.report_id

    logs, total_logs = await audit_repo.list_logs(entity_type="assessment")
    assert total_logs >= 1
    assert logs[0].action == "test_event"


@pytest.mark.asyncio
async def test_extensibility_register_second_specialty_via_api(api_client) -> None:
    """Proves a new specialty works through existing routes with zero route changes."""
    from app.core.registry import registry

    mock_name = "pulmonology_mock"
    registry._modules[mock_name] = _MockSpecialtyModule()
    try:
        schema_res = await api_client.get(f"/api/v1/specialties/{mock_name}/schema")
        assert schema_res.status_code == 200
        assert "marker" in schema_res.json()["data"]["properties"]

        pat_res = await api_client.post("/api/v1/patients", json={"name": "Ext Patient", "gender": "other"})
        patient_id = pat_res.json()["data"]["patient_id"]

        pred_res = await api_client.post(
            f"/api/v1/specialties/{mock_name}/predict",
            json={"patient_id": patient_id, "specialty": mock_name, "input_data": {"marker": 78.5}},
        )
        assert pred_res.status_code == 200
        payload = pred_res.json()["data"]
        assert payload["prediction"]["label"] == "Condition Suspected"
        assert payload["explanation"]["method"] == "grad_cam"
        assert payload["explanation"]["heatmap"] == "ZmFrZV9oZWF0bWFw"
    finally:
        registry._modules.pop(mock_name, None)
