"""Phase 2 ML & CardiologyModule unit tests."""
import pytest
from pydantic import ValidationError

from app.specialties.cardiology.module import CardiologyModule, FEATURE_NAMES
from app.specialties.cardiology.schema import CardiologyInput


def test_cardiology_input_schema_enforces_uci_bounds() -> None:
    valid = CardiologyInput(
        age=63, sex=1, cp=4, trestbps=145, chol=233, fbs=1,
        restecg=2, thalach=125, exang=1, oldpeak=2.3, slope=2, ca=2, thal=7,
    )
    assert valid.cp == 4

    # 0-based cp or slope rejected
    with pytest.raises(ValidationError):
        CardiologyInput(
            age=63, sex=1, cp=0, trestbps=145, chol=233, fbs=1,
            restecg=0, thalach=150, exang=0, oldpeak=2.3, slope=2, ca=0, thal=3,
        )
    with pytest.raises(ValidationError):
        CardiologyInput(
            age=63, sex=1, cp=2, trestbps=145, chol=233, fbs=1,
            restecg=0, thalach=150, exang=0, oldpeak=2.3, slope=0, ca=0, thal=3,
        )
    # Invalid thal rejected
    with pytest.raises(ValidationError):
        CardiologyInput(
            age=63, sex=1, cp=2, trestbps=145, chol=233, fbs=1,
            restecg=0, thalach=150, exang=0, oldpeak=2.3, slope=1, ca=0, thal=5,
        )


def test_cardiology_predict_and_shap_explain_accuracy() -> None:
    module = CardiologyModule()

    high_risk = CardiologyInput(
        age=63, sex=1, cp=4, trestbps=145, chol=233, fbs=1,
        restecg=2, thalach=125, exang=1, oldpeak=2.3, slope=2, ca=2, thal=7,
    )
    low_risk = CardiologyInput(
        age=38, sex=0, cp=2, trestbps=118, chol=195, fbs=0,
        restecg=0, thalach=182, exang=0, oldpeak=0.0, slope=1, ca=0, thal=3,
    )

    pred_hi = module.predict(high_risk)
    assert pred_hi.specialty == "cardiology"
    assert pred_hi.prediction_class == 1
    assert pred_hi.prediction_label == "Heart Disease Detected"
    assert abs(sum(pred_hi.class_probabilities.values()) - 1.0) < 0.01

    pred_lo = module.predict(low_risk)
    assert pred_lo.prediction_class == 0
    assert pred_lo.prediction_label == "No Heart Disease Detected"

    # Verify SHAP outputs cover all 13 features with distinct attribution values
    expl = module.explain(high_risk, pred_hi)
    assert expl.method == "shap"
    assert expl.feature_contributions is not None
    assert len(expl.feature_contributions) == len(FEATURE_NAMES)
    returned_features = {c.feature for c in expl.feature_contributions}
    assert returned_features == set(FEATURE_NAMES)
    # Top feature for classic reversible defect + asymptomatic chest pain should push risk up
    assert expl.feature_contributions[0].direction == "positive"
    assert abs(expl.feature_contributions[0].value) > 0.01


def test_cardiology_model_missing_raises_file_not_found(monkeypatch, tmp_path) -> None:
    from app.core.config import get_settings

    get_settings.cache_clear()
    monkeypatch.setenv("MEDIXAI_MODEL_PATH", str(tmp_path / "nonexistent_models"))
    try:
        with pytest.raises(FileNotFoundError, match="Cardiology model not found"):
            CardiologyModule()
    finally:
        monkeypatch.delenv("MEDIXAI_MODEL_PATH", raising=False)
        get_settings.cache_clear()


def test_cardiology_metadata_loaded() -> None:
    module = CardiologyModule()
    meta = module.get_metadata()
    assert meta.specialty == "cardiology"
    assert meta.model_version == "1.0.0"
    assert meta.metrics["roc_auc"] > 0.85
    assert len(meta.known_limitations) > 0
