"""Cardiology specialty module — Heart Disease prediction with SHAP explanations.

Implements the SpecialtyModule contract for the Cardiology department.
Uses a trained Random Forest model with SHAP TreeExplainer for explanations.
"""
import json
import logging
import os
import uuid

import joblib
import numpy as np
import shap
from pydantic import BaseModel

from app.core.config import get_settings
from app.specialties.base import (
    ExplanationResult,
    FeatureContribution,
    ModelMetadata,
    PredictionResult,
    SpecialtyModule,
)
from app.specialties.cardiology.schema import CardiologyInput

logger = logging.getLogger("medixai")

FEATURE_NAMES = ["age", "trestbps", "chol", "thalach", "oldpeak",
                 "sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]

FEATURE_DISPLAY_NAMES = {
    "age": "Age",
    "sex": "Sex",
    "cp": "Chest Pain Type",
    "trestbps": "Resting Blood Pressure",
    "chol": "Serum Cholesterol",
    "fbs": "Fasting Blood Sugar > 120",
    "restecg": "Resting ECG",
    "thalach": "Max Heart Rate",
    "exang": "Exercise Angina",
    "oldpeak": "ST Depression",
    "slope": "ST Segment Slope",
    "ca": "Vessels (Fluoroscopy)",
    "thal": "Thalassemia",
}


class CardiologyModule(SpecialtyModule):
    """Heart Disease prediction using Random Forest + SHAP.

    Loaded once at startup. Stateless prediction — no mutable state between calls.
    """

    def __init__(self) -> None:
        settings = get_settings()
        base_path = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "..", "..", settings.model_base_path)
        )
        self._artifact_dir = os.path.join(base_path, "artifacts", "cardiology")
        self._metadata_path = os.path.join(base_path, "metadata", "cardiology.json")

        self._model = None
        self._metadata = None
        self._explainer = None
        self._load()

    def _load(self) -> None:
        """Load model artifacts from disk."""
        model_path = os.path.join(self._artifact_dir, "model.joblib")

        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Cardiology model not found at {model_path}. "
                f"Run 'python scripts/train_cardiology.py' first."
            )

        if not os.path.exists(self._metadata_path):
            raise FileNotFoundError(
                f"Cardiology metadata not found at {self._metadata_path}."
            )

        # Load model pipeline
        logger.info(f"Loading cardiology model from {model_path}")
        self._model = joblib.load(model_path)

        # Load metadata
        with open(self._metadata_path, "r") as f:
            self._metadata_raw = json.load(f)

        # Create SHAP explainer from the raw fitted RandomForest classifier step
        classifier = self._model.named_steps["classifier"]
        self._explainer = shap.TreeExplainer(classifier)

        # Optional out-of-fold Platt calibration (applied to displayed probabilities only)
        cal_cfg = self._metadata_raw.get("calibration") or {}
        self._calibration_applied = bool(cal_cfg.get("applied", False))
        self._platt_coef = float(cal_cfg.get("coef", 1.0))
        self._platt_intercept = float(cal_cfg.get("intercept", 0.0))

        logger.info("Cardiology module loaded successfully")

    def _apply_optional_calibration(self, raw_prob_disease: float) -> float:
        """Apply stored out-of-fold Platt calibration if enabled in metadata."""
        if not self._calibration_applied:
            return raw_prob_disease
        p_clip = float(np.clip(raw_prob_disease, 1e-6, 1.0 - 1e-6))
        logit = float(np.log(p_clip / (1.0 - p_clip)))
        scaled = self._platt_coef * logit + self._platt_intercept
        if scaled >= 0:
            return float(1.0 / (1.0 + np.exp(-scaled)))
        exp_val = float(np.exp(scaled))
        return float(exp_val / (1.0 + exp_val))

    @staticmethod
    def _aggregate_shap_to_original_features(
        preprocessor, sv_array: np.ndarray
    ) -> dict[str, float]:
        """Map transformed/one-hot SHAP vector additively back to the 13 original inputs."""
        if not hasattr(preprocessor, "get_feature_names_out"):
            return {
                fname: float(sv_array[i]) if i < len(sv_array) else 0.0
                for i, fname in enumerate(FEATURE_NAMES)
            }
        out_names = list(preprocessor.get_feature_names_out())
        if len(out_names) != len(sv_array):
            return {
                fname: float(sv_array[i]) if i < len(sv_array) else 0.0
                for i, fname in enumerate(FEATURE_NAMES)
            }
        grouped = {fname: 0.0 for fname in FEATURE_NAMES}
        for i, tname in enumerate(out_names):
            raw = str(tname).split("__", 1)[-1]
            if raw in grouped:
                grouped[raw] += float(sv_array[i])
                continue
            for fname in FEATURE_NAMES:
                if raw.startswith(f"{fname}_"):
                    grouped[fname] += float(sv_array[i])
                    break
        return grouped

    def get_input_schema(self) -> type[BaseModel]:
        """Return CardiologyInput Pydantic model for JSON Schema generation."""
        return CardiologyInput

    def predict(self, validated_input: BaseModel) -> PredictionResult:
        """Run heart disease prediction."""
        input_dict = validated_input.model_dump()

        # Build input DataFrame-like dict in feature order
        import pandas as pd
        input_df = pd.DataFrame([{
            "age": input_dict["age"],
            "sex": input_dict["sex"],
            "cp": input_dict["cp"],
            "trestbps": input_dict["trestbps"],
            "chol": input_dict["chol"],
            "fbs": input_dict["fbs"],
            "restecg": input_dict["restecg"],
            "thalach": input_dict["thalach"],
            "exang": input_dict["exang"],
            "oldpeak": input_dict["oldpeak"],
            "slope": input_dict["slope"],
            "ca": input_dict["ca"],
            "thal": input_dict["thal"],
        }])

        # Predict (apply optional out-of-fold Platt calibration when enabled in metadata)
        probabilities = self._model.predict_proba(input_df)[0]
        raw_prob_disease = float(probabilities[1])
        prob_disease = self._apply_optional_calibration(raw_prob_disease)
        prob_no_disease = 1.0 - prob_disease
        prediction_class = 1 if prob_disease >= 0.5 else 0
        probability_display = max(prob_no_disease, prob_disease)

        if prediction_class == 1:
            label = "Heart Disease Detected"
        else:
            label = "No Heart Disease Detected"

        # Generate pseudonymous case ID
        case_id = f"CARD-{uuid.uuid4().hex[:8].upper()}"

        threshold = self.get_flag_threshold()

        return PredictionResult(
            case_id=case_id,
            specialty="cardiology",
            model_version=self._metadata_raw.get("model_version", MODEL_VERSION),
            prediction_label=label,
            prediction_class=prediction_class,
            class_probabilities={
                "no_disease": round(prob_no_disease, 4),
                "disease": round(prob_disease, 4),
            },
            probability_display=round(probability_display, 4),
            low_confidence_flag=probability_display < threshold,
            flag_threshold=threshold,
            input_summary={
                FEATURE_DISPLAY_NAMES.get(k, k): v
                for k, v in input_dict.items()
            },
        )

    def explain(self, validated_input: BaseModel, prediction: PredictionResult) -> ExplanationResult:
        """Generate SHAP-based explanation for a prediction."""
        input_dict = validated_input.model_dump()

        import pandas as pd
        input_df = pd.DataFrame([{
            "age": input_dict["age"],
            "sex": input_dict["sex"],
            "cp": input_dict["cp"],
            "trestbps": input_dict["trestbps"],
            "chol": input_dict["chol"],
            "fbs": input_dict["fbs"],
            "restecg": input_dict["restecg"],
            "thalach": input_dict["thalach"],
            "exang": input_dict["exang"],
            "oldpeak": input_dict["oldpeak"],
            "slope": input_dict["slope"],
            "ca": input_dict["ca"],
            "thal": input_dict["thal"],
        }])

        # Transform input through preprocessor
        preprocessor = self._model.named_steps["preprocessor"]
        X_transformed = preprocessor.transform(input_df)

        # Get SHAP values
        shap_values = self._explainer.shap_values(X_transformed)

        # Extract 1D class-1 (disease) SHAP values for the single sample.
        # SHAP 0.45+ returns a 3D ndarray (n_samples, n_features, n_classes) for binary classifiers.
        if isinstance(shap_values, list):
            sv_array = np.asarray(shap_values[1])[0]
        else:
            sv_raw = np.asarray(shap_values)
            if sv_raw.ndim == 3:
                sv_array = sv_raw[0, :, 1]
            elif sv_raw.ndim == 2:
                sv_array = sv_raw[0]
            else:
                sv_array = sv_raw.flatten()

        # Build feature contributions summed additively back to the 13 original inputs
        grouped_shap = self._aggregate_shap_to_original_features(preprocessor, sv_array)
        contributions = []
        for fname in FEATURE_NAMES:
            shap_val = grouped_shap.get(fname, 0.0)
            contributions.append(FeatureContribution(
                feature=fname,
                display_name=FEATURE_DISPLAY_NAMES.get(fname, fname),
                value=round(shap_val, 4),
                direction="positive" if shap_val > 0 else "negative",
            ))

        # Sort by absolute SHAP value (most important first)
        contributions.sort(key=lambda c: abs(c.value), reverse=True)

        # Build human-readable explanation
        top_3 = contributions[:3]
        explanation_parts = []
        for c in top_3:
            direction_word = "increased" if c.direction == "positive" else "decreased"
            explanation_parts.append(
                f"{c.display_name} ({direction_word} risk, SHAP={c.value:+.3f})"
            )

        cal_note = (
            " SHAP values explain the underlying raw Random Forest prior to out-of-fold Platt calibration."
            if self._calibration_applied
            else ""
        )
        explanation_text = (
            f"The model's prediction was most influenced by: {', '.join(explanation_parts)}. "
            f"Positive SHAP values push toward 'Disease', negative values push toward 'No Disease'."
            f"{cal_note}"
        )

        return ExplanationResult(
            method="shap",
            feature_contributions=contributions,
            explanation_text=explanation_text,
        )

    def get_metadata(self) -> ModelMetadata:
        """Return model metadata."""
        m = self._metadata_raw
        return ModelMetadata(
            specialty=m["specialty"],
            model_version=m["model_version"],
            model_type=m["model_type"],
            training_date=m["training_date"],
            dataset_name=m["dataset_name"],
            dataset_source=m["dataset_source"],
            dataset_size=m["dataset_size"],
            class_distribution=m["class_distribution"],
            metrics=m["metrics"],
            supported_conditions=m["supported_conditions"],
            known_limitations=m["known_limitations"],
            xai_method=m["xai_method"],
            preprocessing_steps=m["preprocessing_steps"],
            artifact_hash=m["artifact_hash"],
            status=m.get("status", "candidate"),
        )

    def get_flag_threshold(self) -> float:
        """Return the low-confidence flag threshold."""
        return self._metadata_raw.get("flag_threshold", 0.65)


# Module-level constant for reference
MODEL_VERSION = "1.0.0"
