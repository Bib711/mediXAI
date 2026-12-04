"""Specialty module contract.

Every specialty (Cardiology, Neurology, Pulmonology, Osteology) must implement
the SpecialtyModule abstract base class. This is the foundation for extensibility.
"""
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, Field


class PredictionResult(BaseModel):
    """Standard result shape returned by every specialty module."""
    model_config = {"protected_namespaces": ()}
    case_id: str = Field(description="Pseudonymous case identifier")
    specialty: str = Field(description="Specialty name, e.g. 'cardiology'")
    model_version: str = Field(description="Model version, e.g. '1.0.0'")
    prediction_label: str = Field(description="Human-readable label, e.g. 'Heart Disease Detected'")
    prediction_class: int = Field(description="Numeric class, e.g. 1")
    class_probabilities: dict[str, float] = Field(description="Class name -> probability")
    probability_display: float = Field(description="Highest class probability. NOT calibrated confidence.")
    low_confidence_flag: bool = Field(description="True if probability_display < flag_threshold")
    flag_threshold: float = Field(description="The threshold used for low-confidence flagging")
    input_summary: dict[str, Any] = Field(description="Echo of the processed input for the record")
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class FeatureContribution(BaseModel):
    """A single feature's contribution to the prediction."""
    feature: str = Field(description="Raw feature name")
    display_name: str = Field(description="Human-readable feature name")
    value: float = Field(description="SHAP value or attribution score")
    direction: str = Field(description="'positive' or 'negative'")


class ExplanationResult(BaseModel):
    """Standard explanation shape."""
    method: str = Field(description="'shap', 'lime', or 'grad_cam'")
    feature_contributions: list[FeatureContribution] | None = Field(
        default=None, description="For tabular models"
    )
    summary_plot_base64: str | None = Field(default=None, description="Base64 global summary plot")
    force_plot_base64: str | None = Field(default=None, description="Base64 per-prediction force plot")
    heatmap_base64: str | None = Field(default=None, description="For image models: Grad-CAM overlay")
    explanation_text: str = Field(description="Human-readable explanation summary")
    disclaimers: list[str] = Field(default_factory=lambda: [
        "This explanation describes the model's behavior, not medical causation.",
        "This is experimental decision support — not a clinical diagnosis.",
    ])


class ModelMetadata(BaseModel):
    """Metadata about a model artifact."""
    model_config = {"protected_namespaces": ()}
    specialty: str
    model_version: str
    model_type: str  # e.g. "RandomForestClassifier"
    training_date: str
    dataset_name: str
    dataset_source: str
    dataset_size: int
    class_distribution: dict[str, int]
    metrics: dict[str, float]  # e.g. {"accuracy": 0.85, "precision": 0.83}
    supported_conditions: list[str]
    known_limitations: list[str]
    xai_method: str
    preprocessing_steps: list[str]
    artifact_hash: str  # SHA-256 of model file
    status: str = Field(default="candidate", description="'candidate' | 'approved' | 'deployed'")


class SpecialtyModule(ABC):
    """Contract that every specialty module must implement.
    
    Adding a new department means:
    1. Create a folder under app/specialties/<name>/
    2. Implement this interface
    3. Register in SpecialtyRegistry
    No changes to core routes or shared UI needed.
    """

    @abstractmethod
    def get_input_schema(self) -> type[BaseModel]:
        """Return the Pydantic model class for this specialty's input.
        Used to generate JSON Schema for frontend form rendering."""
        ...

    @abstractmethod
    def predict(self, validated_input: BaseModel) -> PredictionResult:
        """Run inference on validated input. Returns standard result."""
        ...

    @abstractmethod
    def explain(self, validated_input: BaseModel, prediction: PredictionResult) -> ExplanationResult:
        """Generate explanations for a given prediction."""
        ...

    @abstractmethod
    def get_metadata(self) -> ModelMetadata:
        """Return model metadata loaded from the artifact's metadata.json."""
        ...

    @abstractmethod
    def get_flag_threshold(self) -> float:
        """Return the low-confidence flag threshold for this specialty."""
        ...
