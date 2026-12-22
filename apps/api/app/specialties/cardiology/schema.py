"""Cardiology input schema — Pydantic model for heart disease prediction input.

This schema drives the frontend form via JSON Schema generation.
Constraints match the UCI Heart Disease Cleveland dataset encoding.
"""
from pydantic import BaseModel, Field, field_validator


class CardiologyInput(BaseModel):
    """Input features for heart disease prediction.

    Based on the UCI Heart Disease Cleveland dataset (13 clinical attributes).
    Field descriptions and constraints match the dataset documentation.
    """
    model_config = {
        "protected_namespaces": (),
        "json_schema_extra": {
            "title": "Coronary Angiographic Screening (Clinical Parameters)",
            "description": (
                "Enter patient clinical measurements to screen for >50% angiographic "
                "coronary narrowing risk (UCI Cleveland definition; pending cardiologist review)."
            ),
        },
    }

    age: float = Field(
        ge=1,
        le=120,
        title="Age",
        description="Patient age in years",
        json_schema_extra={"ui:group": "Demographics", "ui:unit": "years"},
    )
    sex: int = Field(
        ge=0,
        le=1,
        title="Sex",
        description="Biological sex (0 = Female, 1 = Male)",
        json_schema_extra={
            "ui:group": "Demographics",
            "ui:widget": "select",
            "ui:options": {"0": "Female", "1": "Male"},
        },
    )
    cp: int = Field(
        ge=1,
        le=4,
        title="Chest Pain Type",
        description="Chest pain classification (1 = Typical angina, 2 = Atypical angina, 3 = Non-anginal pain, 4 = Asymptomatic)",
        json_schema_extra={
            "ui:group": "Symptoms",
            "ui:widget": "select",
            "ui:options": {
                "1": "Typical Angina",
                "2": "Atypical Angina",
                "3": "Non-anginal Pain",
                "4": "Asymptomatic",
            },
        },
    )
    trestbps: float = Field(
        ge=50,
        le=300,
        title="Resting Blood Pressure",
        description="Resting blood pressure on admission",
        json_schema_extra={"ui:group": "Vitals", "ui:unit": "mm Hg"},
    )
    chol: float = Field(
        ge=50,
        le=700,
        title="Serum Cholesterol",
        description="Serum cholesterol concentration",
        json_schema_extra={"ui:group": "Lab Results", "ui:unit": "mg/dl"},
    )
    fbs: int = Field(
        ge=0,
        le=1,
        title="Fasting Blood Sugar > 120 mg/dl",
        description="Fasting blood sugar > 120 mg/dl (0 = No, 1 = Yes)",
        json_schema_extra={
            "ui:group": "Lab Results",
            "ui:widget": "select",
            "ui:options": {"0": "No (≤ 120 mg/dl)", "1": "Yes (> 120 mg/dl)"},
        },
    )
    restecg: int = Field(
        ge=0,
        le=2,
        title="Resting ECG Results",
        description="Resting electrocardiographic results (0 = Normal, 1 = ST-T abnormality, 2 = LV hypertrophy)",
        json_schema_extra={
            "ui:group": "ECG",
            "ui:widget": "select",
            "ui:options": {
                "0": "Normal",
                "1": "ST-T Wave Abnormality",
                "2": "Left Ventricular Hypertrophy",
            },
        },
    )
    thalach: float = Field(
        ge=50,
        le=250,
        title="Max Heart Rate Achieved",
        description="Maximum heart rate achieved during exercise testing",
        json_schema_extra={"ui:group": "Vitals", "ui:unit": "bpm"},
    )
    exang: int = Field(
        ge=0,
        le=1,
        title="Exercise Induced Angina",
        description="Exercise induced angina (0 = No, 1 = Yes)",
        json_schema_extra={
            "ui:group": "Symptoms",
            "ui:widget": "select",
            "ui:options": {"0": "No", "1": "Yes"},
        },
    )
    oldpeak: float = Field(
        ge=0.0,
        le=10.0,
        title="ST Depression (Oldpeak)",
        description="ST depression induced by exercise relative to rest",
        json_schema_extra={"ui:group": "ECG", "ui:unit": "mm"},
    )
    slope: int = Field(
        ge=1,
        le=3,
        title="Peak Exercise ST Slope",
        description="Slope of peak exercise ST segment (1 = Upsloping, 2 = Flat, 3 = Downsloping)",
        json_schema_extra={
            "ui:group": "ECG",
            "ui:widget": "select",
            "ui:options": {
                "1": "Upsloping",
                "2": "Flat",
                "3": "Downsloping",
            },
        },
    )
    ca: int = Field(
        ge=0,
        le=3,
        title="Major Vessels (Fluoroscopy)",
        description="Number of major vessels colored by fluoroscopy (0–3)",
        json_schema_extra={
            "ui:group": "Imaging",
            "ui:widget": "select",
            "ui:options": {
                "0": "0 vessels",
                "1": "1 vessel",
                "2": "2 vessels",
                "3": "3 vessels",
            },
        },
    )
    thal: int = Field(
        ge=3,
        le=7,
        title="Thallium Stress Perfusion (thal)",
        description=(
            "Myocardial perfusion defect status from thallium stress scintigraphy — "
            "not thalassemia blood disorder (3 = Normal, 6 = Fixed defect, 7 = Reversible defect; "
            "pending cardiologist review)."
        ),
        json_schema_extra={
            "ui:group": "Imaging",
            "ui:widget": "select",
            "ui:options": {
                "3": "Normal Perfusion",
                "6": "Fixed Defect",
                "7": "Reversible Defect",
            },
        },
    )

    @field_validator("thal")
    @classmethod
    def validate_thal_code(cls, v: int) -> int:
        if v not in (3, 6, 7):
            raise ValueError("thal must be 3 (Normal), 6 (Fixed Defect), or 7 (Reversible Defect).")
        return v
