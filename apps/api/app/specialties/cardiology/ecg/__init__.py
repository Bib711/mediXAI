"""Cardiology 12-lead ECG interpretation package.

Shared between offline Kaggle training scripts and local CPU FastAPI inference
so training and serving execute identical signal validation and preprocessing.
"""

from app.specialties.cardiology.ecg.preprocessing import (
    CANONICAL_LEADS,
    EcgPreprocessConfig,
    EcgQualityReport,
    normalize_lead_name,
    preprocess_ecg,
    reorder_leads,
    validate_ecg_signal,
)

__all__ = [
    "CANONICAL_LEADS",
    "EcgPreprocessConfig",
    "EcgQualityReport",
    "normalize_lead_name",
    "preprocess_ecg",
    "reorder_leads",
    "validate_ecg_signal",
]
