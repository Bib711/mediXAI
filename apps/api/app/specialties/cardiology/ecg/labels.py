"""Display metadata and draft clinical wording for the approved cardio14 ECG label set.

All descriptive text below is DRAFT and PENDING CARDIOLOGIST REVIEW before any
clinical deployment.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class EcgLabelMeta:
    label_id: str
    display_name: str
    category: str  # superclass | rhythm | conduction | hypertrophy | ectopy
    description_draft: str


# Pending cardiologist review — aligned with PTB-XL v1.0.3 SCP statements.
CARDIO14_LABEL_META: dict[str, EcgLabelMeta] = {
    "NORM": EcgLabelMeta(
        "NORM",
        "Normal ECG",
        "superclass",
        "No diagnostic abnormality flagged by the PTB-XL superclass label (pending cardiologist review).",
    ),
    "MI": EcgLabelMeta(
        "MI",
        "Myocardial Infarction Pattern",
        "superclass",
        "Waveform pattern associated with PTB-XL MI diagnostic statements; not an acute troponin diagnosis (pending cardiologist review).",
    ),
    "STTC": EcgLabelMeta(
        "STTC",
        "ST/T-Wave Changes",
        "superclass",
        "Non-specific or ischemic-appearing ST-segment / T-wave changes (pending cardiologist review).",
    ),
    "CD": EcgLabelMeta(
        "CD",
        "Conduction Disturbance",
        "superclass",
        "Abnormal electrical conduction pattern (pending cardiologist review).",
    ),
    "HYP": EcgLabelMeta(
        "HYP",
        "Hypertrophy Pattern",
        "superclass",
        "Voltage/repolarization pattern suggestive of ventricular hypertrophy; lower model AUPRC — interpret cautiously (pending cardiologist review).",
    ),
    "AFIB": EcgLabelMeta(
        "AFIB",
        "Atrial Fibrillation",
        "rhythm",
        "Irregularly irregular rhythm without distinct P waves per PTB-XL annotation (pending cardiologist review).",
    ),
    "STACH": EcgLabelMeta(
        "STACH",
        "Sinus Tachycardia",
        "rhythm",
        "Fast sinus rhythm pattern per PTB-XL annotation (pending cardiologist review).",
    ),
    "SBRAD": EcgLabelMeta(
        "SBRAD",
        "Sinus Bradycardia",
        "rhythm",
        "Slow sinus rhythm pattern per PTB-XL annotation; lower test sensitivity — verify heart rate manually (pending cardiologist review).",
    ),
    "LAFB": EcgLabelMeta(
        "LAFB",
        "Left Anterior Fascicular Block",
        "conduction",
        "Left-axis fascicular conduction pattern per PTB-XL annotation (pending cardiologist review).",
    ),
    "1AVB": EcgLabelMeta(
        "1AVB",
        "First-Degree AV Block",
        "conduction",
        "Prolonged PR interval pattern per PTB-XL annotation; verify PR duration manually (pending cardiologist review).",
    ),
    "CRBBB": EcgLabelMeta(
        "CRBBB",
        "Complete Right Bundle Branch Block",
        "conduction",
        "Right bundle branch block pattern per PTB-XL annotation (pending cardiologist review).",
    ),
    "CLBBB": EcgLabelMeta(
        "CLBBB",
        "Complete Left Bundle Branch Block",
        "conduction",
        "Left bundle branch block pattern per PTB-XL annotation (pending cardiologist review).",
    ),
    "LVH": EcgLabelMeta(
        "LVH",
        "Left Ventricular Hypertrophy",
        "hypertrophy",
        "Left ventricular hypertrophy waveform pattern; lower test sensitivity — correlate clinically / with echo (pending cardiologist review).",
    ),
    "PVC": EcgLabelMeta(
        "PVC",
        "Premature Ventricular Contraction",
        "ectopy",
        "Ectopic ventricular beat pattern per PTB-XL annotation (pending cardiologist review).",
    ),
}

# Ischemia-related ECG findings mapped conservatively to the Cardiology reconciliation engine.
ISCHEMIA_ECG_LABELS: frozenset[str] = frozenset({"MI", "STTC"})


def get_label_meta(label_id: str) -> EcgLabelMeta:
    key = label_id.strip().upper()
    if key in CARDIO14_LABEL_META:
        return CARDIO14_LABEL_META[key]
    return EcgLabelMeta(
        key,
        key,
        "other",
        f"PTB-XL ECG label '{key}' (pending cardiologist review).",
    )
