"""Pure-function side-by-side evidence reconciliation engine for Cardiology (RF + 12-lead ECG).

SAFETY INVARIANTS (Build Brief v3 Section 4B):
- Strictly rule-based and versioned; NO machine-learned fusion.
- NEVER computes, returns, or implies a combined probability, risk score, gauge, or verdict.
- NEVER overwrites or auto-fills the clinician-entered `restecg` input field.
- All state descriptions are DRAFT wording marked 'pending cardiologist review'.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from app.specialties.cardiology.ecg.labels import ISCHEMIA_ECG_LABELS

RULE_VERSION = "0.1.0-pending-cardiologist-review"
WORDING_STATUS = "pending_cardiologist_review"
NO_COMBINED_SCORE_NOTICE = (
    "No combined probability, score, or unified diagnosis is produced. "
    "Both pathways remain independent decision-support signals for clinician review."
)

# Draft state messages — PENDING CARDIOLOGIST REVIEW
_STATE_META: dict[str, dict[str, str]] = {
    "A": {
        "title": "Concordant Elevated Signals",
        "severity": "high_attention",
        "message": (
            "Both the clinical parameter model and resting ECG ischemia labels crossed their respective "
            "thresholds. Correlate with symptoms, serial troponin/ECGs, and guideline workup "
            "(pending cardiologist review)."
        ),
    },
    "B": {
        "title": "Concordant Lower Signals",
        "severity": "routine",
        "message": (
            "Neither the clinical parameter model nor resting ECG ischemia labels crossed their respective "
            "thresholds. This does not rule out coronary disease or acute coronary syndrome "
            "(pending cardiologist review)."
        ),
    },
    "C": {
        "title": "Discordant: Clinical Elevated, ECG Ischemia Not Flagged",
        "severity": "review_required",
        "message": (
            "Clinical parameters crossed the angiographic-risk screening threshold, while resting ECG "
            "ischemia labels (MI/STTC) were not flagged. A reassuring resting ECG does not exclude "
            "obstructive CAD or intermittent ischemia (pending cardiologist review)."
        ),
    },
    "D": {
        "title": "Discordant: ECG Ischemia Flagged, Clinical Lower",
        "severity": "high_attention",
        "message": (
            "Resting ECG ischemia labels (MI/STTC) crossed their frozen Fold-9 thresholds while the "
            "clinical parameter model stayed below threshold. Prioritize manual review of the 12-lead "
            "tracing and acute clinical presentation (pending cardiologist review)."
        ),
    },
    "E": {
        "title": "Clinical Model Uncertain",
        "severity": "review_required",
        "message": (
            "The clinical parameter model fell inside its uncertain confidence band. "
            "ECG findings are displayed separately and are not used to resolve RF uncertainty "
            "(pending cardiologist review)."
        ),
    },
    "F": {
        "title": "Single Pathway Available",
        "severity": "info",
        "message": (
            "Only one Cardiology pathway was provided. Run the companion pathway to inspect "
            "side-by-side concordance and cross-checks (pending cardiologist review)."
        ),
    },
}


@dataclass(frozen=True)
class RfEvidence:
    """Normalized summary extracted from a Cardiology clinical-parameter Assessment."""

    assessment_id: str | None
    prediction_class: int  # 0 or 1
    probability_disease: float
    probability_display: float
    low_confidence_flag: bool
    flag_threshold: float
    restecg: int | None
    created_at: datetime | None
    model_version: str | None = None


@dataclass(frozen=True)
class EcgEvidence:
    """Normalized summary extracted from a Cardiology 12-lead ECG Assessment."""

    assessment_id: str | None
    flagged_labels: tuple[str, ...]
    scores: dict[str, float]
    thresholds: dict[str, float]
    acquired_at: datetime | None
    created_at: datetime | None
    model_version: str | None = None


def parse_iso_datetime(value: str | datetime | None) -> datetime | None:
    """Parse ISO-8601 string or datetime into UTC-aware datetime (returns None if invalid)."""
    if value is None:
        return None
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    text = str(value).strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def _classify_rf_status(rf: RfEvidence | None) -> str | None:
    if rf is None:
        return None
    if rf.low_confidence_flag:
        return "uncertain"
    return "elevated" if int(rf.prediction_class) == 1 else "lower"


def _classify_ecg_ischemia(ecg: EcgEvidence | None) -> tuple[str | None, list[str], list[str]]:
    if ecg is None:
        return None, [], []
    flagged_norm = [lbl.strip().upper() for lbl in ecg.flagged_labels]
    ischemia_hits = sorted(lbl for lbl in flagged_norm if lbl in ISCHEMIA_ECG_LABELS)
    other_hits = sorted(
        lbl for lbl in flagged_norm if lbl not in ISCHEMIA_ECG_LABELS and lbl != "NORM"
    )
    status = "ischemia_flagged" if ischemia_hits else "no_ischemia_flagged"
    return status, ischemia_hits, other_hits


def _build_restecg_warnings(rf: RfEvidence | None, ecg: EcgEvidence | None) -> list[dict[str, str]]:
    """Cross-check clinician-entered `restecg` against ECG flags — NEVER auto-overwrite."""
    if rf is None or ecg is None or rf.restecg is None:
        return []

    flagged = {lbl.strip().upper() for lbl in ecg.flagged_labels}
    abnormal_flagged = sorted(lbl for lbl in flagged if lbl != "NORM")
    warnings: list[dict[str, str]] = []

    if rf.restecg == 0 and abnormal_flagged:
        warnings.append(
            {
                "code": "restecg_normal_vs_ecg_flagged",
                "severity": "warning",
                "message": (
                    f"Clinician-entered restecg is 0 (Normal), whereas the ECG model flagged: "
                    f"{', '.join(abnormal_flagged)}. Verify entered restecg manually — "
                    "values are never overwritten automatically (pending cardiologist review)."
                ),
            }
        )
    elif rf.restecg == 1 and "STTC" not in flagged:
        warnings.append(
            {
                "code": "restecg_sttc_vs_ecg_unflagged",
                "severity": "warning",
                "message": (
                    "Clinician-entered restecg is 1 (ST-T wave abnormality), whereas the ECG model "
                    "did not flag STTC above its frozen Fold-9 threshold. Review the ECG strip manually "
                    "(pending cardiologist review)."
                ),
            }
        )
    elif rf.restecg == 2 and not ({"HYP", "LVH"} & flagged):
        warnings.append(
            {
                "code": "restecg_lvh_vs_ecg_unflagged",
                "severity": "warning",
                "message": (
                    "Clinician-entered restecg is 2 (Left Ventricular Hypertrophy), whereas the ECG "
                    "model did not flag HYP or LVH above threshold (note: Fold-10 LVH sensitivity is modest). "
                    "Verify manually (pending cardiologist review)."
                ),
            }
        )
    return warnings


def reconcile_cardiology_evidence(
    *,
    rf: RfEvidence | None,
    ecg: EcgEvidence | None,
    window_hours: int = 24,
) -> dict[str, Any]:
    """Compute side-by-side rule-based Cardiology reconciliation without emitting any merged score."""
    if rf is None and ecg is None:
        raise ValueError("Provide at least one Cardiology pathway (clinical parameters RF or 12-lead ECG).")

    rf_status = _classify_rf_status(rf)
    ecg_status, ischemia_hits, other_hits = _classify_ecg_ischemia(ecg)

    # State machine A-F
    if rf is None or ecg is None:
        state = "F"
    elif rf_status == "uncertain":
        state = "E"
    elif rf_status == "elevated" and ecg_status == "ischemia_flagged":
        state = "A"
    elif rf_status == "lower" and ecg_status == "no_ischemia_flagged":
        state = "B"
    elif rf_status == "elevated" and ecg_status == "no_ischemia_flagged":
        state = "C"
    else:
        state = "D"

    meta = _STATE_META[state]
    warnings: list[dict[str, str]] = []

    # restecg cross-check (never auto-fill or overwrite)
    warnings.extend(_build_restecg_warnings(rf, ecg))

    # Temporal gap check
    temporal_gap_hours: float | None = None
    temporal_gap_warning = False
    if rf is not None and ecg is not None:
        rf_time = parse_iso_datetime(rf.created_at)
        ecg_time = parse_iso_datetime(ecg.acquired_at) or parse_iso_datetime(ecg.created_at)
        if rf_time is not None and ecg_time is not None:
            temporal_gap_hours = round(abs((rf_time - ecg_time).total_seconds()) / 3600.0, 2)
            if temporal_gap_hours > float(window_hours):
                temporal_gap_warning = True
                warnings.append(
                    {
                        "code": "temporal_gap_exceeded",
                        "severity": "warning",
                        "message": (
                            f"Clinical parameters and ECG timestamps are {temporal_gap_hours:.1f} hours apart "
                            f"(configured window: {window_hours}h). Clinical status may have changed "
                            "(pending cardiologist review)."
                        ),
                    }
                )

    # Surface non-ischemic ECG findings explicitly so rhythm/conduction/hypertrophy are never lost
    if other_hits:
        warnings.append(
            {
                "code": "non_ischemic_ecg_findings_present",
                "severity": "info",
                "message": (
                    f"Additional non-ischemic ECG findings flagged separately: {', '.join(other_hits)}. "
                    "These do not alter the ischemia concordance state (pending cardiologist review)."
                ),
            }
        )

    rf_summary = (
        {
            "assessment_id": rf.assessment_id,
            "status": rf_status,
            "prediction_class": int(rf.prediction_class),
            "probability_disease": round(float(rf.probability_disease), 4),
            "probability_display": round(float(rf.probability_display), 4),
            "low_confidence_flag": bool(rf.low_confidence_flag),
            "flag_threshold": round(float(rf.flag_threshold), 4),
            "restecg": rf.restecg,
            "model_version": rf.model_version,
            "recorded_at": parse_iso_datetime(rf.created_at).isoformat() if parse_iso_datetime(rf.created_at) else None,
        }
        if rf is not None
        else None
    )

    ecg_summary = (
        {
            "assessment_id": ecg.assessment_id,
            "ischemia_status": ecg_status,
            "ischemia_flagged_labels": ischemia_hits,
            "other_flagged_labels": other_hits,
            "norm_flagged": "NORM" in {lbl.strip().upper() for lbl in ecg.flagged_labels},
            "all_flagged_labels": sorted({lbl.strip().upper() for lbl in ecg.flagged_labels}),
            "model_version": ecg.model_version,
            "acquired_at": (
                (parse_iso_datetime(ecg.acquired_at) or parse_iso_datetime(ecg.created_at)).isoformat()
                if (parse_iso_datetime(ecg.acquired_at) or parse_iso_datetime(ecg.created_at))
                else None
            ),
        }
        if ecg is not None
        else None
    )

    return {
        "rule_version": RULE_VERSION,
        "wording_status": WORDING_STATUS,
        "state": state,
        "title": meta["title"],
        "severity": meta["severity"],
        "message": meta["message"],
        "no_combined_score_notice": NO_COMBINED_SCORE_NOTICE,
        "rf_pathway": rf_summary,
        "ecg_pathway": ecg_summary,
        "temporal_window_hours": window_hours,
        "temporal_gap_hours": temporal_gap_hours,
        "temporal_gap_warning": temporal_gap_warning,
        "warnings": warnings,
    }
