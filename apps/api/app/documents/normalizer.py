"""Clinical unit conversion, value normalization, and confidence helpers."""
import re
from typing import Literal

_SPACE_DECIMAL_RE = re.compile(r"(\d)\s*\.\s*(\d)")
_CHOLESTEROL_MMOL_FACTOR = 38.67
_GLUCOSE_MMOL_FACTOR = 18.018
FASTING_GLUCOSE_THRESHOLD_MG_DL = 120.0


def normalize_numeric_string(raw: str) -> str:
    """Normalize minor typography issues in extracted numeric literals."""
    cleaned = raw.strip().replace("\u2212", "-").replace(",", "")
    cleaned = _SPACE_DECIMAL_RE.sub(r"\1.\2", cleaned)
    return cleaned


def cholesterol_to_mg_dl(value: float, unit: str | None) -> tuple[float, str, str | None]:
    """Convert total cholesterol readings to mg/dL when reported in mmol/L."""
    unit_norm = (unit or "").strip().lower().replace(" ", "")
    if unit_norm in {"mmol/l", "mmol"}:
        converted = round(value * _CHOLESTEROL_MMOL_FACTOR, 1)
        return converted, "mg/dl", f"Converted from {value} mmol/L (x {_CHOLESTEROL_MMOL_FACTOR})"
    return round(value, 1), "mg/dl", None


def glucose_to_mg_dl(value: float, unit: str | None) -> tuple[float, str, str | None]:
    """Convert fasting blood glucose readings to mg/dL when reported in mmol/L."""
    unit_norm = (unit or "").strip().lower().replace(" ", "")
    if unit_norm in {"mmol/l", "mmol"}:
        converted = round(value * _GLUCOSE_MMOL_FACTOR, 1)
        return converted, "mg/dl", f"Converted from {value} mmol/L (x {_GLUCOSE_MMOL_FACTOR})"
    return round(value, 1), "mg/dl", None


def glucose_to_binary_fbs(value_mg_dl: float) -> tuple[int, str]:
    """Convert fasting glucose in mg/dL to Cardiology schema binary indicator (fbs)."""
    indicator = 1 if value_mg_dl > FASTING_GLUCOSE_THRESHOLD_MG_DL else 0
    rationale = (
        f"Derived from {value_mg_dl} mg/dL "
        f"({'>' if indicator == 1 else '<='} {int(FASTING_GLUCOSE_THRESHOLD_MG_DL)} mg/dL)"
    )
    return indicator, rationale


def oldpeak_mm_to_scalar(value: float, unit: str | None) -> tuple[float, str | None]:
    """Ensure ST depression (oldpeak) matches millimeters scale (handles occasional cm typo)."""
    unit_norm = (unit or "").strip().lower()
    if unit_norm == "cm":
        converted = round(value * 10.0, 2)
        return converted, f"Converted from {value} cm to mm"
    return round(value, 2), None


def compute_combined_confidence(
    pattern_confidence: float,
    page_method: Literal["digital_text", "ocr"],
    ocr_confidence: float | None,
) -> float:
    """Combine extraction pattern certainty with OCR recognition quality."""
    clamped_pattern = max(0.0, min(1.0, pattern_confidence))
    if page_method == "digital_text":
        return round(min(0.99, clamped_pattern), 2)

    ocr_factor = 0.80 if ocr_confidence is None else max(0.20, min(1.0, ocr_confidence))
    combined = (0.55 * clamped_pattern) + (0.45 * ocr_factor)
    return round(max(0.15, min(0.97, combined)), 2)
