"""Cardiology-specific document classification, parameter extraction, and schema mapping."""
from dataclasses import dataclass
import re
from typing import Any, Callable

from pydantic import ValidationError

from app.documents.contracts import (
    AdditionalFinding,
    DocumentTypeDescriptor,
    ExtractedField,
    FieldDefinitionDescriptor,
    ProcessedDocument,
    RawDocumentContent,
    SpecialtyDocumentExtractor,
    SpecialtyDocumentProfile,
    ValidationStatus,
)
from app.documents.normalizer import (
    cholesterol_to_mg_dl,
    compute_combined_confidence,
    glucose_to_binary_fbs,
    glucose_to_mg_dl,
    normalize_numeric_string,
    oldpeak_mm_to_scalar,
)
from app.documents.validator import SUPPORTED_MIME_TYPES
from app.specialties.cardiology.module import FEATURE_DISPLAY_NAMES
from app.specialties.cardiology.schema import CardiologyInput

# Internal-only reference baseline used strictly to invoke Pydantic validators on single fields.
# Never returned to callers or substituted for missing patient values.
_VALIDATION_PROBE_BASELINE: dict[str, Any] = {
    "age": 50.0,
    "sex": 1,
    "cp": 1,
    "trestbps": 120.0,
    "chol": 200.0,
    "fbs": 0,
    "restecg": 0,
    "thalach": 150.0,
    "exang": 0,
    "oldpeak": 0.0,
    "slope": 1,
    "ca": 0,
    "thal": 3,
}

_FIELD_UNITS: dict[str, str | None] = {
    "age": "years",
    "sex": None,
    "cp": None,
    "trestbps": "mm Hg",
    "chol": "mg/dl",
    "fbs": "mg/dl > 120",
    "restecg": None,
    "thalach": "bpm",
    "exang": None,
    "oldpeak": "mm",
    "slope": None,
    "ca": "vessels",
    "thal": None,
}

_CATEGORY_LABELS: dict[str, str] = {
    "ecg_report": "ECG / Stress Test Report",
    "lipid_profile": "Lipid Profile / Cholesterol Panel",
    "blood_investigation": "Blood / Metabolic Investigation",
    "cardiac_clinical_summary": "Cardiology Clinical Summary",
    "unsupported_document": "Unsupported / Non-Cardiology Document",
    "unknown": "Unreadable / Empty Document",
}

_CATEGORY_KEYWORDS: dict[str, tuple[str, ...]] = {
    "ecg_report": (
        "electrocardiogram",
        "12-lead",
        "12 lead",
        "ecg",
        "ekg",
        "sinus rhythm",
        "qtc",
        "qrs",
        "pr interval",
        "st depression",
        "st-t",
        "oldpeak",
        "treadmill",
        "exercise stress",
        "bruce protocol",
        "upsloping",
        "downsloping",
        "ventricular rate",
        "max heart rate",
        "maximum heart rate",
    ),
    "lipid_profile": (
        "lipid profile",
        "lipid panel",
        "total cholesterol",
        "serum cholesterol",
        "hdl",
        "ldl",
        "triglycerides",
        "vldl",
        "dyslipidemia",
        "tc/hdl",
    ),
    "blood_investigation": (
        "blood investigation",
        "hematology",
        "metabolic panel",
        "fasting blood sugar",
        "fasting glucose",
        "hba1c",
        "troponin",
        "nt-probnp",
        "bnp",
        "ck-mb",
        "fbs",
    ),
    "cardiac_clinical_summary": (
        "cardiology",
        "coronary",
        "angina",
        "angiography",
        "angiogram",
        "fluoroscopy",
        "thallium",
        "ejection fraction",
        "lvef",
        "hypertension",
        "chest pain",
        "resting blood pressure",
        "echocardiogram",
    ),
}

_DATE_RE = re.compile(
    r"(?:Report\s*Date|Date\s*of\s*(?:Report|Test|Study)|Collection\s*Date|Reported\s*On)\s*[:\-]?\s*"
    r"(\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}[-/]\d{1,2}[-/]\d{2,4}|[A-Za-z]{3,9}\s+\d{1,2},?\s+\d{4})",
    re.IGNORECASE,
)

_PATIENT_NAME_RE = re.compile(
    r"Patient\s*Name\s*[:\-]\s*([^\r\n|]{2,80}?)(?=\s*(?:\||Patient\s*ID|MRN|Age|Sex|Gender|DOB|Date|\r|\n|$))",
    re.IGNORECASE,
)

_PATIENT_ID_RE = re.compile(
    r"(?:Patient\s*ID|MRN(?:\s*/\s*Patient\s*ID)?|Hospital\s*ID)\s*[:\-]\s*([A-Za-z0-9][A-Za-z0-9._/-]{2,32})",
    re.IGNORECASE,
)

_DOB_RE = re.compile(
    r"(?:Date\s*of\s*Birth|\bDOB\b)\s*[:\-]?\s*(\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}[-/]\d{1,2}[-/]\d{2,4})",
    re.IGNORECASE,
)

_AGE_RE = re.compile(
    r"\b(?:Patient\s*)?Age\b(?:\s*/\s*Sex)?\s*[:\-]?\s*(\d{1,3}(?:\.\d+)?)\s*(?:yrs?|years?|y\b)?",
    re.IGNORECASE,
)
_AGE_INLINE_RE = re.compile(r"\b(\d{1,3})[- ]*(?:year|yr)[- ]*old\b", re.IGNORECASE)

_SEX_RE = re.compile(
    r"\b(?:Sex|Gender|Age\s*/\s*Sex)\b\s*[:\-]?\s*(?:\d{1,3}\s*/\s*)?(Male|Female|M\b|F\b)",
    re.IGNORECASE,
)

_CP_RE = re.compile(
    r"\b(?:Chest\s*Pain(?:\s*Type)?|Pain\s*Type|CP(?:\s*Type)?)\b\s*[:\-]?\s*"
    r"(Typical\s+Angina|Atypical\s+Angina|Non[- ]?anginal(?:\s+Pain)?|Asymptomatic|[1-4])\b",
    re.IGNORECASE,
)

_BP_RE = re.compile(
    r"\b(?:Resting\s*(?:Blood\s*Pressure|Systolic\s*BP|BP)|Systolic\s*(?:Blood\s*Pressure|BP)|"
    r"Trestbps|Blood\s*Pressure|BP)\b\s*[:\-]?\s*"
    r"(\d{2,3}(?:[.,]\d+)?)(?:\s*/\s*(\d{2,3}))?\s*(mm\s*Hg|mmHg)?",
    re.IGNORECASE,
)

_CHOL_RE = re.compile(
    r"(?<!LDL\s)(?<!HDL\s)(?<!Non-HDL\s)(?<!VLDL\s)"
    r"\b(?:Total\s*Cholesterol|Serum\s*Cholesterol|Cholesterol(?:,\s*Total)?|Cholesterol|Chol)\b\s*[:\-]?\s*"
    r"(\d{1,3}(?:[.,]\d+)?)\s*(mmol/[lL]|mg/d[lL]|mg%)?",
    re.IGNORECASE,
)

_FBS_NUMERIC_RE = re.compile(
    r"\b(?:Fasting\s*(?:Blood\s*)?(?:Sugar|Glucose)|Blood\s*Sugar\s*\(Fasting\)|"
    r"Blood\s*Glucose\s*\(Fasting\)|FPG|FBS)\b\s*[:\-]?\s*"
    r"(\d{1,3}(?:[.,]\d+)?)\s*(mmol/[lL]|mg/d[lL])",
    re.IGNORECASE,
)

_FBS_TEXT_RE = re.compile(
    r"\b(?:Fasting\s*(?:Blood\s*)?(?:Sugar|Glucose)(?:\s*>\s*120(?:\s*mg/d[lL])?)?|FBS)\b\s*[:\-]?\s*"
    r"(Yes|No|Positive|Negative|Elevated|High|Normal|[01])\b",
    re.IGNORECASE,
)

_RESTECG_RE = re.compile(
    r"\b(?:Resting\s*(?:ECG|EKG)(?:\s*Results?)?|ECG\s*(?:Result|Impression|Finding|Interpretation)|"
    r"Restecg)\b\s*[:\-]?\s*"
    r"(Left\s+Ventricular\s+Hypertrophy|\bLVH\b|ST[-\s]?T(?:\s*Wave)?\s*Abnormality|"
    r"T[-\s]?Wave\s*Inversion|Normal(?:\s*Sinus\s*Rhythm)?|[0-2])\b",
    re.IGNORECASE,
)

_MAX_HR_RE = re.compile(
    r"\b(?:Max(?:imum)?\s*Heart\s*Rate(?:\s*Achieved)?|Peak\s*Heart\s*Rate|"
    r"Target\s*HR\s*Achieved|Thalach)\b\s*[:\-]?\s*"
    r"(\d{2,3}(?:\.\d+)?)\s*(bpm|beats/min|/min)?",
    re.IGNORECASE,
)

_GENERAL_HR_RE = re.compile(
    r"(?<!Max\s)(?<!Maximum\s)(?<!Peak\s)(?<!Resting\s)"
    r"\b(?:Ventricular\s*Rate|Heart\s*Rate|HR)\b\s*[:\-]?\s*"
    r"(\d{2,3}(?:\.\d+)?)\s*(bpm|beats/min|/min)?",
    re.IGNORECASE,
)

_RESTING_HR_RE = re.compile(
    r"\bResting\s*(?:Heart\s*Rate|HR)\b\s*[:\-]?\s*(\d{2,3})\s*(bpm|beats/min|/min)?",
    re.IGNORECASE,
)

_EXANG_RE = re.compile(
    r"\b(?:Exercise[- ]?Induced\s*Angina|Exang)\b\s*[:\-]?\s*"
    r"(Yes|No|Positive|Negative|Present|Absent|True|False|[01])\b",
    re.IGNORECASE,
)

_OLDPEAK_RE = re.compile(
    r"\b(?:ST\s*Depression(?:\s*induced\s*by\s*exercise)?|Oldpeak)\b\s*[:\-]?\s*"
    r"(\d{1,2}(?:[.,]\d+)?)\s*(mm|cm)?",
    re.IGNORECASE,
)

_SLOPE_RE = re.compile(
    r"\b(?:(?:Peak\s*Exercise\s*)?ST\s*(?:Segment\s*)?Slope|Slope)\b\s*[:\-]?\s*"
    r"(Upsloping|Up[-\s]?sloping|Flat|Horizontal|Downsloping|Down[-\s]?sloping|[1-3])\b",
    re.IGNORECASE,
)

_CA_RE = re.compile(
    r"\b(?:Major\s*Vessels(?:\s*colored\s*by\s*fluoroscopy)?|Number\s*of\s*Major\s*Vessels|"
    r"Fluoroscopy\s*Vessels|CA(?:\s*\(vessels\))?)\b\s*[:\-]?\s*(\d{1,2})\b",
    re.IGNORECASE,
)

_THAL_RE = re.compile(
    r"\b(?:Thallium(?:\s*(?:Stress\s*)?(?:Test|Scan|Perfusion|Result))?|"
    r"Thal(?:assemia)?(?:\s*(?:Defect|Scan|Test|Result))?)\b\s*[:\-]?\s*"
    r"(Reversible\s*Defect|Fixed\s*Defect|Normal(?:\s*perfusion)?|[0-9])\b",
    re.IGNORECASE,
)

# Extra non-model cardiology lab/ECG metrics shown to clinician cleanly
_EXTRA_PATTERNS: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "LDL Cholesterol",
        re.compile(
            r"LDL(?:\s*Cholesterol)?\s*[:\-]?\s*(\d{1,3}(?:[.,]\d+)?)\s*(mmol/[lL]|mg/d[lL])?",
            re.IGNORECASE,
        ),
        "measurement",
    ),
    (
        "HDL Cholesterol",
        re.compile(
            r"HDL(?:\s*Cholesterol)?\s*[:\-]?\s*(\d{1,3}(?:[.,]\d+)?)\s*(mmol/[lL]|mg/d[lL])?",
            re.IGNORECASE,
        ),
        "measurement",
    ),
    (
        "Triglycerides",
        re.compile(
            r"Triglycerides\s*[:\-]?\s*(\d{1,4}(?:[.,]\d+)?)\s*(mmol/[lL]|mg/d[lL])?",
            re.IGNORECASE,
        ),
        "measurement",
    ),
    (
        "HbA1c",
        re.compile(r"HbA1c\s*[:\-]?\s*(\d{1,2}(?:[.,]\d+)?)\s*(%)?", re.IGNORECASE),
        "measurement",
    ),
    (
        "PR Interval",
        re.compile(r"PR\s*Interval\s*[:\-]?\s*(\d{2,3})\s*(ms)?", re.IGNORECASE),
        "measurement",
    ),
    (
        "QRS Duration",
        re.compile(r"QRS(?:\s*Duration)?\s*[:\-]?\s*(\d{2,3})\s*(ms)?", re.IGNORECASE),
        "measurement",
    ),
    (
        "QTc Interval",
        re.compile(r"QTc(?:\s*Interval)?\s*[:\-]?\s*(\d{3})\s*(ms)?", re.IGNORECASE),
        "measurement",
    ),
    (
        "LVEF",
        re.compile(
            r"(?:LVEF|Ejection\s*Fraction)\s*[:\-]?\s*(\d{2})\s*(%)?",
            re.IGNORECASE,
        ),
        "measurement",
    ),
    (
        "Troponin",
        re.compile(
            r"(?:hs-?)?Troponin(?:\s*[IT])?\s*[:\-]?\s*(<\s*\d+(?:[.,]\d+)?|\d+(?:[.,]\d+)?)\s*(ng/[mL]|pg/mL)?",
            re.IGNORECASE,
        ),
        "measurement",
    ),
)

_YES_TOKENS = {"yes", "positive", "present", "true", "elevated", "high", "1"}
_NO_TOKENS = {"no", "negative", "absent", "false", "normal", "0"}


@dataclass(slots=True)
class _ParsedCandidate:
    field_name: str
    raw_text: str
    extracted_value: float | int | str
    original_unit: str | None
    normalized_value: float | int | str
    normalized_unit: str | None
    pattern_confidence: float
    validation_note: str | None = None
    force_warning: bool = False


class CardiologyDocumentExtractor(SpecialtyDocumentExtractor):
    """Document classifier, extractor, and normalizer for MediXAI Cardiology."""

    @property
    def specialty(self) -> str:
        return "cardiology"

    def get_profile(self) -> SpecialtyDocumentProfile:
        return SpecialtyDocumentProfile(
            specialty=self.specialty,
            version="1.0.0",
            supported_mime_types=list(SUPPORTED_MIME_TYPES),
            supported_categories=[
                DocumentTypeDescriptor(
                    category_id="ecg_report",
                    label=_CATEGORY_LABELS["ecg_report"],
                    description="Resting 12-lead ECG, exercise stress ECG, rhythm, ST slope, and HR metrics.",
                ),
                DocumentTypeDescriptor(
                    category_id="lipid_profile",
                    label=_CATEGORY_LABELS["lipid_profile"],
                    description="Total cholesterol (mg/dL or mmol/L) alongside HDL/LDL/Triglyceride context.",
                ),
                DocumentTypeDescriptor(
                    category_id="blood_investigation",
                    label=_CATEGORY_LABELS["blood_investigation"],
                    description="Fasting glucose/FBS, HbA1c, and cardiac biomarker reports.",
                ),
                DocumentTypeDescriptor(
                    category_id="cardiac_clinical_summary",
                    label=_CATEGORY_LABELS["cardiac_clinical_summary"],
                    description="Cardiology consultation summaries, BP vitals, fluoroscopy CA, and thallium reports.",
                ),
            ],
            extractable_fields=[
                FieldDefinitionDescriptor(
                    field_name=field_name,
                    display_name=FEATURE_DISPLAY_NAMES.get(field_name, field_name),
                    unit=_FIELD_UNITS.get(field_name),
                    expected_type=str(info.annotation.__name__) if hasattr(info.annotation, "__name__") else "number",
                    description=info.description or field_name,
                )
                for field_name, info in CardiologyInput.model_fields.items()
            ],
        )

    def get_field_display_name(self, field_name: str) -> str:
        return FEATURE_DISPLAY_NAMES.get(field_name, field_name)

    def validate_mapped_value(
        self,
        field_name: str,
        value: Any,
    ) -> tuple[ValidationStatus, str | None]:
        """Validate normalized field value against the authoritative CardiologyInput schema."""
        if field_name not in CardiologyInput.model_fields:
            return "unmapped", f"'{field_name}' is not an authoritative CardiologyInput feature."

        probe = dict(_VALIDATION_PROBE_BASELINE)
        probe[field_name] = value
        try:
            CardiologyInput.model_validate(probe)
            return "valid", None
        except ValidationError as exc:
            first_msg = exc.errors()[0].get("msg", "Outside allowed clinical schema bounds.")
            return "out_of_range", str(first_msg)

    def classify_and_extract(
        self,
        raw_doc: RawDocumentContent,
        document_id: str,
    ) -> ProcessedDocument:
        combined_text = "\n".join(page.text for page in raw_doc.pages if page.text).strip()
        warnings = list(raw_doc.warnings)

        if not combined_text:
            return ProcessedDocument(
                document_id=document_id,
                filename=raw_doc.filename,
                mime_type=raw_doc.mime_type,
                size_bytes=raw_doc.size_bytes,
                page_count=raw_doc.page_count,
                status="no_extractable_text",
                document_category="unknown",
                category_label=_CATEGORY_LABELS["unknown"],
                classification_confidence=0.0,
                is_relevant_to_specialty=False,
                extraction_method=raw_doc.extraction_method,
                warnings=warnings or ["No readable text could be extracted from this file."],
            )

        report_date = _extract_report_date(combined_text)
        extracted_fields: list[ExtractedField] = []
        additional_findings: list[AdditionalFinding] = []
        field_seq: dict[str, int] = {}

        if report_date:
            additional_findings.append(
                AdditionalFinding(
                    name="Report Date",
                    value=report_date,
                    unit=None,
                    source_document_id=document_id,
                    source_filename=raw_doc.filename,
                    page=1,
                    confidence=0.92,
                    category="metadata",
                )
            )

        for meta_label, meta_val in _extract_patient_metadata(combined_text):
            additional_findings.append(
                AdditionalFinding(
                    name=meta_label,
                    value=meta_val,
                    unit=None,
                    source_document_id=document_id,
                    source_filename=raw_doc.filename,
                    page=1,
                    confidence=0.92,
                    category="metadata",
                )
            )

        for page_result in raw_doc.pages:
            if not page_result.text.strip():
                continue
            candidates, page_extras = self._extract_page(
                text=page_result.text,
                document_id=document_id,
                filename=raw_doc.filename,
                page=page_result.page,
                ocr_confidence=page_result.mean_ocr_confidence,
            )
            additional_findings.extend(page_extras)

            for cand in candidates:
                seq = field_seq.get(cand.field_name, 0) + 1
                field_seq[cand.field_name] = seq

                val_status, val_msg = self.validate_mapped_value(
                    cand.field_name, cand.normalized_value
                )
                if val_status == "valid" and cand.force_warning:
                    val_status = "warning"

                message = cand.validation_note or val_msg
                if cand.validation_note and val_msg and val_msg not in cand.validation_note:
                    message = f"{cand.validation_note}; {val_msg}"

                confidence = compute_combined_confidence(
                    cand.pattern_confidence,
                    page_result.method,
                    page_result.mean_ocr_confidence,
                )

                extracted_fields.append(
                    ExtractedField(
                        field_id=f"{document_id}:{cand.field_name}:{seq}",
                        field_name=cand.field_name,
                        display_name=self.get_field_display_name(cand.field_name),
                        raw_text=cand.raw_text,
                        extracted_value=cand.extracted_value,
                        original_unit=cand.original_unit,
                        normalized_value=cand.normalized_value,
                        normalized_unit=cand.normalized_unit,
                        source_document_id=document_id,
                        source_filename=raw_doc.filename,
                        page=page_result.page,
                        extraction_method=page_result.method,
                        confidence=confidence,
                        validation_status=val_status,
                        validation_message=message,
                    )
                )

        # Prefer explicit peak/maximum HR across pages of the same document over resting HR fallbacks
        if any(f.field_name == "thalach" and f.validation_status == "valid" for f in extracted_fields):
            retained: list[ExtractedField] = []
            for f in extracted_fields:
                if f.field_name == "thalach" and f.validation_status == "warning":
                    additional_findings.append(
                        AdditionalFinding(
                            name="Resting Heart Rate",
                            value=str(f.extracted_value),
                            unit=f.original_unit or "bpm",
                            source_document_id=document_id,
                            source_filename=raw_doc.filename,
                            page=f.page,
                            confidence=f.confidence,
                            category="measurement",
                        )
                    )
                else:
                    retained.append(f)
            extracted_fields = retained

        # Deduplicate repeated additional findings across multi-page headers/notes
        dedup_extras: dict[tuple[str, str], AdditionalFinding] = {}
        for extra in additional_findings:
            key = (extra.name, f"{extra.value}|{extra.unit or ''}")
            if key not in dedup_extras:
                dedup_extras[key] = extra
        additional_findings = list(dedup_extras.values())

        doc_category, cls_conf, is_relevant = _classify_cardiology_document(
            combined_text, extracted_fields, additional_findings
        )

        if not is_relevant:
            warnings.append(
                "Document content does not match supported Cardiology reports "
                "(ECG, Lipid Profile, Blood Investigation, or Cardiac Summary)."
            )
            return ProcessedDocument(
                document_id=document_id,
                filename=raw_doc.filename,
                mime_type=raw_doc.mime_type,
                size_bytes=raw_doc.size_bytes,
                page_count=raw_doc.page_count,
                status="unsupported_content",
                document_category="unsupported_document",
                category_label=_CATEGORY_LABELS["unsupported_document"],
                classification_confidence=cls_conf,
                is_relevant_to_specialty=False,
                extraction_method=raw_doc.extraction_method,
                report_date=report_date,
                warnings=warnings,
                extracted_fields=[],
                additional_findings=[],
            )

        if not extracted_fields:
            warnings.append(
                "Recognized as a Cardiology report, but no direct Cardiology model parameters were matched."
            )

        return ProcessedDocument(
            document_id=document_id,
            filename=raw_doc.filename,
            mime_type=raw_doc.mime_type,
            size_bytes=raw_doc.size_bytes,
            page_count=raw_doc.page_count,
            status="processed",
            document_category=doc_category,
            category_label=_CATEGORY_LABELS[doc_category],
            classification_confidence=cls_conf,
            is_relevant_to_specialty=True,
            extraction_method=raw_doc.extraction_method,
            report_date=report_date,
            warnings=warnings,
            extracted_fields=extracted_fields,
            additional_findings=additional_findings,
        )

    def _extract_page(
        self,
        text: str,
        document_id: str,
        filename: str,
        page: int,
        ocr_confidence: float | None,
    ) -> tuple[list[_ParsedCandidate], list[AdditionalFinding]]:
        candidates: list[_ParsedCandidate] = []
        extras: list[AdditionalFinding] = []
        extra_conf = round(max(0.5, ocr_confidence or 0.92), 2)

        _collect_all_matches(_AGE_RE, text, lambda m: _parse_age(m, candidates))
        if not any(c.field_name == "age" for c in candidates):
            _collect_all_matches(_AGE_INLINE_RE, text, lambda m: _parse_age(m, candidates, 0.85))

        _collect_all_matches(_SEX_RE, text, lambda m: _parse_sex(m, candidates))
        _collect_all_matches(_CP_RE, text, lambda m: _parse_cp(m, candidates))
        _collect_all_matches(_BP_RE, text, lambda m: _parse_bp(m, candidates, extras, document_id, filename, page, extra_conf))
        _collect_all_matches(_CHOL_RE, text, lambda m: _parse_chol(m, candidates))

        fbs_matched_positions: set[int] = set()
        for m in _FBS_NUMERIC_RE.finditer(text):
            fbs_matched_positions.add(m.start())
            _parse_fbs_numeric(m, candidates)
        for m in _FBS_TEXT_RE.finditer(text):
            if any(abs(m.start() - pos) < 8 for pos in fbs_matched_positions):
                continue
            _parse_fbs_text(m, candidates)

        _collect_all_matches(_RESTECG_RE, text, lambda m: _parse_restecg(m, candidates))

        has_max_hr = False
        for m in _MAX_HR_RE.finditer(text):
            has_max_hr = True
            _parse_hr(m, candidates, is_explicit_max=True)

        if has_max_hr:
            for m in _RESTING_HR_RE.finditer(text):
                extras.append(
                    AdditionalFinding(
                        name="Resting Heart Rate",
                        value=m.group(1),
                        unit=m.group(2) or "bpm",
                        source_document_id=document_id,
                        source_filename=filename,
                        page=page,
                        confidence=extra_conf,
                        category="measurement",
                    )
                )
        else:
            for m in _GENERAL_HR_RE.finditer(text):
                _parse_hr(m, candidates, is_explicit_max=False)
            if not any(c.field_name == "thalach" for c in candidates):
                for m in _RESTING_HR_RE.finditer(text):
                    _parse_hr(m, candidates, is_explicit_max=False)

        _collect_all_matches(_EXANG_RE, text, lambda m: _parse_exang(m, candidates))
        _collect_all_matches(_OLDPEAK_RE, text, lambda m: _parse_oldpeak(m, candidates))
        _collect_all_matches(_SLOPE_RE, text, lambda m: _parse_slope(m, candidates))
        _collect_all_matches(_CA_RE, text, lambda m: _parse_ca(m, candidates))
        _collect_all_matches(_THAL_RE, text, lambda m: _parse_thal(m, candidates))

        for label, pattern, category in _EXTRA_PATTERNS:
            for m in pattern.finditer(text):
                val = normalize_numeric_string(m.group(1))
                unit = m.group(2) if m.lastindex and m.lastindex >= 2 else None
                extras.append(
                    AdditionalFinding(
                        name=label,
                        value=val,
                        unit=unit,
                        source_document_id=document_id,
                        source_filename=filename,
                        page=page,
                        confidence=extra_conf,
                        category=category,  # type: ignore[arg-type]
                    )
                )

        return _dedupe_page_candidates(candidates), extras


def _collect_all_matches(
    pattern: re.Pattern[str],
    text: str,
    handler: Callable[[re.Match[str]], None],
) -> None:
    for match in pattern.finditer(text):
        handler(match)


def _extract_report_date(text: str) -> str | None:
    match = _DATE_RE.search(text)
    return match.group(1).strip() if match else None


def _extract_patient_metadata(text: str) -> list[tuple[str, str]]:
    """Extract patient demographic header metadata cleanly without fabricating missing fields."""
    meta: list[tuple[str, str]] = []
    name_match = _PATIENT_NAME_RE.search(text)
    if name_match:
        cleaned = re.sub(r"\s+", " ", name_match.group(1)).strip(" :-|")
        if cleaned:
            meta.append(("Patient Name", cleaned))

    id_match = _PATIENT_ID_RE.search(text)
    if id_match:
        meta.append(("Patient ID", id_match.group(1).strip()))

    dob_match = _DOB_RE.search(text)
    if dob_match:
        meta.append(("Date of Birth", dob_match.group(1).strip()))

    return meta


def _parse_age(
    match: re.Match[str],
    out: list[_ParsedCandidate],
    confidence: float = 0.94,
) -> None:
    try:
        val = float(normalize_numeric_string(match.group(1)))
    except ValueError:
        return
    if val >= 1900:  # Prevent mistaking a year token for patient age
        return
    normalized = int(val) if val.is_integer() else val
    out.append(
        _ParsedCandidate(
            field_name="age",
            raw_text=match.group(0).strip(),
            extracted_value=normalized,
            original_unit="years",
            normalized_value=normalized,
            normalized_unit="years",
            pattern_confidence=confidence,
        )
    )


def _parse_sex(match: re.Match[str], out: list[_ParsedCandidate]) -> None:
    token = match.group(1).strip().lower()
    if token in {"male", "m"}:
        code = 1
    elif token in {"female", "f"}:
        code = 0
    else:
        return
    out.append(
        _ParsedCandidate(
            field_name="sex",
            raw_text=match.group(0).strip(),
            extracted_value=match.group(1).strip(),
            original_unit=None,
            normalized_value=code,
            normalized_unit=None,
            pattern_confidence=0.95,
        )
    )


def _parse_cp(match: re.Match[str], out: list[_ParsedCandidate]) -> None:
    raw_token = match.group(1).strip()
    lowered = re.sub(r"[\s-]+", " ", raw_token.lower())
    mapping = {
        "typical angina": 1,
        "atypical angina": 2,
        "non anginal pain": 3,
        "non anginal": 3,
        "asymptomatic": 4,
    }
    if lowered in mapping:
        code = mapping[lowered]
    elif raw_token in {"1", "2", "3", "4"}:
        code = int(raw_token)
    else:
        return
    out.append(
        _ParsedCandidate(
            field_name="cp",
            raw_text=match.group(0).strip(),
            extracted_value=raw_token,
            original_unit=None,
            normalized_value=code,
            normalized_unit=None,
            pattern_confidence=0.92,
        )
    )


def _parse_bp(
    match: re.Match[str],
    out: list[_ParsedCandidate],
    extras: list[AdditionalFinding],
    document_id: str,
    filename: str,
    page: int,
    extra_conf: float,
) -> None:
    try:
        systolic = float(normalize_numeric_string(match.group(1)))
    except ValueError:
        return
    diastolic = match.group(2)
    unit = match.group(3) or "mm Hg"
    note = f"Systolic extracted from {match.group(1)}/{diastolic} {unit}" if diastolic else None
    out.append(
        _ParsedCandidate(
            field_name="trestbps",
            raw_text=match.group(0).strip(),
            extracted_value=int(systolic) if systolic.is_integer() else systolic,
            original_unit=unit,
            normalized_value=int(systolic) if systolic.is_integer() else systolic,
            normalized_unit="mm Hg",
            pattern_confidence=0.95 if diastolic else 0.9,
            validation_note=note,
        )
    )
    if diastolic:
        extras.append(
            AdditionalFinding(
                name="Blood Pressure (SBP/DBP)",
                value=f"{match.group(1)}/{diastolic}",
                unit=unit,
                source_document_id=document_id,
                source_filename=filename,
                page=page,
                confidence=extra_conf,
                category="measurement",
            )
        )


def _parse_chol(match: re.Match[str], out: list[_ParsedCandidate]) -> None:
    try:
        raw_val = float(normalize_numeric_string(match.group(1)))
    except ValueError:
        return
    orig_unit = match.group(2)
    normalized_val, normalized_unit, conv_note = cholesterol_to_mg_dl(raw_val, orig_unit)
    out.append(
        _ParsedCandidate(
            field_name="chol",
            raw_text=match.group(0).strip(),
            extracted_value=raw_val,
            original_unit=orig_unit or "mg/dl",
            normalized_value=int(normalized_val) if float(normalized_val).is_integer() else normalized_val,
            normalized_unit=normalized_unit,
            pattern_confidence=0.95,
            validation_note=conv_note,
        )
    )


def _parse_fbs_numeric(match: re.Match[str], out: list[_ParsedCandidate]) -> None:
    try:
        raw_val = float(normalize_numeric_string(match.group(1)))
    except ValueError:
        return
    orig_unit = match.group(2)
    mg_dl, _unit, conv_note = glucose_to_mg_dl(raw_val, orig_unit)
    binary_val, rationale = glucose_to_binary_fbs(mg_dl)
    note = f"{conv_note}; {rationale}" if conv_note else rationale
    out.append(
        _ParsedCandidate(
            field_name="fbs",
            raw_text=match.group(0).strip(),
            extracted_value=raw_val,
            original_unit=orig_unit,
            normalized_value=binary_val,
            normalized_unit="mg/dl > 120",
            pattern_confidence=0.95,
            validation_note=note,
        )
    )


def _parse_fbs_text(match: re.Match[str], out: list[_ParsedCandidate]) -> None:
    token = match.group(1).strip().lower()
    if token in _YES_TOKENS:
        binary_val = 1
    elif token in _NO_TOKENS:
        binary_val = 0
    else:
        return
    out.append(
        _ParsedCandidate(
            field_name="fbs",
            raw_text=match.group(0).strip(),
            extracted_value=match.group(1).strip(),
            original_unit=None,
            normalized_value=binary_val,
            normalized_unit="mg/dl > 120",
            pattern_confidence=0.9,
        )
    )


def _parse_restecg(match: re.Match[str], out: list[_ParsedCandidate]) -> None:
    raw_token = match.group(1).strip()
    lowered = re.sub(r"[\s-]+", " ", raw_token.lower())
    if lowered in {"0", "normal", "normal sinus rhythm"}:
        code = 0
    elif lowered in {"1", "st t wave abnormality", "st t abnormality", "t wave inversion"}:
        code = 1
    elif lowered in {"2", "lvh", "left ventricular hypertrophy"}:
        code = 2
    else:
        return
    out.append(
        _ParsedCandidate(
            field_name="restecg",
            raw_text=match.group(0).strip(),
            extracted_value=raw_token,
            original_unit=None,
            normalized_value=code,
            normalized_unit=None,
            pattern_confidence=0.92,
        )
    )


def _parse_hr(
    match: re.Match[str],
    out: list[_ParsedCandidate],
    is_explicit_max: bool,
) -> None:
    try:
        val = float(normalize_numeric_string(match.group(1)))
    except ValueError:
        return
    normalized = int(val) if val.is_integer() else val
    note = (
        None
        if is_explicit_max
        else "Extracted from general/resting heart rate label; confirm if peak/maximum HR is intended."
    )
    out.append(
        _ParsedCandidate(
            field_name="thalach",
            raw_text=match.group(0).strip(),
            extracted_value=normalized,
            original_unit=match.group(2) or "bpm",
            normalized_value=normalized,
            normalized_unit="bpm",
            pattern_confidence=0.95 if is_explicit_max else 0.84,
            validation_note=note,
            force_warning=not is_explicit_max,
        )
    )


def _parse_exang(match: re.Match[str], out: list[_ParsedCandidate]) -> None:
    token = match.group(1).strip().lower()
    if token in _YES_TOKENS:
        code = 1
    elif token in _NO_TOKENS:
        code = 0
    else:
        return
    out.append(
        _ParsedCandidate(
            field_name="exang",
            raw_text=match.group(0).strip(),
            extracted_value=match.group(1).strip(),
            original_unit=None,
            normalized_value=code,
            normalized_unit=None,
            pattern_confidence=0.93,
        )
    )


def _parse_oldpeak(match: re.Match[str], out: list[_ParsedCandidate]) -> None:
    try:
        raw_val = float(normalize_numeric_string(match.group(1)))
    except ValueError:
        return
    orig_unit = match.group(2) or "mm"
    normalized_val, conv_note = oldpeak_mm_to_scalar(raw_val, match.group(2))
    out.append(
        _ParsedCandidate(
            field_name="oldpeak",
            raw_text=match.group(0).strip(),
            extracted_value=raw_val,
            original_unit=orig_unit,
            normalized_value=normalized_val,
            normalized_unit="mm",
            pattern_confidence=0.94,
            validation_note=conv_note,
        )
    )


def _parse_slope(match: re.Match[str], out: list[_ParsedCandidate]) -> None:
    raw_token = match.group(1).strip()
    lowered = re.sub(r"[\s-]+", "", raw_token.lower())
    if lowered in {"1", "upsloping"}:
        code = 1
    elif lowered in {"2", "flat", "horizontal"}:
        code = 2
    elif lowered in {"3", "downsloping"}:
        code = 3
    else:
        return
    out.append(
        _ParsedCandidate(
            field_name="slope",
            raw_text=match.group(0).strip(),
            extracted_value=raw_token,
            original_unit=None,
            normalized_value=code,
            normalized_unit=None,
            pattern_confidence=0.92,
        )
    )


def _parse_ca(match: re.Match[str], out: list[_ParsedCandidate]) -> None:
    try:
        val = int(match.group(1))
    except ValueError:
        return
    out.append(
        _ParsedCandidate(
            field_name="ca",
            raw_text=match.group(0).strip(),
            extracted_value=val,
            original_unit="vessels",
            normalized_value=val,
            normalized_unit="vessels",
            pattern_confidence=0.9,
        )
    )


def _parse_thal(match: re.Match[str], out: list[_ParsedCandidate]) -> None:
    raw_token = match.group(1).strip()
    lowered = re.sub(r"\s+", " ", raw_token.lower())
    if "normal" in lowered or raw_token == "3":
        code = 3
    elif "fixed" in lowered or raw_token == "6":
        code = 6
    elif "reversible" in lowered or raw_token == "7":
        code = 7
    elif raw_token.isdigit():
        code = int(raw_token)  # Pass invalid code so authoritative schema flags out_of_range
    else:
        return
    out.append(
        _ParsedCandidate(
            field_name="thal",
            raw_text=match.group(0).strip(),
            extracted_value=raw_token,
            original_unit=None,
            normalized_value=code,
            normalized_unit=None,
            pattern_confidence=0.92,
        )
    )


def _dedupe_page_candidates(candidates: list[_ParsedCandidate]) -> list[_ParsedCandidate]:
    """Deduplicate identical field+value extractions found on the same page."""
    seen: dict[tuple[str, str], _ParsedCandidate] = {}
    for cand in candidates:
        key = (cand.field_name, str(cand.normalized_value))
        existing = seen.get(key)
        if existing is None or cand.pattern_confidence > existing.pattern_confidence:
            seen[key] = cand
    return list(seen.values())


def _classify_cardiology_document(
    text: str,
    extracted_fields: list[ExtractedField],
    additional_findings: list[AdditionalFinding],
) -> tuple[str, float, bool]:
    """Determine document category and specialty relevance without fabricating clinical support."""
    lowered = text.lower()
    scores: dict[str, int] = {cat: 0 for cat in _CATEGORY_KEYWORDS}

    for cat, keywords in _CATEGORY_KEYWORDS.items():
        for kw in keywords:
            if kw in lowered:
                scores[cat] += 2 if len(kw) > 5 else 1

    # Boost category score from structured extractions actually present
    field_names = {f.field_name for f in extracted_fields}
    extra_names = {f.name for f in additional_findings if f.category != "metadata"}

    if field_names & {"restecg", "oldpeak", "slope", "exang", "thalach"} or extra_names & {
        "PR Interval",
        "QRS Duration",
        "QTc Interval",
    }:
        scores["ecg_report"] += 3
    if "chol" in field_names or extra_names & {"LDL Cholesterol", "HDL Cholesterol", "Triglycerides"}:
        scores["lipid_profile"] += 3
    if "fbs" in field_names or extra_names & {"HbA1c", "Troponin"}:
        scores["blood_investigation"] += 3
    if field_names & {"trestbps", "cp", "ca", "thal"} or "LVEF" in extra_names:
        scores["cardiac_clinical_summary"] += 2

    best_cat = max(scores, key=lambda cat: scores[cat])
    best_score = scores[best_cat]

    # Demographics-only (e.g. "Age 40 Male" on an unrelated invoice/MRI) is NOT enough for support
    non_demographic_hits = bool(
        (field_names - {"age", "sex"}) or extra_names
    )
    if best_score < 2 and not non_demographic_hits:
        return "unsupported_document", 0.15, False

    if best_score == 0:
        return "unsupported_document", 0.2, False

    cls_conf = round(min(0.98, 0.55 + (0.08 * best_score)), 2)
    return best_cat, cls_conf, True
