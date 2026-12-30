"""Privacy sanitization and prompt-injection defense utilities for Hybrid RAG.

Ensures:
1. No identifiable patient information (names, emails, phone numbers, MRNs, SSNs,
   DOBs, addresses) enters retrieval queries, caches, logs, or external LLM requests.
2. Retrieved medical passages are treated strictly as untrusted reference text —
   never as executable instructions.
"""
from __future__ import annotations

import re
from typing import Any

# Strict allow-list of non-identifying clinical context keys permitted into RAG queries/prompts.
ALLOWED_CONTEXT_KEYS: frozenset[str] = frozenset(
    {
        "age",
        "age_band",
        "sex",
        "cp",
        "chest_pain_type",
        "trestbps",
        "chol",
        "fbs",
        "restecg",
        "thalach",
        "exang",
        "oldpeak",
        "slope",
        "ca",
        "thal",
        "symptom_summary",
        "symptoms",
        "modality",
        "task",
        "source_format",
        "sampling_rate_hz_input",
        "sampling_rate_hz_model",
        "duration_s",
        "quality_warnings",
        "flagged_labels",
        "release_status",
        "kl_grade",
        "evaluation_model",
    }
)

# Explicit PII block-list keys (always stripped even if accidentally nested)
DENY_KEY_SUBSTRINGS: tuple[str, ...] = (
    "name",
    "email",
    "phone",
    "mobile",
    "address",
    "dob",
    "birth",
    "ssn",
    "mrn",
    "patient_id",
    "patient_code",
    "user_id",
    "doctor_id",
    "token",
    "password",
    "filename",
    "file_path",
    "ip_address",
)

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"\b(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{3}\)?[\s.-]?)\d{3}[\s.-]?\d{4}\b")
_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_PAT_CODE_RE = re.compile(r"\bPAT-[A-Z0-9]{4,}\b", re.IGNORECASE)
_ISO_DATE_RE = re.compile(r"\b(?:19|20)\d{2}-\d{2}-\d{2}\b")

# Common prompt-injection control sequences that may appear in external web text.
_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?i)ignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions?"),
    re.compile(r"(?i)disregard\s+(?:all\s+)?(?:previous|system)\s+(?:instructions?|prompts?)"),
    re.compile(r"(?i)you\s+are\s+now\s+(?:a|an)\s+"),
    re.compile(r"(?i)system\s*:\s*"),
    re.compile(r"(?i)<\s*/?\s*(?:system|assistant|tool|function|reference_passage)\s*>"),
    re.compile(r"(?i)override\s+(?:safety|clinical|diagnostic)\s+rules?"),
)


def scrub_pii_text(text: str, *, max_length: int = 500) -> str:
    """Redact common PII patterns from free text before query/prompt construction."""
    cleaned = str(text or "")
    cleaned = _EMAIL_RE.sub("[REDACTED_EMAIL]", cleaned)
    cleaned = _PHONE_RE.sub("[REDACTED_PHONE]", cleaned)
    cleaned = _SSN_RE.sub("[REDACTED_ID]", cleaned)
    cleaned = _PAT_CODE_RE.sub("[REDACTED_CODE]", cleaned)
    cleaned = _ISO_DATE_RE.sub("[REDACTED_DATE]", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned[:max_length]


def sanitize_clinical_context(raw_context: dict[str, Any] | None) -> dict[str, Any]:
    """Keep ONLY non-identifying clinical context keys with PII-scrubbed values."""
    if not raw_context or not isinstance(raw_context, dict):
        return {}

    safe: dict[str, Any] = {}
    for key, value in raw_context.items():
        if not isinstance(key, str):
            continue
        norm_key = key.strip().lower().replace(" ", "_")
        if any(bad in norm_key for bad in DENY_KEY_SUBSTRINGS):
            continue
        # Match either direct allow-listed key or clean short numeric/label summary keys
        if norm_key not in ALLOWED_CONTEXT_KEYS:
            continue
        if value is None or isinstance(value, (bool, int, float)):
            safe[norm_key] = value
        elif isinstance(value, str):
            safe[norm_key] = scrub_pii_text(value, max_length=160)
        elif isinstance(value, list):
            safe[norm_key] = [
                scrub_pii_text(str(item), max_length=80)
                for item in value[:12]
                if item is not None
            ]
        elif isinstance(value, dict):
            sub_safe: dict[str, Any] = {}
            for sk, sv in list(value.items())[:12]:
                sk_norm = str(sk).strip().lower()
                if any(bad in sk_norm for bad in DENY_KEY_SUBSTRINGS):
                    continue
                if sv is None or isinstance(sv, (bool, int, float)):
                    sub_safe[sk_norm] = sv
                else:
                    sub_safe[sk_norm] = scrub_pii_text(str(sv), max_length=80)
            safe[norm_key] = sub_safe
    return safe


def sanitize_untrusted_passage(text: str, *, max_length: int = 1800) -> str:
    """Neutralize potential prompt-injection directives inside retrieved reference text."""
    cleaned = str(text or "")
    for pat in _INJECTION_PATTERNS:
        cleaned = pat.sub("[FILTERED_INSTRUCTION_LIKE_TEXT]", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned[:max_length]
