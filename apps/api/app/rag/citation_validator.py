"""Citation validation and unsupported clinical claim screening."""
from __future__ import annotations

import re

from app.rag.schemas import (
    CitationValidationReport,
    FindingExplanationItem,
    SourceCitation,
)

_INLINE_CITE_RE = re.compile(r"\[(S\d+)\]")

# Overconfident diagnostic or prescriptive phrasing unsafe without explicit clinician order.
_UNSAFE_CLAIM_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?i)\b(?:confirms?|definitively\s+diagnos(?:es?|ed)|proves?)\s+(?:the\s+)?(?:diagnosis|presence\s+of|disease)\b"),
    re.compile(r"(?i)\bpatient\s+definitely\s+has\b"),
    re.compile(r"(?i)\b(?:prescribe|start|initiate|administer)\s+(?:antibiotics?|aspirin|statin|heparin|chemotherapy|surgery|medication)\b"),
    re.compile(r"(?i)\b(?:guaranteed|100%\s+certain|no\s+further\s+testing\s+needed)\b"),
)


def extract_inline_citations(text: str) -> list[str]:
    return _INLINE_CITE_RE.findall(str(text or ""))


def strip_invalid_inline_citations(text: str, valid_ids: set[str]) -> tuple[str, list[str]]:
    invalid: list[str] = []

    def _repl(match: re.Match[str]) -> str:
        cid = match.group(1)
        if cid in valid_ids:
            return match.group(0)
        invalid.append(cid)
        return ""

    cleaned = _INLINE_CITE_RE.sub(_repl, str(text or ""))
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned).strip()
    return cleaned, invalid


def validate_citations_and_claims(
    *,
    clinical_summary: str,
    overall_clinical_significance: str,
    finding_explanations: list[FindingExplanationItem],
    citations: list[SourceCitation],
) -> tuple[str, str, list[FindingExplanationItem], CitationValidationReport]:
    """Validate every emitted citation ID and flag unsupported/unsafe clinical claims."""
    valid_ids = {c.citation_id for c in citations}
    total_emitted = 0
    valid_count = 0
    stripped_invalid: list[str] = []
    flagged_claims: list[str] = []
    total_sentences = 0

    def _audit_text(text: str) -> str:
        nonlocal total_emitted, valid_count, total_sentences
        raw_cites = extract_inline_citations(text)
        total_emitted += len(raw_cites)
        valid_count += sum(1 for cid in raw_cites if cid in valid_ids)
        cleaned, inv = strip_invalid_inline_citations(text, valid_ids)
        stripped_invalid.extend(inv)

        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", cleaned) if len(s.strip()) > 20]
        total_sentences += len(sentences)
        for sent in sentences:
            if any(pat.search(sent) for pat in _UNSAFE_CLAIM_PATTERNS):
                flagged_claims.append(sent[:180])
        return cleaned

    clean_summary = _audit_text(clinical_summary)
    clean_overall = _audit_text(overall_clinical_significance)

    clean_findings: list[FindingExplanationItem] = []
    for item in finding_explanations:
        f_sum = _audit_text(item.summary)
        f_sig = _audit_text(item.clinical_significance)
        emitted_ids = list(dict.fromkeys(item.citation_ids))
        total_emitted += len(emitted_ids)
        kept_ids = [cid for cid in emitted_ids if cid in valid_ids]
        bad_ids = [cid for cid in emitted_ids if cid not in valid_ids]
        valid_count += len(kept_ids)
        stripped_invalid.extend(bad_ids)

        # Ensure inline citations in summary/significance are also included in citation_ids
        for cid in extract_inline_citations(f_sum + " " + f_sig):
            if cid in valid_ids and cid not in kept_ids:
                kept_ids.append(cid)

        status = item.evidence_status
        if not kept_ids and status == "supported":
            status = "limited_evidence"

        clean_findings.append(
            item.model_copy(
                update={
                    "summary": f_sum,
                    "clinical_significance": f_sig,
                    "citation_ids": kept_ids,
                    "evidence_status": status,
                }
            )
        )

    cite_acc = 1.0 if total_emitted == 0 else round(valid_count / total_emitted, 4)
    unsupported_rate = 0.0 if total_sentences == 0 else round(len(flagged_claims) / total_sentences, 4)

    report = CitationValidationReport(
        total_citations_emitted=total_emitted,
        valid_citations=valid_count,
        stripped_invalid_citations=list(dict.fromkeys(stripped_invalid)),
        citation_accuracy=cite_acc,
        flagged_unsupported_claims=flagged_claims[:10],
        unsupported_claim_rate=unsupported_rate,
    )
    return clean_summary, clean_overall, clean_findings, report
