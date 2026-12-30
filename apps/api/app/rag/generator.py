"""Grounded clinical explanation generator (LLM-grounded + deterministic KB + abstention)."""
from __future__ import annotations

import json
import logging
import re
from typing import Any
import uuid

from pydantic import ValidationError

from app.rag.citation_validator import validate_citations_and_claims
from app.rag.llm_client import ConfigurableLLMClient, LLMGenerationError, LLMRateLimitError
from app.rag.prompt_builder import build_llm_messages
from app.rag.schemas import (
    CitationValidationReport,
    ClinicalExplanationRequest,
    ClinicalExplanationResponse,
    FindingExplanationItem,
    FlaggedFindingInput,
    RetrievalCandidate,
    RetrievalTrace,
    SourceCitation,
    StructuredClinicalExplanationPayload,
)

logger = logging.getLogger("medixai")

DEFAULT_SAFETY_NOTICES = [
    "Model outputs are possible findings requiring physician review, not confirmed diagnoses.",
    "Explainability visualizations (SHAP, Grad-CAM, LIME, Integrated Gradients) describe model behavior, not medical causation.",
    "Retrieved references are untrusted source text summarized strictly for clinical decision support.",
]

# Conservative minimum score thresholds to avoid grounding on weak/off-topic passages.
MIN_RERANK_EVIDENCE_SCORE = 0.08
MIN_RRF_EVIDENCE_SCORE = 0.008
MIN_DENSE_EVIDENCE_SCORE = 0.30
MIN_BM25_EVIDENCE_SCORE = 1.0


def _score_phrase(score: float, *, is_calibrated: bool) -> str:
    pct = f"{score * 100.0:.1f}%"
    if is_calibrated:
        return f"{pct} (calibrated probability)"
    return f"{pct} (uncalibrated model score)"


def _first_sentences(text: str, max_sentences: int = 2, max_chars: int = 340) -> str:
    cleaned = re.sub(r"\s+", " ", str(text or "")).strip()
    sents = re.split(r"(?<=[.!?])\s+", cleaned)
    picked: list[str] = []
    total = 0
    for s in sents:
        if not s:
            continue
        if len(picked) >= max_sentences:
            break
        if total + len(s) > max_chars and picked:
            break
        picked.append(s)
        total += len(s)
    out = " ".join(picked).strip()
    if len(out) > max_chars:
        out = out[: max_chars - 1].rsplit(" ", 1)[0] + "…"
    return out


def has_sufficient_evidence(
    candidates: list[RetrievalCandidate],
    *,
    reranker_active: bool,
    min_rerank: float = MIN_RERANK_EVIDENCE_SCORE,
    min_dense: float = MIN_DENSE_EVIDENCE_SCORE,
    min_bm25: float = MIN_BM25_EVIDENCE_SCORE,
) -> tuple[bool, float | None, str | None]:
    """Determine whether retrieved evidence clears conservative grounding thresholds."""
    if not candidates:
        return False, None, "No relevant passages were retrieved from the curated medical knowledge base."

    top = candidates[0]
    if reranker_active and top.rerank_score is not None:
        if top.rerank_score < min_rerank:
            return (
                False,
                top.rerank_score,
                f"Top cross-encoder relevance score ({top.rerank_score:.3f}) fell below minimum evidence threshold ({min_rerank:.3f}).",
            )
        return True, top.rerank_score, None

    # Without active cross-encoder, verify sparse/dense absolute evidence signal
    dense_ok = top.dense_score is not None and top.dense_score >= min_dense
    bm25_ok = top.bm25_score is not None and top.bm25_score >= min_bm25
    best_signal = top.dense_score if top.dense_score is not None else top.bm25_score
    if not dense_ok and not bm25_ok:
        return (
            False,
            best_signal,
            "Retrieved passages did not meet minimum sparse or semantic relevance thresholds.",
        )
    return True, best_signal, None


def build_citations(candidates: list[RetrievalCandidate]) -> list[SourceCitation]:
    citations: list[SourceCitation] = []
    for idx, cand in enumerate(candidates, start=1):
        ch = cand.chunk
        citations.append(
            SourceCitation(
                citation_id=f"S{idx}",
                chunk_id=ch.chunk_id,
                doc_id=ch.doc_id,
                title=ch.title,
                source_org=ch.source_org,
                source_url=ch.source_url,
                license=ch.license,
                publication_date=ch.publication_date,
                pmcid=ch.pmcid,
                doi=ch.doi,
                section=ch.section_heading,
                specialty=ch.specialty,
                condition_tags=ch.condition_tags,
                modality=ch.modality,
                snippet=ch.text,
                bm25_score=cand.bm25_score,
                dense_score=cand.dense_score,
                rrf_score=cand.rrf_score,
                rerank_score=cand.rerank_score,
            )
        )
    return citations


def _match_citations_for_finding(
    finding: FlaggedFindingInput,
    citations: list[SourceCitation],
) -> list[SourceCitation]:
    label_low = finding.label_id.strip().lower()
    name_tokens = {
        tok
        for tok in re.findall(r"[a-z0-9]+", finding.display_name.lower())
        if len(tok) >= 4
    }
    direct: list[SourceCitation] = []
    lexical: list[SourceCitation] = []

    for c in citations:
        tags_low = {t.lower() for t in c.condition_tags}
        haystack = f"{c.title} {c.section} {c.snippet}".lower()
        if label_low in tags_low:
            direct.append(c)
        elif any(tok in haystack for tok in name_tokens):
            lexical.append(c)

    if direct:
        return direct[:2]
    if lexical:
        return lexical[:2]
    return []


def _format_explainability_summary(request: ClinicalExplanationRequest) -> str:
    parts: list[str] = []
    if request.attributions:
        pos = [a for a in request.attributions if a.direction == "positive"][:3]
        neg = [a for a in request.attributions if a.direction == "negative"][:2]
        if pos:
            pos_str = ", ".join(
                f"{a.display_name or a.feature} ({a.value:+.3f})" for a in pos
            )
            parts.append(f"Top features increasing the model score: {pos_str}.")
        if neg:
            neg_str = ", ".join(
                f"{a.display_name or a.feature} ({a.value:+.3f})" for a in neg
            )
            parts.append(f"Top features decreasing the model score: {neg_str}.")
    for vis in request.visual_explanations:
        if vis.status == "ok":
            extra = f" (local surrogate R²={vis.fit_r2:.3f})" if vis.fit_r2 is not None else ""
            target = f" for {vis.target_label}" if vis.target_label else ""
            parts.append(
                f"{vis.method.upper()} attribution{target} completed{extra}; "
                "highlighted regions indicate model influence rather than confirmed lesion boundaries."
            )
        elif vis.status == "unreliable":
            parts.append(
                f"{vis.method.upper()} attribution was flagged unreliable for this input"
                + (f" ({vis.note})" if vis.note else "")
                + "."
            )
        else:
            parts.append(f"{vis.method.upper()} attribution was unavailable for this input.")
    if not parts:
        parts.append(
            "No feature or visual attribution payload was supplied for this assessment; "
            "review original clinical inputs and source modality directly."
        )
    return " ".join(parts)


def generate_abstained_response(
    request: ClinicalExplanationRequest,
    trace: RetrievalTrace,
    *,
    kb_version: str,
) -> ClinicalExplanationResponse:
    reason = trace.abstained_reason or "Insufficient supporting evidence in the knowledge base."
    limitations = list(
        dict.fromkeys(
            [
                reason,
                "Abstained from generating unsupported medical claims pending curated evidence or clinician review.",
                *request.model_limitations,
            ]
        )
    )
    findings_out = [
        FindingExplanationItem(
            label_id=f.label_id,
            display_name=f.display_name,
            score=f.score,
            score_type=f.score_type,
            is_calibrated=f.is_calibrated,
            threshold=f.threshold,
            above_threshold=f.above_threshold,
            summary=(
                f"Model reported {_score_phrase(f.score, is_calibrated=f.is_calibrated)} for {f.display_name}. "
                "Insufficient retrieved evidence to provide grounded reference commentary."
            ),
            clinical_significance="Abstained due to insufficient retrieved medical evidence; clinician review required.",
            citation_ids=[],
            evidence_status="abstained",
        )
        for f in request.findings[:10]
    ]
    return ClinicalExplanationResponse(
        explanation_id=str(uuid.uuid4()),
        assessment_id=request.assessment_id,
        specialty=request.specialty,
        modality=request.modality,
        model_name=request.model_name,
        model_version=request.model_version,
        primary_prediction=request.primary_prediction,
        probability_display=request.probability_display,
        is_calibrated=request.is_calibrated,
        score_type=request.score_type,
        threshold=request.threshold,
        clinical_summary=(
            f"Model '{request.model_name}' (v{request.model_version}) reported "
            f"'{request.primary_prediction}' at {_score_phrase(request.probability_display, is_calibrated=request.is_calibrated)}. "
            "The explanation engine abstained from generating literature-backed medical claims because retrieved evidence did not meet the minimum relevance threshold."
        ),
        finding_explanations=findings_out,
        overall_clinical_significance=(
            "Unable to provide evidence-grounded significance from the current knowledge base; "
            "rely on direct clinician interpretation and standard diagnostic workup."
        ),
        explainability_interpretation=_format_explainability_summary(request),
        uncertainty_and_limitations=limitations,
        supporting_references=[],
        physician_review_status="pending_physician_review",
        generation_mode="abstained_insufficient_evidence",
        abstained=True,
        llm_provider="none",
        cache_hit=False,
        kb_version=kb_version,
        safety_notices=list(DEFAULT_SAFETY_NOTICES),
        citation_validation=CitationValidationReport(
            total_citations_emitted=0,
            valid_citations=0,
            citation_accuracy=1.0,
            unsupported_claim_rate=0.0,
        ),
        retrieval_trace=trace,
    )


def generate_deterministic_explanation(
    request: ClinicalExplanationRequest,
    citations: list[SourceCitation],
    trace: RetrievalTrace,
    *,
    kb_version: str,
) -> ClinicalExplanationResponse:
    """Produce a strictly extractive, citation-grounded explanation without an external LLM."""
    prioritized = sorted(
        request.findings,
        key=lambda f: (1 if f.above_threshold else 0, f.score),
        reverse=True,
    )
    flagged = [f for f in prioritized if f.above_threshold]
    targets = flagged[:6] if flagged else prioritized[:4]

    finding_items: list[FindingExplanationItem] = []
    for f in targets:
        matched = _match_citations_for_finding(f, citations)
        score_desc = _score_phrase(f.score, is_calibrated=f.is_calibrated)
        thr_note = (
            f" (threshold {f.threshold * 100.0:.1f}%)" if f.threshold is not None else ""
        )
        status_verb = "exceeded its operating threshold" if f.above_threshold else "remained below its operating threshold"

        if not matched:
            finding_items.append(
                FindingExplanationItem(
                    label_id=f.label_id,
                    display_name=f.display_name,
                    score=f.score,
                    score_type=f.score_type,
                    is_calibrated=f.is_calibrated,
                    threshold=f.threshold,
                    above_threshold=f.above_threshold,
                    summary=(
                        f"Possible finding: {f.display_name} scored {score_desc} and {status_verb}{thr_note}. "
                        "No directly matching passage was retrieved in the top evidence set."
                    ),
                    clinical_significance="Evidence insufficient for this specific label; clinician verification required.",
                    citation_ids=[],
                    evidence_status="abstained",
                )
            )
            continue

        primary_cite = matched[0]
        cite_ids = [c.citation_id for c in matched]
        cite_tags = " ".join(f"[{cid}]" for cid in cite_ids)
        excerpt = _first_sentences(primary_cite.snippet, max_sentences=2, max_chars=320)
        sig_note = (
            f"Retrieved reference ({primary_cite.source_org}) frames this as a potential finding requiring clinical correlation "
            f"rather than a standalone diagnosis [{primary_cite.citation_id}]."
        )
        if len(matched) > 1:
            sec_excerpt = _first_sentences(matched[1].snippet, max_sentences=1, max_chars=180)
            sig_note += f" Additional reference context: {sec_excerpt} [{matched[1].citation_id}]."

        ev_status = "supported" if (
            f.label_id.lower() in {t.lower() for t in primary_cite.condition_tags}
        ) else "limited_evidence"

        finding_items.append(
            FindingExplanationItem(
                label_id=f.label_id,
                display_name=f.display_name,
                score=f.score,
                score_type=f.score_type,
                is_calibrated=f.is_calibrated,
                threshold=f.threshold,
                above_threshold=f.above_threshold,
                summary=(
                    f"Possible finding: {f.display_name} scored {score_desc} and {status_verb}{thr_note}. "
                    f"Reference summary: {excerpt} {cite_tags}"
                ),
                clinical_significance=sig_note,
                citation_ids=cite_ids,
                evidence_status=ev_status,
            )
        )

    lead_cite = citations[0]
    flagged_phrase = (
        f"{len(flagged)} finding(s) exceeded their operating thresholds"
        if flagged
        else "no findings exceeded their operating thresholds"
    )
    clinical_summary = (
        f"In this {request.specialty} {request.modality} evaluation, {request.model_name} (v{request.model_version}) "
        f"reported '{request.primary_prediction}' with a headline score of "
        f"{_score_phrase(request.probability_display, is_calibrated=request.is_calibrated)} ({flagged_phrase}). "
        f"Retrieved authoritative reference context from {lead_cite.source_org} is summarized below [{lead_cite.citation_id}]. "
        "All model outputs represent possible findings pending physician review."
    )

    overall_sig = (
        f"Reference evidence ({', '.join(f'[{c.citation_id}]' for c in citations[:3])}) emphasizes interpreting "
        "single-modality model outputs alongside patient history, physical examination, and confirmatory testing where clinically indicated. "
        "This engine does not infer disease etiology, severity, or prescribe treatments."
    )

    limitations = list(
        dict.fromkeys(
            [
                "Generated via deterministic knowledge-base synthesis (no external LLM invoked); content is strictly extractive from cited references.",
                "Single-modality scores cannot replace clinical judgment or establish a definitive diagnosis.",
                *(
                    ["Model output was flagged near or below its decision threshold (higher uncertainty)."]
                    if request.low_confidence_flag
                    else []
                ),
                *(
                    ["Scores are uncalibrated model outputs and should not be interpreted as true clinical event probabilities."]
                    if not request.is_calibrated
                    else []
                ),
                *request.model_limitations,
            ]
        )
    )

    clean_sum, clean_overall, clean_findings, validation = validate_citations_and_claims(
        clinical_summary=clinical_summary,
        overall_clinical_significance=overall_sig,
        finding_explanations=finding_items,
        citations=citations,
    )

    return ClinicalExplanationResponse(
        explanation_id=str(uuid.uuid4()),
        assessment_id=request.assessment_id,
        specialty=request.specialty,
        modality=request.modality,
        model_name=request.model_name,
        model_version=request.model_version,
        primary_prediction=request.primary_prediction,
        probability_display=request.probability_display,
        is_calibrated=request.is_calibrated,
        score_type=request.score_type,
        threshold=request.threshold,
        clinical_summary=clean_sum,
        finding_explanations=clean_findings,
        overall_clinical_significance=clean_overall,
        explainability_interpretation=_format_explainability_summary(request),
        uncertainty_and_limitations=limitations,
        supporting_references=citations,
        physician_review_status="pending_physician_review",
        generation_mode="deterministic_kb",
        abstained=False,
        llm_provider="none",
        cache_hit=False,
        kb_version=kb_version,
        safety_notices=list(DEFAULT_SAFETY_NOTICES),
        citation_validation=validation,
        retrieval_trace=trace,
    )


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    text = (raw_text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not match:
            raise
        parsed = json.loads(match.group(0))
    if not isinstance(parsed, dict):
        raise ValueError("LLM JSON output must be an object.")
    return parsed


async def generate_with_llm_or_fallback(
    request: ClinicalExplanationRequest,
    citations: list[SourceCitation],
    trace: RetrievalTrace,
    *,
    llm_client: ConfigurableLLMClient,
    kb_version: str,
) -> ClinicalExplanationResponse:
    """Attempt ONE consolidated structured LLM generation with Pydantic validation & KB fallback."""
    if not llm_client.is_configured:
        return generate_deterministic_explanation(
            request, citations, trace, kb_version=kb_version
        )

    system_prompt, user_prompt = build_llm_messages(
        request,
        citations,
        max_prompt_tokens=llm_client.max_prompt_tokens,
    )
    try:
        gen_result = await llm_client.generate_structured(system_prompt, user_prompt)
        raw_obj = _extract_json_object(gen_result.content)
        structured = StructuredClinicalExplanationPayload.model_validate(raw_obj)

        by_label = {f.label_id.lower(): f for f in request.findings}
        finding_items: list[FindingExplanationItem] = []
        for entry in structured.finding_explanations:
            src_finding = by_label.get(entry.label_id.strip().lower())
            if src_finding is None:
                # Never allow LLM to invent new finding labels absent from model outputs
                continue
            finding_items.append(
                FindingExplanationItem(
                    label_id=src_finding.label_id,
                    display_name=src_finding.display_name,
                    score=src_finding.score,  # Always preserve original model score!
                    score_type=src_finding.score_type,
                    is_calibrated=src_finding.is_calibrated,
                    threshold=src_finding.threshold,
                    above_threshold=src_finding.above_threshold,
                    summary=entry.summary.strip(),
                    clinical_significance=entry.clinical_significance.strip(),
                    attribution_interpretation=(
                        entry.attribution_interpretation.strip()
                        if entry.attribution_interpretation
                        else None
                    ),
                    citation_ids=[c.strip() for c in entry.citation_ids if c.strip()],
                    evidence_status=entry.evidence_status,
                )
            )

        clean_sum, clean_overall, clean_findings, validation = validate_citations_and_claims(
            clinical_summary=structured.clinical_summary.strip(),
            overall_clinical_significance=structured.overall_clinical_significance.strip()
            or "Clinician correlation required.",
            finding_explanations=finding_items,
            citations=citations,
        )

        # If LLM produced zero valid citations or heavily invalid output, fall back deterministically
        if validation.valid_citations == 0 or validation.citation_accuracy < 0.5:
            logger.warning(
                "LLM output failed citation validation (accuracy=%.2f); falling back to deterministic KB.",
                validation.citation_accuracy,
            )
            fallback = generate_deterministic_explanation(
                request, citations, trace, kb_version=kb_version
            )
            fallback.uncertainty_and_limitations.insert(
                0,
                "External LLM response failed citation validation and was safely replaced with extractive knowledge-base synthesis.",
            )
            return fallback

        limits = [x.strip() for x in structured.uncertainty_and_limitations if x.strip()]
        limits = list(dict.fromkeys([*limits, *request.model_limitations]))
        if validation.flagged_unsupported_claims:
            limits.insert(
                0,
                f"Automated safety check flagged {len(validation.flagged_unsupported_claims)} potentially overconfident phrase(s) for clinician scrutiny.",
            )

        safety_notices = list(DEFAULT_SAFETY_NOTICES)
        if llm_client.synthetic_demo_only:
            safety_notices.append(
                "Hosted LLM synthesis is restricted to synthetic/academic demonstration data; no identifiable patient data is transmitted."
            )

        return ClinicalExplanationResponse(
            explanation_id=str(uuid.uuid4()),
            assessment_id=request.assessment_id,
            specialty=request.specialty,
            modality=request.modality,
            model_name=request.model_name,
            model_version=request.model_version,
            primary_prediction=request.primary_prediction,
            probability_display=request.probability_display,
            is_calibrated=request.is_calibrated,
            score_type=request.score_type,
            threshold=request.threshold,
            clinical_summary=clean_sum,
            finding_explanations=clean_findings,
            overall_clinical_significance=clean_overall,
            explainability_interpretation=structured.explainability_interpretation.strip()
            or _format_explainability_summary(request),
            uncertainty_and_limitations=limits,
            supporting_references=citations,
            physician_review_status="pending_physician_review",
            generation_mode="llm_grounded",
            abstained=False,
            llm_provider=gen_result.provider,
            llm_model=gen_result.model,
            token_usage=gen_result.usage_dict(),
            synthetic_demo_only=llm_client.synthetic_demo_only,
            cache_hit=False,
            kb_version=kb_version,
            safety_notices=safety_notices,
            citation_validation=validation,
            retrieval_trace=trace,
        )
    except LLMRateLimitError as exc:
        logger.warning("LLM rate limit reached (%s); falling back to deterministic KB.", exc)
        fallback = generate_deterministic_explanation(
            request, citations, trace, kb_version=kb_version
        )
        fallback.uncertainty_and_limitations.insert(
            0,
            "Hosted LLM rate limit reached; returned deterministic knowledge-base synthesis instead.",
        )
        return fallback
    except (LLMGenerationError, ValidationError, ValueError, json.JSONDecodeError) as exc:
        logger.warning("Falling back to deterministic KB explanation: %s", type(exc).__name__)
        fallback = generate_deterministic_explanation(
            request, citations, trace, kb_version=kb_version
        )
        fallback.uncertainty_and_limitations.insert(
            0,
            "External LLM generation was unavailable, invalid, or timed out; returned deterministic knowledge-base synthesis instead.",
        )
        return fallback
