"""Pydantic schemas for MediXAI Hybrid RAG Clinical Explanation Engine."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


SpecialtyName = Literal["cardiology", "pulmonology", "osteology", "neurology"]
ScoreType = Literal["calibrated_probability", "uncalibrated_score"]
EvidenceStatus = Literal["supported", "limited_evidence", "abstained"]
GenerationMode = Literal[
    "llm_grounded",
    "deterministic_kb",
    "abstained_insufficient_evidence",
]


class FlaggedFindingInput(BaseModel):
    """Structured model output for a single disease/finding label."""

    label_id: str = Field(..., min_length=1, max_length=100)
    display_name: str = Field(..., min_length=1, max_length=160)
    score: float = Field(..., ge=0.0, le=1.0)
    threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    above_threshold: bool = False
    is_calibrated: bool = False
    score_type: ScoreType = "uncalibrated_score"
    category: str | None = Field(default=None, max_length=64)

    @field_validator("label_id", "display_name")
    @classmethod
    def _strip_text(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("Field cannot be blank.")
        return cleaned


class AttributionItem(BaseModel):
    """Feature attribution summary from SHAP, Integrated Gradients, or model scores."""

    feature: str = Field(..., min_length=1, max_length=100)
    display_name: str | None = Field(default=None, max_length=160)
    value: float
    direction: Literal["positive", "negative", "neutral"] = "neutral"


class VisualExplanationSummary(BaseModel):
    """Metadata summary of visual/waveform attribution evidence (never raw pixels)."""

    method: str = Field(..., min_length=1, max_length=64)
    target_label: str | None = Field(default=None, max_length=160)
    status: Literal["ok", "unreliable", "unavailable"] = "ok"
    fit_r2: float | None = None
    note: str | None = Field(default=None, max_length=400)


class ClinicalExplanationRequest(BaseModel):
    """Structured request for grounded clinical explanation generation.

    Intentionally excludes patient names, emails, phones, addresses, DOBs,
    patient codes, and raw image/waveform bytes.
    """

    model_config = ConfigDict(protected_namespaces=())

    assessment_id: str | None = Field(default=None, max_length=128)
    specialty: SpecialtyName
    modality: str = Field(..., min_length=1, max_length=64)
    model_name: str = Field(..., min_length=1, max_length=160)
    model_version: str = Field(..., min_length=1, max_length=100)
    model_limitations: list[str] = Field(default_factory=list, max_length=20)
    primary_prediction: str = Field(..., min_length=1, max_length=240)
    probability_display: float = Field(..., ge=0.0, le=1.0)
    is_calibrated: bool = False
    score_type: ScoreType = "uncalibrated_score"
    threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    low_confidence_flag: bool = False
    findings: list[FlaggedFindingInput] = Field(default_factory=list, max_length=32)
    attributions: list[AttributionItem] = Field(default_factory=list, max_length=30)
    visual_explanations: list[VisualExplanationSummary] = Field(default_factory=list, max_length=10)
    clinical_context: dict[str, Any] = Field(default_factory=dict)
    force_refresh: bool = False


class RetrieveRequest(BaseModel):
    """Diagnostic retrieval-only request used for inspection and evaluation."""

    query: str = Field(..., min_length=1, max_length=800)
    specialty: SpecialtyName | None = None
    modality: str | None = Field(default=None, max_length=64)
    condition_tags: list[str] = Field(default_factory=list, max_length=16)
    mode: Literal["bm25", "dense", "hybrid_rrf", "hybrid_rrf_rerank"] = "hybrid_rrf_rerank"
    top_k: int = Field(default=6, ge=1, le=20)


class KnowledgeChunk(BaseModel):
    """A section-aware chunk indexed in BM25 and dense FAISS stores."""

    chunk_id: str
    doc_id: str
    kb_version: str
    title: str
    source_org: str
    source_type: str
    source_url: str
    license: str
    publication_date: str
    pmcid: str | None = None
    pmid: str | None = None
    doi: str | None = None
    specialty: str
    condition_tags: list[str] = Field(default_factory=list)
    modality: str
    section_heading: str
    text: str
    text_sha256: str


class RetrievalCandidate(BaseModel):
    """Candidate chunk scored across sparse, dense, RRF, and rerank stages."""

    chunk: KnowledgeChunk
    bm25_score: float | None = None
    bm25_rank: int | None = None
    dense_score: float | None = None
    dense_rank: int | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None


class SourceCitation(BaseModel):
    """Verified, auditable source citation attached to explanation claims."""

    citation_id: str  # e.g., "S1"
    chunk_id: str
    doc_id: str
    title: str
    source_org: str
    source_url: str
    license: str
    publication_date: str
    pmcid: str | None = None
    doi: str | None = None
    section: str
    specialty: str
    condition_tags: list[str] = Field(default_factory=list)
    modality: str
    snippet: str
    bm25_score: float | None = None
    dense_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None


class FindingExplanationItem(BaseModel):
    """Grounded explanation for a single model-flagged finding."""

    label_id: str
    display_name: str
    score: float = Field(..., ge=0.0, le=1.0)
    score_type: ScoreType
    is_calibrated: bool
    threshold: float | None = None
    above_threshold: bool = False
    summary: str
    clinical_significance: str
    attribution_interpretation: str | None = None
    citation_ids: list[str] = Field(default_factory=list)
    evidence_status: EvidenceStatus = "supported"


class RetrievalTrace(BaseModel):
    """Operational trace of the Hybrid RAG retrieval & reranking stages."""

    queries: list[str] = Field(default_factory=list)
    filters_applied: dict[str, Any] = Field(default_factory=dict)
    retrieval_mode: str
    sparse_backend: str
    dense_backend: str
    reranker_backend: str
    embedding_model: str
    reranker_model: str
    bm25_hits: int = 0
    dense_hits: int = 0
    rrf_candidates: int = 0
    reranked_count: int = 0
    top_evidence_score: float | None = None
    abstained_reason: str | None = None
    latency_ms: float = 0.0


class CitationValidationReport(BaseModel):
    """Runtime validation metrics for citations and safety phrasing."""

    total_citations_emitted: int = 0
    valid_citations: int = 0
    stripped_invalid_citations: list[str] = Field(default_factory=list)
    citation_accuracy: float = 1.0
    flagged_unsupported_claims: list[str] = Field(default_factory=list)
    unsupported_claim_rate: float = 0.0


class StructuredFindingExplanation(BaseModel):
    """Strict structured output item validated against GroqCloud JSON Schema decoding."""

    model_config = ConfigDict(extra="forbid")

    label_id: str = Field(..., min_length=1, max_length=100)
    summary: str = Field(..., min_length=1, max_length=1200)
    clinical_significance: str = Field(..., min_length=1, max_length=1000)
    attribution_interpretation: str | None = Field(default=None, max_length=600)
    citation_ids: list[str] = Field(..., max_length=8)
    evidence_status: EvidenceStatus


class StructuredClinicalExplanationPayload(BaseModel):
    """Consolidated single-call structured output schema for an entire assessment."""

    model_config = ConfigDict(extra="forbid")

    clinical_summary: str = Field(..., min_length=1, max_length=1500)
    overall_clinical_significance: str = Field(..., min_length=1, max_length=1200)
    explainability_interpretation: str = Field(..., min_length=1, max_length=1000)
    uncertainty_and_limitations: list[str] = Field(..., max_length=12)
    finding_explanations: list[StructuredFindingExplanation] = Field(..., max_length=15)


def build_strict_explanation_json_schema() -> dict[str, Any]:
    """Return a GroqCloud-compatible strict JSON Schema (every field required, no extra keys)."""
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "clinical_summary": {"type": "string"},
            "overall_clinical_significance": {"type": "string"},
            "explainability_interpretation": {"type": "string"},
            "uncertainty_and_limitations": {
                "type": "array",
                "items": {"type": "string"},
            },
            "finding_explanations": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "label_id": {"type": "string"},
                        "summary": {"type": "string"},
                        "clinical_significance": {"type": "string"},
                        "attribution_interpretation": {"type": ["string", "null"]},
                        "citation_ids": {
                            "type": "array",
                            "items": {"type": "string"},
                        },
                        "evidence_status": {
                            "type": "string",
                            "enum": ["supported", "limited_evidence", "abstained"],
                        },
                    },
                    "required": [
                        "label_id",
                        "summary",
                        "clinical_significance",
                        "attribution_interpretation",
                        "citation_ids",
                        "evidence_status",
                    ],
                },
            },
        },
        "required": [
            "clinical_summary",
            "overall_clinical_significance",
            "explainability_interpretation",
            "uncertainty_and_limitations",
            "finding_explanations",
        ],
    }


class ClinicalExplanationResponse(BaseModel):
    """Validated, structured clinical explanation response."""

    model_config = ConfigDict(protected_namespaces=())

    explanation_id: str
    assessment_id: str | None = None
    specialty: SpecialtyName
    modality: str
    model_name: str
    model_version: str
    primary_prediction: str
    probability_display: float
    is_calibrated: bool
    score_type: ScoreType
    threshold: float | None = None
    clinical_summary: str
    finding_explanations: list[FindingExplanationItem] = Field(default_factory=list)
    overall_clinical_significance: str
    explainability_interpretation: str
    uncertainty_and_limitations: list[str] = Field(default_factory=list)
    supporting_references: list[SourceCitation] = Field(default_factory=list)
    physician_review_status: str = "pending_physician_review"
    generation_mode: GenerationMode
    abstained: bool = False
    llm_provider: str = "none"
    llm_model: str | None = None
    token_usage: dict[str, int] | None = None
    synthetic_demo_only: bool = True
    cache_hit: bool = False
    kb_version: str = "unknown"
    safety_notices: list[str] = Field(default_factory=list)
    citation_validation: CitationValidationReport = Field(default_factory=CitationValidationReport)
    retrieval_trace: RetrievalTrace
    created_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
