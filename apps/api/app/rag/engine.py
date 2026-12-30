"""Shared singleton Hybrid RAG ClinicalExplanationEngine for all MediXAI specialties."""
from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
from pathlib import Path
from typing import Any

from app.core.config import get_settings
from app.rag.cache import ExplanationTTLCache
from app.rag.dense_retriever import DenseRetriever, EmbeddingBackend
from app.rag.generator import (
    build_citations,
    generate_abstained_response,
    generate_with_llm_or_fallback,
    has_sufficient_evidence,
)
from app.rag.ingestion import ingest_knowledge_base
from app.rag.llm_client import ConfigurableLLMClient
from app.rag.query_builder import build_retrieval_queries, normalize_modality
from app.rag.rank_fusion import reciprocal_rank_fusion
from app.rag.reranker import CrossEncoderReranker, RerankerBackend
from app.rag.sanitizer import sanitize_clinical_context
from app.rag.schemas import (
    AttributionItem,
    ClinicalExplanationRequest,
    ClinicalExplanationResponse,
    FlaggedFindingInput,
    KnowledgeChunk,
    RetrievalCandidate,
    RetrievalTrace,
    RetrieveRequest,
    SourceCitation,
)
from app.rag.sparse_retriever import BM25Retriever

logger = logging.getLogger("medixai")

_API_ROOT = Path(__file__).resolve().parents[2]


class ClinicalExplanationEngine:
    """Shared Hybrid RAG engine loaded once and reused across every specialty."""

    def __init__(
        self,
        *,
        kb_dir: Path,
        index_dir: Path,
        embedding_model: str = "BAAI/bge-small-en-v1.5",
        reranker_model: str = "BAAI/bge-reranker-base",
        enable_dense: bool = True,
        enable_reranker: bool = True,
        rrf_k: int = 60,
        sparse_top_k: int = 12,
        dense_top_k: int = 12,
        rerank_top_k: int = 6,
        device: str = "cpu",
        llm_client: ConfigurableLLMClient | None = None,
        embedding_backend: EmbeddingBackend | None = None,
        reranker_backend: RerankerBackend | None = None,
        cache_ttl_seconds: int = 3600,
        allow_tfidf_fallback: bool = True,
    ) -> None:
        self.kb_dir = Path(kb_dir)
        self.index_dir = Path(index_dir)
        self.embedding_model = embedding_model
        self.reranker_model = reranker_model
        self.enable_dense = enable_dense
        self.enable_reranker = enable_reranker
        self.rrf_k = rrf_k
        self.sparse_top_k = sparse_top_k
        self.dense_top_k = dense_top_k
        self.rerank_top_k = rerank_top_k
        self.device = device
        self._allow_tfidf_fallback = allow_tfidf_fallback
        self._embedding_backend = embedding_backend
        self._reranker_backend = reranker_backend

        self._llm_client = llm_client or ConfigurableLLMClient(provider="none")
        self._cache = ExplanationTTLCache(max_entries=256, ttl_seconds=cache_ttl_seconds)

        self._lock = threading.Lock()
        self._initialized = False
        self.kb_version = "0.0.0"
        self.chunks: list[KnowledgeChunk] = []
        self._bm25: BM25Retriever | None = None
        self._dense: DenseRetriever | None = None
        self._reranker: CrossEncoderReranker | None = None
        self.document_count = 0
        self.chunks_by_specialty: dict[str, int] = {}

    def ensure_initialized(self) -> None:
        """Lazy thread-safe load of KB chunks, BM25 index, FAISS index, and reranker."""
        if self._initialized:
            return
        with self._lock:
            if self._initialized:
                return
            self._load_indexes()
            self._initialized = True

    def _load_indexes(self) -> None:
        chunks_file = self.index_dir / "chunks.json"
        meta_file = self.index_dir / "index_manifest.json"

        if chunks_file.is_file() and meta_file.is_file():
            raw_chunks = json.loads(chunks_file.read_text(encoding="utf-8"))
            self.chunks = [KnowledgeChunk(**c) for c in raw_chunks]
            manifest = json.loads(meta_file.read_text(encoding="utf-8"))
            self.kb_version = str(manifest.get("kb_version") or "1.0.0")
            self.document_count = int(manifest.get("document_count") or 0)
            self.chunks_by_specialty = dict(manifest.get("chunks_by_specialty") or {})
            self._bm25 = BM25Retriever.load(self.index_dir, self.chunks)
        elif self.kb_dir.is_dir():
            chunks, stats = ingest_knowledge_base(self.kb_dir)
            self.chunks = chunks
            self.kb_version = str(stats["kb_version"])
            self.document_count = int(stats["document_count"])
            self.chunks_by_specialty = dict(stats["chunks_by_specialty"])
            self._bm25 = BM25Retriever(self.chunks)
        else:
            logger.warning("Medical KB directory not found at %s; RAG will abstain.", self.kb_dir)
            self.chunks = []
            self._bm25 = BM25Retriever([])

        if self.enable_dense and self.chunks:
            self._dense = DenseRetriever.load(
                self.index_dir,
                self.chunks,
                embedding_model=self.embedding_model,
                device=self.device,
                backend=self._embedding_backend,
                allow_tfidf_fallback=self._allow_tfidf_fallback,
            )
        else:
            self._dense = None

        self._reranker = CrossEncoderReranker(
            model_name=self.reranker_model,
            device=self.device,
            enabled=self.enable_reranker,
            backend=self._reranker_backend,
        )

    def build_and_persist_indexes(self, *, incremental: bool = True) -> dict[str, Any]:
        """Build (or incrementally update) persistent BM25 + FAISS indexes."""
        existing_hashes: dict[str, str] = {}
        manifest_path = self.index_dir / "index_manifest.json"
        if incremental and manifest_path.is_file():
            try:
                old_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                existing_hashes = dict(old_manifest.get("doc_hashes") or {})
            except Exception:
                existing_hashes = {}

        chunks, stats = ingest_knowledge_base(
            self.kb_dir,
            existing_doc_hashes=existing_hashes,
        )
        self.index_dir.mkdir(parents=True, exist_ok=True)
        diff = stats["incremental_diff"]
        index_changed = bool(diff["added"] or diff["modified"] or diff["removed"]) or not (
            self.index_dir / "bm25_index.json"
        ).is_file()

        # Persist canonical chunks JSON (zero pickle)
        (self.index_dir / "chunks.json").write_text(
            json.dumps([c.model_dump() for c in chunks], ensure_ascii=False),
            encoding="utf-8",
        )

        bm25 = BM25Retriever(chunks)
        bm25.save(self.index_dir)

        dense_info: dict[str, Any] = {"dense_backend": "disabled"}
        if self.enable_dense and chunks:
            dense = DenseRetriever(
                embedding_model=self.embedding_model,
                device=self.device,
                backend=self._embedding_backend,
            )
            dense_info = dense.build(chunks, allow_tfidf_fallback=self._allow_tfidf_fallback)
            dense.save(self.index_dir)
            self._dense = dense

        manifest = {
            "kb_version": stats["kb_version"],
            "document_count": stats["document_count"],
            "chunk_count": stats["chunk_count"],
            "chunks_by_specialty": stats["chunks_by_specialty"],
            "duplicate_docs_skipped": stats["duplicate_docs_skipped"],
            "duplicate_chunks_skipped": stats["duplicate_chunks_skipped"],
            "incremental_diff": diff,
            "index_changed": index_changed,
            "doc_hashes": stats["doc_hashes"],
            "sparse_backend": bm25.backend_name,
            "dense_info": dense_info,
            "embedding_model": self.embedding_model,
            "reranker_model": self.reranker_model,
        }
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        with self._lock:
            self.chunks = chunks
            self.kb_version = str(stats["kb_version"])
            self.document_count = int(stats["document_count"])
            self.chunks_by_specialty = dict(stats["chunks_by_specialty"])
            self._bm25 = bm25
            self._initialized = True
            self._cache.clear()
        return manifest

    def retrieve_only(self, req: RetrieveRequest) -> tuple[list[SourceCitation], RetrievalTrace]:
        """Execute a single retrieval pipeline mode (used by diagnostic API & evaluation)."""
        self.ensure_initialized()
        t0 = time.perf_counter()
        norm_mod = normalize_modality(req.modality, req.specialty) if (req.modality and req.specialty) else req.modality

        sparse_hits: list[RetrievalCandidate] = []
        dense_hits: list[RetrievalCandidate] = []
        fused: list[RetrievalCandidate] = []
        final: list[RetrievalCandidate] = []

        if req.mode in {"bm25", "hybrid_rrf", "hybrid_rrf_rerank"} and self._bm25 is not None:
            sparse_hits = self._bm25.search(
                req.query,
                top_k=max(self.sparse_top_k, req.top_k),
                specialty=req.specialty,
                modality=norm_mod,
                condition_tags=req.condition_tags,
            )

        if req.mode in {"dense", "hybrid_rrf", "hybrid_rrf_rerank"} and self._dense is not None:
            dense_hits = self._dense.search(
                req.query,
                top_k=max(self.dense_top_k, req.top_k),
                specialty=req.specialty,
                modality=norm_mod,
                condition_tags=req.condition_tags,
            )

        if req.mode == "bm25":
            final = sparse_hits[: req.top_k]
            reranker_backend = "not_used"
        elif req.mode == "dense":
            final = dense_hits[: req.top_k]
            reranker_backend = "not_used"
        elif req.mode == "hybrid_rrf":
            fused = reciprocal_rank_fusion(
                sparse_hits,
                dense_hits,
                rrf_k=self.rrf_k,
                top_n=max(req.top_k * 2, 16),
            )
            final = fused[: req.top_k]
            reranker_backend = "disabled_rrf_passthrough"
        else:
            fused = reciprocal_rank_fusion(
                sparse_hits,
                dense_hits,
                rrf_k=self.rrf_k,
                top_n=max(req.top_k * 3, 18),
            )
            if self._reranker is not None:
                final = self._reranker.rerank(req.query, fused, top_k=req.top_k)
                reranker_backend = self._reranker.last_backend_name
            else:
                final = fused[: req.top_k]
                reranker_backend = "disabled_rrf_passthrough"

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        trace = RetrievalTrace(
            queries=[req.query],
            filters_applied={
                "specialty": req.specialty,
                "modality": norm_mod,
                "condition_tags": req.condition_tags,
            },
            retrieval_mode=req.mode,
            sparse_backend=self._bm25.backend_name if self._bm25 else "disabled",
            dense_backend=self._dense.backend_name if self._dense else "disabled",
            reranker_backend=reranker_backend,
            embedding_model=self.embedding_model,
            reranker_model=self.reranker_model,
            bm25_hits=len(sparse_hits),
            dense_hits=len(dense_hits),
            rrf_candidates=len(fused),
            reranked_count=len(final),
            top_evidence_score=(
                final[0].rerank_score
                if final and final[0].rerank_score is not None
                else (final[0].rrf_score if final else None)
            ),
            latency_ms=elapsed_ms,
        )
        return build_citations(final), trace

    def _run_multi_query_retrieval(
        self,
        request: ClinicalExplanationRequest,
    ) -> tuple[list[RetrievalCandidate], RetrievalTrace]:
        queries, filters = build_retrieval_queries(request)
        specialty = str(filters.get("specialty") or request.specialty)
        modality = str(filters.get("modality") or "")
        condition_tags = list(filters.get("condition_tags") or [])  # type: ignore[arg-type]

        t0 = time.perf_counter()
        best_sparse: dict[str, RetrievalCandidate] = {}
        best_dense: dict[str, RetrievalCandidate] = {}

        for q in queries:
            if self._bm25 is not None:
                for c in self._bm25.search(
                    q,
                    top_k=self.sparse_top_k,
                    specialty=specialty,
                    modality=modality,
                    condition_tags=condition_tags,
                ):
                    prev = best_sparse.get(c.chunk.chunk_id)
                    if prev is None or (c.bm25_score or 0.0) > (prev.bm25_score or 0.0):
                        best_sparse[c.chunk.chunk_id] = c
            if self._dense is not None:
                for c in self._dense.search(
                    q,
                    top_k=self.dense_top_k,
                    specialty=specialty,
                    modality=modality,
                    condition_tags=condition_tags,
                ):
                    prev = best_dense.get(c.chunk.chunk_id)
                    if prev is None or (c.dense_score or 0.0) > (prev.dense_score or 0.0):
                        best_dense[c.chunk.chunk_id] = c

        sparse_ranked = sorted(
            best_sparse.values(),
            key=lambda c: (-(c.bm25_score or 0.0), c.chunk.chunk_id),
        )[: max(self.sparse_top_k, 16)]
        dense_ranked = sorted(
            best_dense.values(),
            key=lambda c: (-(c.dense_score or 0.0), c.chunk.chunk_id),
        )[: max(self.dense_top_k, 16)]

        fused = reciprocal_rank_fusion(
            sparse_ranked,
            dense_ranked,
            rrf_k=self.rrf_k,
            top_n=max(self.rerank_top_k * 3, 18),
        )

        # Combine queries for cross-encoder scoring
        combined_query = " | ".join(queries[:3])
        if self._reranker is not None and fused:
            reranked = self._reranker.rerank(
                combined_query, fused, top_k=self.rerank_top_k
            )
            reranker_backend = self._reranker.last_backend_name
            reranker_actually_scored = reranked[0].rerank_score is not None if reranked else False
        else:
            reranked = fused[: self.rerank_top_k]
            reranker_backend = "disabled_rrf_passthrough"
            reranker_actually_scored = False

        # Cap per-document diversity (max 2 chunks from same doc when alternatives exist)
        diversified: list[RetrievalCandidate] = []
        per_doc: dict[str, int] = {}
        overflow: list[RetrievalCandidate] = []
        for cand in reranked:
            count = per_doc.get(cand.chunk.doc_id, 0)
            if count < 2:
                diversified.append(cand)
                per_doc[cand.chunk.doc_id] = count + 1
            else:
                overflow.append(cand)
        if len(diversified) < self.rerank_top_k:
            diversified.extend(overflow[: self.rerank_top_k - len(diversified)])

        ok, top_score, abstain_reason = has_sufficient_evidence(
            diversified,
            reranker_active=reranker_actually_scored,
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        mode_label = (
            "hybrid_rrf_rerank"
            if (self._dense is not None and reranker_actually_scored)
            else ("hybrid_rrf" if self._dense is not None else "bm25_only")
        )
        trace = RetrievalTrace(
            queries=queries,
            filters_applied=filters,
            retrieval_mode=mode_label,
            sparse_backend=self._bm25.backend_name if self._bm25 else "disabled",
            dense_backend=self._dense.backend_name if self._dense else "disabled",
            reranker_backend=reranker_backend,
            embedding_model=self.embedding_model,
            reranker_model=self.reranker_model,
            bm25_hits=len(sparse_ranked),
            dense_hits=len(dense_ranked),
            rrf_candidates=len(fused),
            reranked_count=len(diversified),
            top_evidence_score=top_score,
            abstained_reason=abstain_reason if not ok else None,
            latency_ms=elapsed_ms,
        )
        return (diversified if ok else []), trace

    def _build_cache_key(self, request: ClinicalExplanationRequest) -> str:
        safe_ctx = sanitize_clinical_context(request.clinical_context)
        return self._cache.build_key(
            {
                "kb_version": self.kb_version,
                "embedding_model": self.embedding_model,
                "reranker_model": self.reranker_model if self.enable_reranker else "off",
                "llm_provider": self._llm_client.provider if self._llm_client.is_configured else "none",
                "llm_model": self._llm_client.active_model if self._llm_client.is_configured else "none",
                "specialty": request.specialty,
                "modality": request.modality,
                "model_name": request.model_name,
                "model_version": request.model_version,
                "primary_prediction": request.primary_prediction,
                "probability_display": round(request.probability_display, 4),
                "is_calibrated": request.is_calibrated,
                "threshold": round(request.threshold, 4) if request.threshold is not None else None,
                "findings": [f.model_dump() for f in request.findings],
                "attributions": [a.model_dump() for a in request.attributions],
                "visual_explanations": [v.model_dump() for v in request.visual_explanations],
                "clinical_context": safe_ctx,
            }
        )

    async def explain(self, request: ClinicalExplanationRequest) -> ClinicalExplanationResponse:
        """Run Hybrid RAG retrieval, evidence gating, grounded generation & validation."""
        self.ensure_initialized()
        cache_key = self._build_cache_key(request)
        if not request.force_refresh:
            cached = self._cache.get(cache_key)
            if cached is not None:
                return cached.model_copy(update={"cache_hit": True})

        candidates, trace = await asyncio.to_thread(self._run_multi_query_retrieval, request)
        if not candidates:
            response = generate_abstained_response(
                request, trace, kb_version=self.kb_version
            )
            self._cache.set(cache_key, response)
            return response

        citations = build_citations(candidates)
        response = await generate_with_llm_or_fallback(
            request,
            citations,
            trace,
            llm_client=self._llm_client,
            kb_version=self.kb_version,
        )
        self._cache.set(cache_key, response)
        return response

    def build_request_from_assessment(self, assessment: Any) -> ClinicalExplanationRequest:
        """Convert a persisted SQLAlchemy ``Assessment`` into a de-identified RAG request."""
        specialty = str(assessment.specialty or "cardiology").strip().lower()
        input_type = str(assessment.input_type or "clinical").strip().lower()
        modality_map = {
            ("cardiology", "clinical"): "clinical",
            ("cardiology", "ecg"): "ecg",
            ("pulmonology", "image"): "chest_xray",
            ("osteology", "image"): "bone_xray",
            ("neurology", "image"): "brain_mri",
        }
        modality = modality_map.get((specialty, input_type), input_type)

        raw_prob = float(assessment.probability or 0.0)
        # Normalize legacy percentage values (>1.0) into [0, 1]
        prob_unit = raw_prob / 100.0 if raw_prob > 1.0 else raw_prob
        prob_unit = max(0.0, min(1.0, prob_unit))

        is_calibrated = specialty == "cardiology" or (specialty == "pulmonology")
        score_type = "calibrated_probability" if is_calibrated else "uncalibrated_score"

        # Extract per-finding scores safely
        findings: list[FlaggedFindingInput] = []
        raw_probs = assessment.class_probabilities or {}
        thr = float(assessment.flag_threshold) if assessment.flag_threshold is not None else None
        if isinstance(raw_probs, dict):
            for label_key, val in list(raw_probs.items())[:15]:
                try:
                    fv = float(val)
                except (TypeError, ValueError):
                    continue
                unit_v = fv / 100.0 if fv > 1.0 else fv
                unit_v = max(0.0, min(1.0, unit_v))
                # Map label_id safely
                lbl_id = str(label_key).strip()
                if specialty == "cardiology" and input_type == "clinical":
                    is_pos = "disease" in lbl_id.lower() and "no_" not in lbl_id.lower()
                    lbl_id = "heart_disease" if is_pos else "no_heart_disease"
                elif specialty == "osteology":
                    lower_k = lbl_id.lower()
                    if "kl grade" in lower_k or "osteoarthritis" in lower_k:
                        lbl_id = "knee_oa"
                    elif "tumor" in lower_k or "lesion" in lower_k:
                        lbl_id = "bone_tumor"
                    else:
                        lbl_id = "fracture"
                findings.append(
                    FlaggedFindingInput(
                        label_id=lbl_id,
                        display_name=str(label_key).replace("_", " "),
                        score=round(unit_v, 4),
                        threshold=round(thr, 4) if thr is not None else None,
                        above_threshold=(unit_v >= thr) if thr is not None else (int(assessment.prediction_class or 0) == 1),
                        is_calibrated=is_calibrated,
                        score_type=score_type,  # type: ignore[arg-type]
                    )
                )

        attributions: list[AttributionItem] = []
        if getattr(assessment, "explanation", None) and assessment.explanation.feature_contributions:
            for fc in assessment.explanation.feature_contributions[:10]:
                if isinstance(fc, dict):
                    try:
                        attributions.append(
                            AttributionItem(
                                feature=str(fc.get("feature") or "feature"),
                                display_name=str(fc.get("display_name") or fc.get("feature") or "feature"),
                                value=float(fc.get("value") or 0.0),
                                direction=str(fc.get("direction") or "neutral")
                                if str(fc.get("direction") or "") in {"positive", "negative", "neutral"}
                                else "neutral",  # type: ignore[arg-type]
                            )
                        )
                    except (TypeError, ValueError):
                        continue

        model_ver = (
            assessment.model_version.version_number
            if getattr(assessment, "model_version", None)
            else "unknown"
        )
        safe_ctx = sanitize_clinical_context(assessment.input_summary)
        return ClinicalExplanationRequest(
            assessment_id=assessment.assessment_id,
            specialty=specialty,  # type: ignore[arg-type]
            modality=modality,
            model_name=f"{specialty.title()} {input_type.upper()} Model",
            model_version=model_ver,
            model_limitations=[
                "Academic clinical decision-support prototype; not approved for autonomous diagnosis.",
            ],
            primary_prediction=str(assessment.prediction or "Assessment"),
            probability_display=round(prob_unit, 4),
            is_calibrated=is_calibrated,
            score_type=score_type,  # type: ignore[arg-type]
            threshold=round(thr, 4) if thr is not None else None,
            low_confidence_flag=bool(assessment.low_confidence_flag),
            findings=findings,
            attributions=attributions,
            clinical_context=safe_ctx,
        )

    def health_status(self) -> dict[str, Any]:
        self.ensure_initialized()
        return {
            "enabled": True,
            "kb_version": self.kb_version,
            "document_count": self.document_count,
            "chunk_count": len(self.chunks),
            "chunks_by_specialty": self.chunks_by_specialty,
            "sparse_backend": self._bm25.backend_name if self._bm25 else "disabled",
            "dense_backend": self._dense.backend_name if self._dense else "disabled",
            "embedding_model": self.embedding_model,
            "reranker_enabled": self.enable_reranker,
            "reranker_model": self.reranker_model,
            "llm_provider": self._llm_client.provider if self._llm_client.is_configured else "none",
            "llm_model": self._llm_client.active_model if self._llm_client.is_configured else None,
            "max_prompt_tokens": self._llm_client.max_prompt_tokens,
            "max_completion_tokens": self._llm_client.max_completion_tokens,
            "synthetic_demo_only": self._llm_client.synthetic_demo_only,
            "cache": self._cache.stats(),
        }


_engine_singleton: ClinicalExplanationEngine | None = None
_engine_lock = threading.Lock()


def get_explanation_engine() -> ClinicalExplanationEngine:
    """Return the shared singleton ``ClinicalExplanationEngine`` configured from env."""
    global _engine_singleton
    if _engine_singleton is None:
        with _engine_lock:
            if _engine_singleton is None:
                settings = get_settings()
                kb_dir = (_API_ROOT / settings.rag_kb_dir).resolve()
                index_dir = (_API_ROOT / settings.rag_index_dir).resolve()
                llm_client = ConfigurableLLMClient(
                    provider=settings.rag_llm_provider,
                    groq_api_key=settings.groq_api_key,
                    groq_model=settings.groq_model,
                    api_key=settings.rag_llm_api_key,
                    base_url=settings.rag_llm_base_url,
                    model=settings.rag_llm_model,
                    timeout_seconds=settings.rag_llm_timeout_seconds,
                    max_prompt_tokens=settings.rag_max_prompt_tokens,
                    max_completion_tokens=settings.rag_max_completion_tokens,
                    max_retries=settings.rag_max_retries,
                    synthetic_demo_only=settings.rag_synthetic_demo_only,
                    allow_external_in_production=settings.rag_allow_external_llm_in_prod,
                    is_production=settings.is_production,
                )
                _engine_singleton = ClinicalExplanationEngine(
                    kb_dir=kb_dir,
                    index_dir=index_dir,
                    embedding_model=settings.rag_embedding_model,
                    reranker_model=settings.rag_reranker_model,
                    enable_dense=settings.rag_enable_dense,
                    enable_reranker=settings.rag_enable_reranker,
                    rrf_k=settings.rag_rrf_k,
                    sparse_top_k=settings.rag_sparse_top_k,
                    dense_top_k=settings.rag_dense_top_k,
                    rerank_top_k=settings.rag_rerank_top_k,
                    device=settings.rag_device,
                    llm_client=llm_client,
                    cache_ttl_seconds=settings.rag_cache_ttl_seconds,
                )
    return _engine_singleton


def reset_explanation_engine_for_tests(engine: ClinicalExplanationEngine | None = None) -> None:
    """Allow isolated pytest suites to swap or reset the engine singleton."""
    global _engine_singleton
    with _engine_lock:
        _engine_singleton = engine
