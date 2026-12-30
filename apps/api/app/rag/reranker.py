"""Interchangeable cross-encoder reranker (default: BAAI/bge-reranker-base)."""
from __future__ import annotations

import logging
import math
import threading
from typing import Protocol

from app.rag.schemas import RetrievalCandidate

logger = logging.getLogger("medixai")


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-min(x, 60.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(x, -60.0))
    return z / (1.0 + z)


class RerankerBackend(Protocol):
    model_name: str
    backend_id: str

    def score_pairs(self, pairs: list[tuple[str, str]]) -> list[float]: ...


class CrossEncoderBackend:
    """Lazy-loaded CPU/GPU CrossEncoder backend via ``sentence-transformers``."""

    def __init__(self, model_name: str = "BAAI/bge-reranker-base", *, device: str = "cpu") -> None:
        self.model_name = model_name
        self.backend_id = "cross_encoder"
        self._device = device
        self._model = None
        self._lock = threading.Lock()

    def _get_model(self):
        if self._model is None:
            with self._lock:
                if self._model is None:
                    from sentence_transformers import CrossEncoder

                    logger.info("Loading RAG reranker model '%s' on %s", self.model_name, self._device)
                    self._model = CrossEncoder(self.model_name, device=self._device, max_length=512)
        return self._model

    def score_pairs(self, pairs: list[tuple[str, str]]) -> list[float]:
        if not pairs:
            return []
        model = self._get_model()
        raw = model.predict(pairs, batch_size=16, show_progress_bar=False)
        return [float(x) for x in raw]


class CrossEncoderReranker:
    """Applies cross-encoder reranking with clean toggle & RRF passthrough fallback."""

    def __init__(
        self,
        *,
        model_name: str = "BAAI/bge-reranker-base",
        device: str = "cpu",
        enabled: bool = True,
        backend: RerankerBackend | None = None,
    ) -> None:
        self.model_name = model_name
        self.enabled = enabled
        self._device = device
        self._backend: RerankerBackend = backend or CrossEncoderBackend(model_name, device=device)
        self.last_backend_name = "disabled_rrf_passthrough" if not enabled else "cross_encoder"

    def rerank(
        self,
        query: str,
        candidates: list[RetrievalCandidate],
        *,
        top_k: int = 6,
    ) -> list[RetrievalCandidate]:
        if not candidates:
            return []
        if not self.enabled:
            self.last_backend_name = "disabled_rrf_passthrough"
            return candidates[:top_k]

        pairs = [
            (query, f"{c.chunk.title} — {c.chunk.section_heading}: {c.chunk.text}")
            for c in candidates
        ]
        try:
            raw_scores = self._backend.score_pairs(pairs)
            reranked: list[RetrievalCandidate] = []
            for cand, raw in zip(candidates, raw_scores):
                # Normalize logits into (0, 1) only if model emits unbounded logits (bge-reranker)
                prob = raw if (0.0 <= raw <= 1.0 and self._backend.backend_id != "cross_encoder") else _sigmoid(raw)
                reranked.append(cand.model_copy(update={"rerank_score": round(float(prob), 6)}))
            reranked.sort(
                key=lambda c: (
                    -(c.rerank_score or 0.0),
                    -(c.rrf_score or 0.0),
                    c.chunk.chunk_id,
                )
            )
            self.last_backend_name = f"{self._backend.backend_id}:{self.model_name}"
            return reranked[:top_k]
        except Exception as exc:
            logger.warning(
                "Cross-encoder reranker unavailable (%s); preserving RRF ranking.",
                exc,
            )
            self.last_backend_name = "unavailable_rrf_passthrough"
            return candidates[:top_k]
