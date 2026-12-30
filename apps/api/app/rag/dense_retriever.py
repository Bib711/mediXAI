"""Dense semantic retriever with interchangeable embedding backends and persistent FAISS index.

Defaults to ``BAAI/bge-small-en-v1.5`` (CPU-compatible, easily swapped for biomedical
models such as ``NeuML/pubmedbert-base-embeddings`` or ``pritamdeka/S-PubMedBert-MS-MARCO``
via ``MEDIXAI_RAG_EMBEDDING_MODEL``).

Gracefully falls back to explicit ``tfidf_fallback`` when ``sentence-transformers`` or
``faiss-cpu`` or model weights are unavailable — never disguising fallback vectors as BGE.
"""
from __future__ import annotations

import json
import logging
import threading
from pathlib import Path
from typing import Iterable, Protocol

import numpy as np

from app.rag.schemas import KnowledgeChunk, RetrievalCandidate
from app.rag.sparse_retriever import chunk_matches_filters

logger = logging.getLogger("medixai")

# BGE v1.5 retrieval instruction prefix for asymmetric query encoding.
_BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class EmbeddingBackend(Protocol):
    model_name: str
    backend_id: str

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...
    def embed_query(self, query: str) -> np.ndarray: ...


class SentenceTransformerBackend:
    """Lazy-loaded CPU/GPU SentenceTransformers embedding backend."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5", *, device: str = "cpu") -> None:
        self.model_name = model_name
        self.backend_id = "sentence_transformers"
        self._device = device
        self._model = None
        self._lock = threading.Lock()

    def _get_model(self):
        if self._model is None:
            with self._lock:
                if self._model is None:
                    from sentence_transformers import SentenceTransformer

                    logger.info("Loading RAG embedding model '%s' on %s", self.model_name, self._device)
                    self._model = SentenceTransformer(self.model_name, device=self._device)
        return self._model

    def _format_query(self, query: str) -> str:
        low = self.model_name.lower()
        if "bge-" in low and ("en-v1" in low or "small-en" in low or "base-en" in low or "large-en" in low):
            if not query.startswith(_BGE_QUERY_PREFIX):
                return _BGE_QUERY_PREFIX + query
        return query

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        model = self._get_model()
        vecs = model.encode(
            texts,
            batch_size=32,
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return np.asarray(vecs, dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        model = self._get_model()
        vec = model.encode(
            [self._format_query(query)],
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return np.asarray(vec, dtype=np.float32)


def _format_chunk_for_embedding(chunk: KnowledgeChunk) -> str:
    tags = ", ".join(chunk.condition_tags)
    return (
        f"Specialty: {chunk.specialty}. Modality: {chunk.modality}. "
        f"Conditions: {tags}. Title: {chunk.title}. Section: {chunk.section_heading}. "
        f"{chunk.text}"
    )


class DenseRetriever:
    """Persistent FAISS ``IndexFlatIP`` retriever with explicit TF-IDF fallback."""

    def __init__(
        self,
        *,
        embedding_model: str = "BAAI/bge-small-en-v1.5",
        device: str = "cpu",
        backend: EmbeddingBackend | None = None,
    ) -> None:
        self.embedding_model = embedding_model
        self._device = device
        self._backend: EmbeddingBackend = backend or SentenceTransformerBackend(
            embedding_model, device=device
        )
        self._chunks: list[KnowledgeChunk] = []
        self._faiss_index = None
        self._matrix: np.ndarray | None = None  # Used only when FAISS unavailable or TF-IDF fallback
        self._tfidf_vectorizer = None
        self._tfidf_matrix = None
        self.backend_name = "uninitialized"

    @property
    def is_ready(self) -> bool:
        return self._faiss_index is not None or self._matrix is not None or self._tfidf_matrix is not None

    def build(self, chunks: list[KnowledgeChunk], *, allow_tfidf_fallback: bool = True) -> dict[str, object]:
        """Encode chunks and build a FAISS ``IndexFlatIP`` inner-product index."""
        self._chunks = list(chunks)
        if not self._chunks:
            self.backend_name = "empty"
            return {"dense_backend": self.backend_name, "chunk_count": 0}

        texts = [_format_chunk_for_embedding(c) for c in self._chunks]
        try:
            import faiss

            embeddings = self._backend.embed_documents(texts)
            embeddings = np.ascontiguousarray(embeddings, dtype=np.float32)
            faiss.normalize_L2(embeddings)
            dim = int(embeddings.shape[1])
            index = faiss.IndexFlatIP(dim)
            index.add(embeddings)
            self._faiss_index = index
            self._matrix = embeddings
            self.backend_name = f"faiss_flat_ip:{self._backend.backend_id}"
            return {
                "dense_backend": self.backend_name,
                "embedding_model": self.embedding_model,
                "dimension": dim,
                "chunk_count": len(self._chunks),
            }
        except Exception as exc:
            if not allow_tfidf_fallback:
                raise
            logger.warning(
                "Dense FAISS/embedding build unavailable (%s); falling back to explicit TF-IDF cosine index.",
                exc,
            )
            self._build_tfidf_fallback(texts)
            return {
                "dense_backend": self.backend_name,
                "embedding_model": "tfidf_word_ngram_fallback",
                "fallback_reason": str(exc),
                "chunk_count": len(self._chunks),
            }

    def _build_tfidf_fallback(self, texts: list[str]) -> None:
        from sklearn.feature_extraction.text import TfidfVectorizer

        self._tfidf_vectorizer = TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
            sublinear_tf=True,
            max_features=20_000,
        )
        self._tfidf_matrix = self._tfidf_vectorizer.fit_transform(texts)
        self._faiss_index = None
        self._matrix = None
        self.backend_name = "tfidf_fallback"

    def save(self, index_dir: Path) -> dict[str, str]:
        """Persist FAISS index + metadata JSON (zero pickle)."""
        index_dir.mkdir(parents=True, exist_ok=True)
        meta_path = index_dir / "dense_meta.json"
        saved: dict[str, str] = {"meta": str(meta_path)}
        meta: dict[str, object] = {
            "backend_name": self.backend_name,
            "embedding_model": self.embedding_model,
            "chunk_ids": [c.chunk_id for c in self._chunks],
            "chunk_count": len(self._chunks),
        }

        if self._faiss_index is not None:
            import faiss

            faiss_path = index_dir / "faiss.index"
            faiss.write_index(self._faiss_index, str(faiss_path))
            meta["dimension"] = int(self._faiss_index.d)
            meta["index_file"] = faiss_path.name
            saved["faiss_index"] = str(faiss_path)

        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return saved

    @classmethod
    def load(
        cls,
        index_dir: Path,
        chunks: list[KnowledgeChunk],
        *,
        embedding_model: str = "BAAI/bge-small-en-v1.5",
        device: str = "cpu",
        backend: EmbeddingBackend | None = None,
        allow_tfidf_fallback: bool = True,
    ) -> "DenseRetriever":
        """Load persisted FAISS index matching chunk order & embedding model, or fall back cleanly."""
        retriever = cls(embedding_model=embedding_model, device=device, backend=backend)
        retriever._chunks = list(chunks)
        meta_path = index_dir / "dense_meta.json"
        faiss_path = index_dir / "faiss.index"

        if meta_path.is_file() and faiss_path.is_file() and chunks:
            try:
                import faiss

                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                saved_ids = meta.get("chunk_ids") or []
                current_ids = [c.chunk_id for c in chunks]
                if (
                    meta.get("embedding_model") == embedding_model
                    and saved_ids == current_ids
                ):
                    retriever._faiss_index = faiss.read_index(str(faiss_path))
                    retriever.backend_name = str(
                        meta.get("backend_name") or f"faiss_flat_ip:{retriever._backend.backend_id}"
                    )
                    return retriever
                logger.info(
                    "FAISS index out of sync with KB or embedding model (saved=%s, current=%s).",
                    meta.get("embedding_model"),
                    embedding_model,
                )
            except Exception as exc:
                logger.warning("Failed to load persisted FAISS index (%s).", exc)

        if allow_tfidf_fallback and chunks:
            retriever._build_tfidf_fallback([_format_chunk_for_embedding(c) for c in chunks])
        return retriever

    def search(
        self,
        query: str,
        *,
        top_k: int = 12,
        specialty: str | None = None,
        modality: str | None = None,
        condition_tags: Iterable[str] | None = None,
    ) -> list[RetrievalCandidate]:
        if not self._chunks or not self.is_ready:
            return []

        cond_list = list(condition_tags or [])
        allowed = [
            i
            for i, c in enumerate(self._chunks)
            if chunk_matches_filters(c, specialty=specialty, modality=modality, condition_tags=cond_list)
        ]
        if not allowed and modality:
            allowed = [
                i
                for i, c in enumerate(self._chunks)
                if chunk_matches_filters(c, specialty=specialty, modality=None)
            ]
        if not allowed and specialty:
            return []
        allowed_set = set(allowed)

        if self._faiss_index is not None:
            import faiss

            try:
                q_vec = self._backend.embed_query(query)
                q_vec = np.ascontiguousarray(q_vec, dtype=np.float32)
                faiss.normalize_L2(q_vec)
                search_k = min(len(self._chunks), max(top_k * 6, 48))
                sims, idxs = self._faiss_index.search(q_vec, search_k)
                candidates: list[RetrievalCandidate] = []
                for sim, idx in zip(sims[0].tolist(), idxs[0].tolist()):
                    if idx < 0 or idx not in allowed_set:
                        continue
                    candidates.append(
                        RetrievalCandidate(
                            chunk=self._chunks[idx],
                            dense_score=round(float(sim), 6),
                        )
                    )
                    if len(candidates) >= top_k:
                        break
                for rank, c in enumerate(candidates, start=1):
                    c.dense_rank = rank
                return candidates
            except Exception as exc:
                logger.warning("Dense query encoding failed (%s); using fallback if available.", exc)
                if self._tfidf_matrix is None:
                    self._build_tfidf_fallback([_format_chunk_for_embedding(c) for c in self._chunks])

        if self._tfidf_matrix is not None and self._tfidf_vectorizer is not None:
            q_tfidf = self._tfidf_vectorizer.transform([query])
            sims = (self._tfidf_matrix @ q_tfidf.T).toarray().ravel()
            scored = [(float(sims[i]), i) for i in allowed if float(sims[i]) > 0.0]
            scored.sort(key=lambda pair: (-pair[0], self._chunks[pair[1]].chunk_id))
            return [
                RetrievalCandidate(
                    chunk=self._chunks[idx],
                    dense_score=round(score, 6),
                    dense_rank=rank,
                )
                for rank, (score, idx) in enumerate(scored[:top_k], start=1)
            ]

        return []
