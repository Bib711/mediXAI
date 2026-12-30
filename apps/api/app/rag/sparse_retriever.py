"""Persistent BM25 sparse keyword retriever using rank-bm25 (zero pickle)."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable

from app.rag.schemas import KnowledgeChunk, RetrievalCandidate

_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9\-/]*")
_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
        "have", "in", "is", "it", "may", "of", "on", "or", "that", "the",
        "their", "this", "to", "was", "were", "will", "with", "can", "into",
        "more", "most", "other", "than", "then", "them", "these", "those",
    }
)


def tokenize_medical_text(text: str) -> list[str]:
    """Tokenize preserving clinical acronyms/codes (1AVB, STTC, LVH, KL-4, ECG, TB)."""
    tokens: list[str] = []
    for raw in _TOKEN_RE.findall(str(text or "")):
        low = raw.lower()
        if low in _STOPWORDS or len(low) < 2:
            continue
        tokens.append(low)
        if "-" in low:
            for part in low.split("-"):
                if len(part) >= 2 and part not in _STOPWORDS:
                    tokens.append(part)
    return tokens


def chunk_matches_filters(
    chunk: KnowledgeChunk,
    *,
    specialty: str | None = None,
    modality: str | None = None,
    condition_tags: Iterable[str] | None = None,
    strict_conditions: bool = False,
) -> bool:
    """Apply specialty, modality, and optional condition-tag metadata filters."""
    if specialty and chunk.specialty.lower() != specialty.strip().lower():
        return False
    if modality:
        norm_mod = modality.strip().lower()
        if chunk.modality.lower() not in {norm_mod, "general"}:
            return False
    if strict_conditions and condition_tags:
        wanted = {t.strip().lower() for t in condition_tags if t and t.strip()}
        if wanted:
            have = {t.strip().lower() for t in chunk.condition_tags}
            if not (wanted & have):
                return False
    return True


def _build_searchable_text(chunk: KnowledgeChunk) -> str:
    tags = " ".join(chunk.condition_tags)
    return f"{chunk.title} {chunk.section_heading} {tags} {chunk.specialty} {chunk.modality} {chunk.text}"


class BM25Retriever:
    """Persistent, JSON-serialized BM25 sparse retriever backed by ``rank-bm25``."""

    def __init__(self, chunks: list[KnowledgeChunk] | None = None) -> None:
        self._chunks: list[KnowledgeChunk] = list(chunks or [])
        self._tokenized: list[list[str]] = []
        self._bm25 = None
        self.backend_name = "rank_bm25_okapi"
        if self._chunks:
            self._build_index()

    def _build_index(self) -> None:
        from rank_bm25 import BM25Okapi

        self._tokenized = [tokenize_medical_text(_build_searchable_text(c)) for c in self._chunks]
        self._bm25 = BM25Okapi(self._tokenized)

    @property
    def chunks(self) -> list[KnowledgeChunk]:
        return self._chunks

    def save(self, index_dir: Path) -> Path:
        index_dir.mkdir(parents=True, exist_ok=True)
        out_path = index_dir / "bm25_index.json"
        payload = {
            "backend": self.backend_name,
            "chunk_count": len(self._chunks),
            "tokenized_corpus": self._tokenized,
        }
        out_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        return out_path

    @classmethod
    def load(cls, index_dir: Path, chunks: list[KnowledgeChunk]) -> "BM25Retriever":
        from rank_bm25 import BM25Okapi

        path = index_dir / "bm25_index.json"
        instance = cls()
        instance._chunks = list(chunks)
        if path.is_file():
            payload = json.loads(path.read_text(encoding="utf-8"))
            tokenized = payload.get("tokenized_corpus")
            if isinstance(tokenized, list) and len(tokenized) == len(chunks):
                instance._tokenized = tokenized
                instance._bm25 = BM25Okapi(tokenized)
                return instance
        if chunks:
            instance._build_index()
        return instance

    def search(
        self,
        query: str,
        *,
        top_k: int = 12,
        specialty: str | None = None,
        modality: str | None = None,
        condition_tags: Iterable[str] | None = None,
    ) -> list[RetrievalCandidate]:
        """Run BM25 scoring with metadata filtering (relaxed fallback if modality too narrow)."""
        if not self._chunks or self._bm25 is None:
            return []
        q_tokens = tokenize_medical_text(query)
        if not q_tokens:
            return []

        raw_scores = self._bm25.get_scores(q_tokens)

        # Prefer specialty + modality match; if zero hits pass modality filter, widen within specialty.
        cond_list = list(condition_tags or [])
        indices = [
            i
            for i, c in enumerate(self._chunks)
            if chunk_matches_filters(c, specialty=specialty, modality=modality, condition_tags=cond_list)
        ]
        if not indices and modality:
            indices = [
                i
                for i, c in enumerate(self._chunks)
                if chunk_matches_filters(c, specialty=specialty, modality=None)
            ]
        if not indices and specialty:
            # Do not leak cross-specialty noise unless caller explicitly omitted specialty
            return []

        wanted_tags = {t.strip().lower() for t in cond_list if t and t.strip()}
        scored: list[tuple[float, int]] = []
        for idx in indices:
            score = float(raw_scores[idx])
            if score <= 0.0:
                continue
            # Light deterministic bonus when canonical condition tag matches metadata
            if wanted_tags:
                chunk_tags = {t.strip().lower() for t in self._chunks[idx].condition_tags}
                if wanted_tags & chunk_tags:
                    score += 0.35
            scored.append((score, idx))

        scored.sort(key=lambda pair: (-pair[0], self._chunks[pair[1]].chunk_id))
        return [
            RetrievalCandidate(
                chunk=self._chunks[idx],
                bm25_score=round(score, 6),
                bm25_rank=rank,
            )
            for rank, (score, idx) in enumerate(scored[:top_k], start=1)
        ]
