"""Reciprocal Rank Fusion (RRF) for combining sparse BM25 and dense FAISS rankings."""
from __future__ import annotations

from app.rag.schemas import RetrievalCandidate


def reciprocal_rank_fusion(
    sparse_results: list[RetrievalCandidate],
    dense_results: list[RetrievalCandidate],
    *,
    rrf_k: int = 60,
    sparse_weight: float = 1.0,
    dense_weight: float = 1.0,
    top_n: int = 20,
) -> list[RetrievalCandidate]:
    """Fuse ranked lists using weighted Reciprocal Rank Fusion.

    ``RRF(d) = sum_r w_r / (k + rank_r(d))`` where ranks are 1-indexed.
    Preserves individual sparse/dense ranks and raw scores for full auditability.
    """
    if rrf_k <= 0:
        raise ValueError("rrf_k must be positive.")

    merged: dict[str, RetrievalCandidate] = {}
    scores: dict[str, float] = {}

    for rank, cand in enumerate(sparse_results, start=1):
        cid = cand.chunk.chunk_id
        scores[cid] = scores.get(cid, 0.0) + sparse_weight / (rrf_k + rank)
        merged[cid] = cand.model_copy(update={"bm25_rank": rank})

    for rank, cand in enumerate(dense_results, start=1):
        cid = cand.chunk.chunk_id
        scores[cid] = scores.get(cid, 0.0) + dense_weight / (rrf_k + rank)
        if cid in merged:
            merged[cid] = merged[cid].model_copy(
                update={"dense_score": cand.dense_score, "dense_rank": rank}
            )
        else:
            merged[cid] = cand.model_copy(update={"dense_rank": rank})

    fused: list[RetrievalCandidate] = []
    for cid, cand in merged.items():
        fused.append(cand.model_copy(update={"rrf_score": round(scores[cid], 6)}))

    fused.sort(
        key=lambda c: (
            -(c.rrf_score or 0.0),
            -(c.dense_score or 0.0),
            -(c.bm25_score or 0.0),
            c.chunk.chunk_id,
        )
    )
    return fused[:top_n]
