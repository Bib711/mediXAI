"""Reproducible Hybrid RAG evaluation benchmark for MediXAI.

Compares four retrieval pipelines on manually curated, separate relevance judgments:
1. ``bm25``              — BM25-only sparse keyword retrieval
2. ``dense``             — Dense-only semantic retrieval (FAISS + configurable embedding model)
3. ``hybrid_rrf``        — Hybrid BM25 + Dense with Reciprocal Rank Fusion
4. ``hybrid_rrf_rerank`` — Hybrid RRF + Cross-Encoder reranking

Reports real measured Recall@K, Precision@K, MRR, nDCG@K, latency, citation accuracy,
automated lexical faithfulness proxy, and unsupported claim rate — never fabricated values.

Usage:
    python scripts/evaluate_rag.py
    python scripts/evaluate_rag.py --embedding-model NeuML/pubmedbert-base-embeddings --output knowledge_base/evaluation/results_pubmedbert.json
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
from pathlib import Path
import re
import statistics
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
API_ROOT = REPO_ROOT / "apps" / "api"
if str(API_ROOT) not in sys.path:
    sys.path.insert(0, str(API_ROOT))

if "HF_HOME" not in os.environ:
    default_hf = REPO_ROOT / "data" / "rag_cache" / "hf"
    default_hf.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(default_hf)

from app.rag.engine import ClinicalExplanationEngine  # noqa: E402
from app.rag.schemas import (  # noqa: E402
    ClinicalExplanationRequest,
    FlaggedFindingInput,
    RetrieveRequest,
)


def _dcg(relevances: list[int], k: int) -> float:
    total = 0.0
    for idx, rel in enumerate(relevances[:k], start=1):
        if rel > 0:
            total += (2**rel - 1) / math.log2(idx + 1)
    return total


def _compute_metrics_for_query(
    retrieved_doc_ids: list[str],
    relevant_grades: dict[str, int],
    ks: tuple[int, ...] = (3, 5),
) -> dict[str, float]:
    # Deduplicate retrieved documents preserving rank order (document-level IR metrics)
    dedup_docs: list[str] = []
    for did in retrieved_doc_ids:
        if did not in dedup_docs:
            dedup_docs.append(did)

    rel_set = {did for did, grade in relevant_grades.items() if grade > 0}
    if not rel_set:
        return {}

    metrics: dict[str, float] = {}
    for k in ks:
        top_k = dedup_docs[:k]
        hits = sum(1 for did in top_k if did in rel_set)
        metrics[f"recall@{k}"] = hits / len(rel_set)
        metrics[f"precision@{k}"] = hits / k

    # MRR (first relevant doc rank)
    rr = 0.0
    for rank, did in enumerate(dedup_docs, start=1):
        if did in rel_set:
            rr = 1.0 / rank
            break
    metrics["mrr"] = rr

    # nDCG@5
    actual_rels = [relevant_grades.get(did, 0) for did in dedup_docs[:5]]
    ideal_rels = sorted(relevant_grades.values(), reverse=True)[:5]
    idcg = _dcg(ideal_rels, 5)
    metrics["ndcg@5"] = (_dcg(actual_rels, 5) / idcg) if idcg > 0 else 0.0
    return metrics


def _lexical_faithfulness_proxy(explanation_text: str, cited_snippets: list[str]) -> float:
    """Automated proxy: fraction of content tokens in cited reference excerpt that appear in source snippets.

    Explicitly NOT a substitute for human clinician factuality review.
    """
    stop = {
        "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
        "may", "can", "will", "not", "into", "than", "then", "also", "such", "have",
        "has", "more", "most", "when", "where", "which", "both", "model", "possible",
        "finding", "findings", "score", "scored", "threshold", "reference", "summary",
        "operating", "exceeded", "remained", "below", "calibrated", "uncalibrated",
        "probability", "potential", "clinical", "review", "physician", "clinician",
        "retrieved", "correlation", "required", "standalone", "diagnosis", "additional",
        "context", "rather", "frames", "requiring",
    }
    if not cited_snippets:
        return 1.0
    src_tokens = set(re.findall(r"[a-z0-9]{4,}", " ".join(cited_snippets).lower()))
    claim_tokens = [
        t for t in re.findall(r"[a-z0-9]{4,}", explanation_text.lower()) if t not in stop
    ]
    if not claim_tokens:
        return 1.0
    supported = sum(1 for t in claim_tokens if t in src_tokens)
    return round(supported / len(claim_tokens), 4)


def _format_markdown_table(summary: dict[str, dict[str, Any]]) -> str:
    lines = [
        "| Retrieval Mode | Recall@3 | Recall@5 | Precision@3 | Precision@5 | MRR | nDCG@5 | Median Latency (ms) | Mean Latency (ms) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for mode, m in summary.items():
        lines.append(
            f"| `{mode}` | {m['recall@3']:.4f} | {m['recall@5']:.4f} | "
            f"{m['precision@3']:.4f} | {m['precision@5']:.4f} | "
            f"{m['mrr']:.4f} | {m['ndcg@5']:.4f} | "
            f"{m['median_latency_ms']:.1f} | {m['mean_latency_ms']:.1f} |"
        )
    return "\n".join(lines)


async def _evaluate_generation_metrics(
    engine: ClinicalExplanationEngine,
    eval_queries: list[dict[str, Any]],
) -> dict[str, Any]:
    cite_accs: list[float] = []
    unsup_rates: list[float] = []
    faith_scores: list[float] = []
    abstained_count = 0

    for item in eval_queries[:8]:
        req = ClinicalExplanationRequest(
            specialty=item["specialty"],
            modality=item["modality"],
            model_name=f"Eval {item['specialty'].title()} Model",
            model_version="eval-1.0",
            primary_prediction=item["display_name"],
            probability_display=0.72,
            is_calibrated=item["specialty"] != "osteology",
            score_type="calibrated_probability" if item["specialty"] != "osteology" else "uncalibrated_score",
            threshold=0.5,
            findings=[
                FlaggedFindingInput(
                    label_id=item["label_id"],
                    display_name=item["display_name"],
                    score=0.72,
                    threshold=0.5,
                    above_threshold=True,
                    is_calibrated=item["specialty"] != "osteology",
                    score_type="calibrated_probability" if item["specialty"] != "osteology" else "uncalibrated_score",
                )
            ],
            force_refresh=True,
        )
        res = await engine.explain(req)
        cite_accs.append(res.citation_validation.citation_accuracy)
        unsup_rates.append(res.citation_validation.unsupported_claim_rate)
        if res.abstained:
            abstained_count += 1
        cite_map = {c.citation_id: c.snippet for c in res.supporting_references}
        for fi in res.finding_explanations:
            snippets = [cite_map[cid] for cid in fi.citation_ids if cid in cite_map]
            if snippets:
                faith_scores.append(_lexical_faithfulness_proxy(fi.summary, snippets))

    return {
        "queries_evaluated": len(cite_accs),
        "abstained_count": abstained_count,
        "mean_citation_accuracy": round(statistics.mean(cite_accs), 4) if cite_accs else 0.0,
        "mean_unsupported_claim_rate": round(statistics.mean(unsup_rates), 4) if unsup_rates else 0.0,
        "mean_lexical_faithfulness_proxy": round(statistics.mean(faith_scores), 4) if faith_scores else 0.0,
        "note": "Faithfulness score is an automated lexical grounding proxy, not a substitute for human physician evaluation.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark MediXAI Hybrid RAG retrieval & generation.")
    parser.add_argument(
        "--kb-dir",
        type=Path,
        default=REPO_ROOT / "knowledge_base" / "medical_kb",
    )
    parser.add_argument(
        "--index-dir",
        type=Path,
        default=REPO_ROOT / "knowledge_base" / "index",
    )
    parser.add_argument(
        "--queries",
        type=Path,
        default=REPO_ROOT / "knowledge_base" / "evaluation" / "eval_queries.json",
    )
    parser.add_argument(
        "--embedding-model",
        type=str,
        default="BAAI/bge-small-en-v1.5",
    )
    parser.add_argument(
        "--reranker-model",
        type=str,
        default="BAAI/bge-reranker-base",
    )
    parser.add_argument(
        "--disable-reranker",
        action="store_true",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "knowledge_base" / "evaluation" / "latest_benchmark.json",
    )
    args = parser.parse_args()

    eval_data = json.loads(args.queries.read_text(encoding="utf-8"))
    queries: list[dict[str, Any]] = eval_data["queries"]

    engine = ClinicalExplanationEngine(
        kb_dir=args.kb_dir,
        index_dir=args.index_dir,
        embedding_model=args.embedding_model,
        reranker_model=args.reranker_model,
        enable_dense=True,
        enable_reranker=not args.disable_reranker,
        device="cpu",
        allow_tfidf_fallback=False,
    )
    engine.ensure_initialized()

    modes = ["bm25", "dense", "hybrid_rrf"]
    if not args.disable_reranker:
        modes.append("hybrid_rrf_rerank")

    # Warm up dense + reranker once so cold-start download/load isn't skewed into query 1 latency
    print(f"Warming up backends (embedding={args.embedding_model}, reranker={args.reranker_model})...")
    warmup_req = RetrieveRequest(
        query="pneumonia chest x-ray",
        specialty="pulmonology",
        modality="chest_xray",
        mode="hybrid_rrf_rerank" if not args.disable_reranker else "hybrid_rrf",
        top_k=5,
    )
    engine.retrieve_only(warmup_req)

    summary: dict[str, dict[str, Any]] = {}
    per_query_details: dict[str, list[dict[str, Any]]] = {}

    for mode in modes:
        print(f"Evaluating mode: {mode} ({len(queries)} queries)...")
        rows: list[dict[str, float]] = []
        latencies: list[float] = []
        details: list[dict[str, Any]] = []
        for q in queries:
            req = RetrieveRequest(
                query=q["query"],
                specialty=q["specialty"],
                modality=q["modality"],
                condition_tags=q.get("condition_tags", []),
                mode=mode,  # type: ignore[arg-type]
                top_k=8,
            )
            t0 = time.perf_counter()
            refs, trace = engine.retrieve_only(req)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            latencies.append(elapsed_ms)

            retrieved_docs = [r.doc_id for r in refs]
            q_metrics = _compute_metrics_for_query(
                retrieved_docs,
                q["relevant_docs"],
                ks=(3, 5),
            )
            rows.append(q_metrics)
            details.append({
                "query_id": q["query_id"],
                "top_5_docs": list(dict.fromkeys(retrieved_docs))[:5],
                "latency_ms": round(elapsed_ms, 2),
                "metrics": {k: round(v, 4) for k, v in q_metrics.items()},
                "reranker_backend": trace.reranker_backend,
                "dense_backend": trace.dense_backend,
            })

        metric_keys = ("recall@3", "recall@5", "precision@3", "precision@5", "mrr", "ndcg@5")
        agg = {
            mk: round(statistics.mean(r[mk] for r in rows if mk in r), 4)
            for mk in metric_keys
        }
        agg["median_latency_ms"] = round(statistics.median(latencies), 2)
        agg["mean_latency_ms"] = round(statistics.mean(latencies), 2)
        agg["query_count"] = len(queries)
        summary[mode] = agg
        per_query_details[mode] = details

    gen_metrics = asyncio.run(_evaluate_generation_metrics(engine, queries))
    md_table = _format_markdown_table(summary)

    report = {
        "benchmark_version": eval_data.get("version", "1.0.0"),
        "kb_version": engine.kb_version,
        "embedding_model": args.embedding_model,
        "reranker_model": args.reranker_model if not args.disable_reranker else "disabled",
        "health_status": engine.health_status(),
        "retrieval_summary": summary,
        "generation_validation": gen_metrics,
        "markdown_table": md_table,
        "per_query_details": per_query_details,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n" + md_table + "\n")
    print("Generation validation:", json.dumps(gen_metrics, indent=2))
    print(f"Saved benchmark report to {args.output}")


if __name__ == "__main__":
    main()
