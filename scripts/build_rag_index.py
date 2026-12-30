"""Build or incrementally update persistent BM25 and FAISS indexes for MediXAI Hybrid RAG.

Usage:
    python scripts/build_rag_index.py
    python scripts/build_rag_index.py --embedding-model BAAI/bge-small-en-v1.5 --no-incremental
    python scripts/build_rag_index.py --skip-dense
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
API_ROOT = REPO_ROOT / "apps" / "api"
if str(API_ROOT) not in sys.path:
    sys.path.insert(0, str(API_ROOT))

# Keep HuggingFace model cache on D: (or user-configured HF_HOME) instead of filling C:
if "HF_HOME" not in os.environ:
    default_hf = REPO_ROOT / "data" / "rag_cache" / "hf"
    default_hf.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(default_hf)

from app.rag.engine import ClinicalExplanationEngine  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Build persistent Hybrid RAG indexes.")
    parser.add_argument(
        "--kb-dir",
        type=Path,
        default=REPO_ROOT / "knowledge_base" / "medical_kb",
        help="Path to curated medical KB directory.",
    )
    parser.add_argument(
        "--index-dir",
        type=Path,
        default=REPO_ROOT / "knowledge_base" / "index",
        help="Output path for persistent BM25 + FAISS indexes.",
    )
    parser.add_argument(
        "--embedding-model",
        type=str,
        default="BAAI/bge-small-en-v1.5",
        help="SentenceTransformers embedding model name (interchangeable).",
    )
    parser.add_argument(
        "--reranker-model",
        type=str,
        default="BAAI/bge-reranker-base",
        help="Cross-encoder reranker model name (stored in manifest).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Inference device (cpu or cuda).",
    )
    parser.add_argument(
        "--skip-dense",
        action="store_true",
        help="Build BM25 sparse index only (for ultra-low-memory hosts).",
    )
    parser.add_argument(
        "--no-incremental",
        action="store_true",
        help="Rebuild ignoring previous document hash manifest.",
    )
    args = parser.parse_args()

    engine = ClinicalExplanationEngine(
        kb_dir=args.kb_dir,
        index_dir=args.index_dir,
        embedding_model=args.embedding_model,
        reranker_model=args.reranker_model,
        enable_dense=not args.skip_dense,
        enable_reranker=False,  # Reranker is query-time only
        device=args.device,
        allow_tfidf_fallback=False,
    )
    manifest = engine.build_and_persist_indexes(incremental=not args.no_incremental)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
