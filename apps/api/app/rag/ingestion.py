"""Document ingestion, cleaning, section-aware chunking, deduplication & incremental manifest."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from app.rag.sanitizer import sanitize_untrusted_passage
from app.rag.schemas import KnowledgeChunk

REQUIRED_DOC_FIELDS = (
    "doc_id",
    "title",
    "source_org",
    "source_url",
    "license",
    "publication_date",
    "specialty",
    "condition_tags",
    "modality",
    "sections",
)

# Conservative word limits suited to BGE 512-token context windows.
DEFAULT_MAX_CHUNK_WORDS = 220
DEFAULT_OVERLAP_WORDS = 35
MIN_CHUNK_WORDS = 18


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _clean_text(text: str) -> str:
    cleaned = str(text or "").replace("\r\n", "\n").replace("\r", "\n")
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return sanitize_untrusted_passage(cleaned, max_length=10_000)


def _split_into_sentences(text: str) -> list[str]:
    """Lightweight sentence splitter safe for medical decimals and abbreviations."""
    protected = re.sub(
        r"\b(e\.g|i\.e|vs|Dr|Fig|Ref|al|approx|no)\.",
        r"\1<DOT>",
        text,
        flags=re.IGNORECASE,
    )
    raw = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])", protected)
    return [s.replace("<DOT>", ".").strip() for s in raw if s.strip()]


def chunk_section(
    heading: str,
    text: str,
    *,
    max_words: int = DEFAULT_MAX_CHUNK_WORDS,
    overlap_words: int = DEFAULT_OVERLAP_WORDS,
) -> list[str]:
    """Split a single section into overlapping sentence-aligned chunks."""
    cleaned = _clean_text(text)
    if not cleaned:
        return []
    words = cleaned.split()
    if len(words) <= max_words:
        return [cleaned] if len(words) >= MIN_CHUNK_WORDS else []

    sentences = _split_into_sentences(cleaned)
    chunks: list[str] = []
    current_sents: list[str] = []
    current_count = 0

    for sent in sentences:
        sent_words = sent.split()
        if not sent_words:
            continue
        # Handle unusually long single sentence without breaking
        if len(sent_words) > max_words:
            if current_sents:
                chunks.append(" ".join(current_sents))
                current_sents = []
                current_count = 0
            step = max(1, max_words - overlap_words)
            for i in range(0, len(sent_words), step):
                sub = " ".join(sent_words[i : i + max_words])
                if len(sub.split()) >= MIN_CHUNK_WORDS:
                    chunks.append(sub)
            continue

        if current_count + len(sent_words) > max_words and current_sents:
            chunks.append(" ".join(current_sents))
            # Keep trailing overlap sentences up to overlap_words
            overlap_sents: list[str] = []
            ov_count = 0
            for prev in reversed(current_sents):
                pw = len(prev.split())
                if ov_count + pw > overlap_words and overlap_sents:
                    break
                overlap_sents.insert(0, prev)
                ov_count += pw
            current_sents = overlap_sents
            current_count = ov_count

        current_sents.append(sent)
        current_count += len(sent_words)

    if current_sents:
        tail = " ".join(current_sents)
        if len(tail.split()) >= MIN_CHUNK_WORDS or not chunks:
            chunks.append(tail)

    return chunks


def _validate_document_record(doc: dict[str, Any], path: Path) -> None:
    missing = [f for f in REQUIRED_DOC_FIELDS if f not in doc or doc[f] in (None, "")]
    if missing:
        raise ValueError(f"KB document '{path.name}' missing required fields: {missing}")
    url = str(doc["source_url"]).strip()
    if not (url.startswith("https://") or url.startswith("http://")):
        raise ValueError(f"KB document '{path.name}' has invalid source_url: {url}")
    if not isinstance(doc["sections"], list) or len(doc["sections"]) == 0:
        raise ValueError(f"KB document '{path.name}' must define at least one section.")


def load_markdown_document(path: Path, kb_version: str) -> dict[str, Any]:
    """Parse an optional YAML-frontmatter Markdown document into a structured KB dict."""
    raw = path.read_text(encoding="utf-8")
    meta: dict[str, Any] = {}
    body = raw
    if raw.startswith("---\n"):
        parts = raw.split("\n---\n", 1)
        if len(parts) == 2:
            import yaml

            parsed = yaml.safe_load(parts[0][4:]) or {}
            if isinstance(parsed, dict):
                meta = parsed
            body = parts[1]

    sections: list[dict[str, str]] = []
    heading = "Overview"
    buf: list[str] = []
    for line in body.splitlines():
        if line.startswith("## ") or line.startswith("### "):
            if buf:
                text = "\n".join(buf).strip()
                if text:
                    sections.append({"heading": heading, "text": text})
                buf = []
            heading = line.lstrip("#").strip()
        else:
            buf.append(line)
    if buf:
        text = "\n".join(buf).strip()
        if text:
            sections.append({"heading": heading, "text": text})

    return {
        "doc_id": meta.get("doc_id") or path.stem,
        "kb_version": str(meta.get("kb_version") or kb_version),
        "title": meta.get("title") or path.stem.replace("_", " ").title(),
        "source_org": meta.get("source_org") or "",
        "source_type": meta.get("source_type") or "markdown_reference",
        "source_url": meta.get("source_url") or "",
        "license": meta.get("license") or "",
        "publication_date": str(meta.get("publication_date") or ""),
        "specialty": str(meta.get("specialty") or "").strip().lower(),
        "condition_tags": list(meta.get("condition_tags") or []),
        "modality": str(meta.get("modality") or "").strip().lower(),
        "sections": sections,
    }


def ingest_knowledge_base(
    kb_dir: Path,
    *,
    max_chunk_words: int = DEFAULT_MAX_CHUNK_WORDS,
    overlap_words: int = DEFAULT_OVERLAP_WORDS,
    existing_doc_hashes: dict[str, str] | None = None,
) -> tuple[list[KnowledgeChunk], dict[str, Any]]:
    """Ingest JSON/Markdown KB docs with section-aware chunking and deduplication.

    Returns ``(chunks, stats)`` where ``stats`` tracks document hashes, duplicate
    counts, and incremental change detection (`added`, `modified`, `unchanged`, `removed`).
    """
    docs_dir = kb_dir / "docs" if (kb_dir / "docs").is_dir() else kb_dir
    if not docs_dir.is_dir():
        raise FileNotFoundError(f"Knowledge base directory not found: {docs_dir}")

    manifest_path = kb_dir / "kb_manifest.json"
    kb_version = "1.0.0"
    if manifest_path.is_file():
        try:
            kb_version = str(json.loads(manifest_path.read_text(encoding="utf-8")).get("kb_version") or kb_version)
        except Exception:
            pass

    source_files = sorted(
        list(docs_dir.glob("*.json")) + list(docs_dir.glob("*.md"))
    )

    chunks: list[KnowledgeChunk] = []
    seen_doc_ids: set[str] = set()
    seen_chunk_hashes: set[str] = set()
    doc_hashes: dict[str, str] = {}
    duplicate_chunks_skipped = 0
    duplicate_docs_skipped = 0
    by_specialty: dict[str, int] = {}

    for path in source_files:
        if path.name == "kb_manifest.json":
            continue
        if path.suffix.lower() == ".json":
            doc = json.loads(path.read_text(encoding="utf-8"))
        else:
            doc = load_markdown_document(path, kb_version)

        _validate_document_record(doc, path)
        doc_id = str(doc["doc_id"]).strip()
        if doc_id in seen_doc_ids:
            duplicate_docs_skipped += 1
            continue
        seen_doc_ids.add(doc_id)

        full_body = "\n\n".join(
            f"{s.get('heading', '')}\n{s.get('text', '')}" for s in doc["sections"]
        )
        doc_hash = str(doc.get("content_sha256") or _sha256_text(full_body))
        doc_hashes[doc_id] = doc_hash

        specialty = str(doc["specialty"]).strip().lower()
        modality = str(doc["modality"]).strip().lower()
        cond_tags = [str(t).strip() for t in doc.get("condition_tags", []) if str(t).strip()]
        doc_kb_ver = str(doc.get("kb_version") or kb_version)

        for sec_idx, sec in enumerate(doc["sections"]):
            heading = str(sec.get("heading") or "Overview").strip()
            sec_text = str(sec.get("text") or "").strip()
            if not sec_text:
                continue
            pieces = chunk_section(
                heading,
                sec_text,
                max_words=max_chunk_words,
                overlap_words=overlap_words,
            )
            for piece_idx, piece in enumerate(pieces):
                # Prepend concise title + section context for stronger retrieval semantics
                contextual_text = f"{doc['title']} — {heading}: {piece}"
                piece_hash = _sha256_text(re.sub(r"\s+", " ", contextual_text.lower()).strip())
                if piece_hash in seen_chunk_hashes:
                    duplicate_chunks_skipped += 1
                    continue
                seen_chunk_hashes.add(piece_hash)

                chunk_id = f"{doc_id}__s{sec_idx:02d}_c{piece_idx:02d}"
                chunks.append(
                    KnowledgeChunk(
                        chunk_id=chunk_id,
                        doc_id=doc_id,
                        kb_version=doc_kb_ver,
                        title=str(doc["title"]).strip(),
                        source_org=str(doc["source_org"]).strip(),
                        source_type=str(doc.get("source_type") or "reference"),
                        source_url=str(doc["source_url"]).strip(),
                        license=str(doc["license"]).strip(),
                        publication_date=str(doc["publication_date"]).strip(),
                        pmcid=doc.get("pmcid"),
                        pmid=doc.get("pmid"),
                        doi=doc.get("doi"),
                        specialty=specialty,
                        condition_tags=cond_tags,
                        modality=modality,
                        section_heading=heading,
                        text=piece,
                        text_sha256=piece_hash,
                    )
                )
                by_specialty[specialty] = by_specialty.get(specialty, 0) + 1

    prev = existing_doc_hashes or {}
    added = sorted(d for d in doc_hashes if d not in prev)
    removed = sorted(d for d in prev if d not in doc_hashes)
    modified = sorted(d for d in doc_hashes if d in prev and prev[d] != doc_hashes[d])
    unchanged = sorted(d for d in doc_hashes if d in prev and prev[d] == doc_hashes[d])

    stats: dict[str, Any] = {
        "kb_version": kb_version,
        "document_count": len(doc_hashes),
        "chunk_count": len(chunks),
        "chunks_by_specialty": by_specialty,
        "duplicate_docs_skipped": duplicate_docs_skipped,
        "duplicate_chunks_skipped": duplicate_chunks_skipped,
        "doc_hashes": doc_hashes,
        "incremental_diff": {
            "added": added,
            "modified": modified,
            "unchanged": unchanged,
            "removed": removed,
        },
    }
    return chunks, stats
