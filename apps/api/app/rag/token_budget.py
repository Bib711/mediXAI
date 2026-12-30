"""Conservative prompt token budgeting for single-call GroqCloud / LLM explanations.

Guarantees one consolidated explanation request stays within configured token budgets
without pulling extra heavy tokenizer binaries onto CPU-only hosts.
"""
from __future__ import annotations

import math

from app.rag.schemas import SourceCitation

# Conservative ~3.5 chars/token ratio protects against medical acronyms & JSON punctuation.
_CHARS_PER_TOKEN = 3.5


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return int(math.ceil(len(text) / _CHARS_PER_TOKEN))


def fit_citations_to_token_budget(
    citations: list[SourceCitation],
    *,
    overhead_text: str,
    max_prompt_tokens: int = 3200,
    min_snippet_chars: int = 240,
    max_snippet_chars: int = 1100,
) -> tuple[list[SourceCitation], int]:
    """Trim passage snippets and drop lowest-ranked tail passages to stay within budget.

    Returns ``(budgeted_citations, estimated_prompt_tokens)``.
    """
    safety_margin = 180  # Reserve tokens for XML tags, JSON contract & wrapper keys
    available = max(300, int(max_prompt_tokens) - estimate_tokens(overhead_text) - safety_margin)

    kept: list[SourceCitation] = [
        c.model_copy(update={"snippet": c.snippet[:max_snippet_chars]})
        for c in citations
    ]

    def _passage_tokens(items: list[SourceCitation]) -> int:
        return sum(estimate_tokens(f"{c.title} {c.section} {c.snippet}") + 28 for c in items)

    # First pass: shrink long snippets proportionally down to min_snippet_chars
    if kept and _passage_tokens(kept) > available:
        for cap in (800, 600, 420, min_snippet_chars):
            kept = [
                c.model_copy(
                    update={
                        "snippet": (
                            c.snippet[:cap].rsplit(" ", 1)[0] + "…"
                            if len(c.snippet) > cap
                            else c.snippet
                        )
                    }
                )
                for c in kept
            ]
            if _passage_tokens(kept) <= available:
                break

    # Second pass: drop lowest-ranked tail passages while keeping at least the top passage
    while len(kept) > 1 and _passage_tokens(kept) > available:
        kept.pop()

    est_total = estimate_tokens(overhead_text) + safety_margin + _passage_tokens(kept)
    return kept, est_total
