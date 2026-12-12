"""Phase 3 & 6: Verbatim span and citation post-verification."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

CITATION_RE = re.compile(r"\[([^\]\n]{3,120})\]")
QUOTED_SPAN_RE = re.compile(r"[\"“]([^\"”\n]{12,400})[\"”]")


def normalize_for_match(text: str) -> str:
    """Normalize whitespace, curly quotes, and punctuation for robust substring checking."""
    text = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    text = re.sub(r"\s+", " ", text).strip().lower()
    return text


def extract_citations(answer: str) -> list[str]:
    """Extract bracketed [Work, Section, Chapter] citations from an answer, ignoring numeric indices/years."""
    cites: list[str] = []
    for m in CITATION_RE.finditer(answer):
        inner = m.group(1).strip()
        if not any(ch.isalpha() for ch in inner):
            continue
        cites.append(inner)
    return cites


def extract_quoted_spans(answer: str) -> list[str]:
    """Extract quoted text spans expected to appear verbatim in retrieved chunks."""
    return [m.group(1).strip() for m in QUOTED_SPAN_RE.finditer(answer)]


def span_in_chunks(span: str, retrieved_chunks: list[dict[str, Any]]) -> bool:
    """Verify whether a quoted span appears verbatim in any retrieved original chunk text."""
    norm_span = normalize_for_match(span)
    if len(norm_span.split()) < 3:
        return True
    for ch in retrieved_chunks:
        # Only verify against original chunks (not summaries alone)
        if ch.get("level", "chunk") != "chunk":
            continue
        if norm_span in normalize_for_match(ch.get("text", "")):
            return True
    return False


def citation_matches_chunks(citation: str, retrieved_chunks: list[dict[str, Any]]) -> bool:
    """Verify that the cited work (and optional section/chunk_id) belongs to retrieved chunks."""
    low = normalize_for_match(citation)
    for ch in retrieved_chunks:
        if ch.get("level", "chunk") != "chunk":
            continue
        work = normalize_for_match(ch.get("work", ""))
        chunk_id = normalize_for_match(ch.get("chunk_id", ""))
        if (work and work in low) or (chunk_id and chunk_id in low):
            return True
    return False


def verify_answer(
    answer: str,
    retrieved_chunks: list[dict[str, Any]],
    refusal_phrase: str = "not found in the provided texts",
    require_span: bool = True,
) -> dict[str, Any]:
    """Verify every cited source and quoted span against the retrieved original chunks."""
    low_ans = answer.lower()
    if refusal_phrase in low_ans:
        return {
            "verified": True,
            "is_abstention": True,
            "citations": [],
            "invalid_citations": [],
            "quoted_spans": [],
            "missing_spans": [],
        }

    citations = extract_citations(answer)
    invalid_citations = [c for c in citations if not citation_matches_chunks(c, retrieved_chunks)]
    quoted_spans = extract_quoted_spans(answer)
    missing_spans = [s for s in quoted_spans if not span_in_chunks(s, retrieved_chunks)]

    has_citation = len(citations) > 0 and len(invalid_citations) == 0
    has_valid_span = (not require_span or len(quoted_spans) > 0) and len(missing_spans) == 0
    return {
        "verified": bool(has_citation and has_valid_span),
        "is_abstention": False,
        "citations": citations,
        "invalid_citations": invalid_citations,
        "quoted_spans": quoted_spans,
        "missing_spans": missing_spans,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--answer", required=True)
    parser.add_argument("--chunks-json", required=True, help="Path to JSON file containing retrieved chunk dicts.")
    args = parser.parse_args()
    chunks = json.loads(Path(args.chunks_json).read_text(encoding="utf-8"))
    print(json.dumps(verify_answer(args.answer, chunks), indent=2))


if __name__ == "__main__":
    main()
