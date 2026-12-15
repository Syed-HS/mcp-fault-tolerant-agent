from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mcp_server.fault_harness import FaultHarness, FaultMode, default_fault_harness
from mcp_server.schemas import (
    NoteCitationMatch,
    NotesSearchInput,
    NotesSearchOutput,
    ToolErrorPayload,
)

DEFAULT_NOTES_DIR = Path("data/notes")
TOKEN_RE = re.compile(r"[a-z0-9_]+")


@dataclass
class _SectionChunk:
    file_path: str
    section_heading: str
    tags: set[str]
    line_start: int
    line_end: int
    text: str


def _err(
    error_code: str,
    retryable: bool,
    repair_hint: str,
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return ToolErrorPayload(
        error_code=error_code,  # type: ignore[arg-type]
        retryable=retryable,
        repair_hint=repair_hint,
        details=details or {},
    ).model_dump()


def _tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def _parse_notes_sections(notes_dir: Path) -> list[_SectionChunk]:
    chunks: list[_SectionChunk] = []
    if not notes_dir.exists() or not notes_dir.is_dir():
        return chunks

    for md_file in sorted(notes_dir.rglob("*.md")):
        resolved = md_file.resolve()
        if notes_dir.resolve() not in resolved.parents and resolved != notes_dir.resolve():
            continue

        lines = md_file.read_text(encoding="utf-8").splitlines()
        doc_tags: set[str] = set()
        current_heading = md_file.stem
        section_start = 1
        section_lines: list[str] = []

        def flush_section(end_line_idx: int) -> None:
            if not section_lines:
                return
            body = "\n".join(section_lines).strip()
            if body:
                chunks.append(
                    _SectionChunk(
                        file_path=md_file.as_posix(),
                        section_heading=current_heading,
                        tags=set(doc_tags),
                        line_start=section_start,
                        line_end=max(section_start, end_line_idx),
                        text=body,
                    )
                )

        for idx, line in enumerate(lines, start=1):
            stripped = line.strip()
            if stripped.lower().startswith("tags:"):
                raw_tags = stripped.split(":", 1)[1]
                doc_tags.update(t.strip().lower() for t in raw_tags.split(",") if t.strip())

            heading_match = re.match(r"^#{1,6}\s+(.+)$", stripped)
            if heading_match:
                flush_section(idx - 1)
                current_heading = heading_match.group(1).strip()
                section_start = idx
                section_lines = [line]
            else:
                if not section_lines:
                    section_start = idx
                section_lines.append(line)

        flush_section(len(lines))

    return chunks


def _keyword_score(query_tokens: list[str], chunk_tokens: list[str]) -> float:
    if not query_tokens or not chunk_tokens:
        return 0.0
    token_set = set(chunk_tokens)
    hits = sum(1 for tok in query_tokens if tok in token_set)
    freq_bonus = sum(min(chunk_tokens.count(tok), 3) * 0.15 for tok in set(query_tokens))
    return round((hits / len(query_tokens)) + freq_bonus, 4)


def _semantic_score(query_tokens: list[str], chunk_tokens: list[str]) -> float:
    """
    Lightweight cosine similarity over term-frequency vectors (zero external model
    dependency required, deterministic across CPU/EC2).
    """
    if not query_tokens or not chunk_tokens:
        return 0.0
    q_counts: dict[str, float] = {}
    for t in query_tokens:
        q_counts[t] = q_counts.get(t, 0.0) + 1.0
    c_counts: dict[str, float] = {}
    for t in chunk_tokens:
        c_counts[t] = c_counts.get(t, 0.0) + 1.0

    vocab = set(q_counts) | set(c_counts)
    dot = sum(q_counts.get(w, 0.0) * c_counts.get(w, 0.0) for w in vocab)
    q_norm = math.sqrt(sum(v * v for v in q_counts.values()))
    c_norm = math.sqrt(sum(v * v for v in c_counts.values()))
    if q_norm == 0.0 or c_norm == 0.0:
        return 0.0
    return round(dot / (q_norm * c_norm), 4)


def search_research_notes(
    payload: NotesSearchInput | dict[str, Any],
    notes_dir: Path = DEFAULT_NOTES_DIR,
    harness: FaultHarness = default_fault_harness,
) -> dict[str, Any]:
    try:
        req = payload if isinstance(payload, NotesSearchInput) else NotesSearchInput.model_validate(payload)
    except Exception as exc:
        return _err(
            error_code="invalid_argument",
            retryable=False,
            repair_hint="Provide query (non-empty str), top_k (1..20), mode ('keyword'|'semantic'|'hybrid'), and optional tag_filter.",
            details={"validation_error": str(exc)},
        )

    injected: FaultMode | None = harness.should_inject(
        tool_name="search_research_notes",
        target_id=req.query[:60],
    )
    if injected == "empty_result":
        return _err(
            error_code="empty_result",
            retryable=True,
            repair_hint="No matching notes found; broaden query keywords (e.g., 'blur', 'escalation', 'grading', 'audit') or remove tag_filter.",
            details={"query": req.query, "mode": req.mode, "injected": True},
        )

    chunks = _parse_notes_sections(notes_dir)
    if not chunks:
        return _err(
            error_code="missing_file",
            retryable=False,
            repair_hint="No Markdown research notes found in data/notes/; add .md protocol files and retry.",
            details={"notes_dir": str(notes_dir)},
        )

    if req.tag_filter:
        tag_norm = req.tag_filter.strip().lower()
        chunks = [c for c in chunks if tag_norm in c.tags]

    query_tokens = _tokenize(req.query)
    scored: list[tuple[float, _SectionChunk]] = []

    for chunk in chunks:
        c_tokens = _tokenize(f"{chunk.section_heading} {chunk.text}")
        kw = _keyword_score(query_tokens, c_tokens)
        sem = _semantic_score(query_tokens, c_tokens)

        if req.mode == "keyword":
            score = kw
        elif req.mode == "semantic":
            score = sem
        else:
            score = round(0.6 * kw + 0.4 * sem, 4)

        if score > 0.0:
            scored.append((score, chunk))

    scored.sort(key=lambda item: item[0], reverse=True)
    top_matches = scored[: req.top_k]

    if not top_matches:
        return _err(
            error_code="empty_result",
            retryable=True,
            repair_hint=(
                "Query returned 0 matches. Try broader terms like 'blur', 'quality', 'escalation', "
                "'referral', or 'audit', or clear tag_filter."
            ),
            details={"query": req.query, "mode": req.mode, "tag_filter": req.tag_filter},
        )

    matches = [
        NoteCitationMatch(
            file_path=ch.file_path,
            section_heading=ch.section_heading,
            line_start=ch.line_start,
            line_end=ch.line_end,
            score=sc,
            snippet=ch.text[:280],
        )
        for sc, ch in top_matches
    ]

    return NotesSearchOutput(matches=matches).model_dump()
