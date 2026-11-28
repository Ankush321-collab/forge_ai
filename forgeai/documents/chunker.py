"""Deterministic source-traceable text chunker."""

from __future__ import annotations

from forgeai.documents.extractor import ExtractedUnit
from forgeai.schemas.documents import ChunkRecord


def _sanitize_loc(loc: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in loc)
    return cleaned[:32] or "loc"


def chunk_units(
    units: list[ExtractedUnit],
    chunk_size: int = 700,
    chunk_overlap: int = 100,
) -> list[ChunkRecord]:
    """Split extracted units into overlapping chunks preserving source coordinates."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and < chunk_size")

    chunks: list[ChunkRecord] = []
    step = chunk_size - chunk_overlap

    for unit in units:
        text = unit.text.strip()
        if not text:
            continue

        loc_tag = _sanitize_loc(unit.location)
        if len(text) <= chunk_size:
            chunk_id = f"{unit.document_id}:{loc_tag}:c1"
            chunks.append(
                ChunkRecord(
                    chunk_id=chunk_id,
                    document_id=unit.document_id,
                    file_path=unit.file_path,
                    source_type=unit.source_type,
                    location=unit.location,
                    page=unit.page,
                    section=unit.section,
                    row_start=unit.row_start,
                    row_end=unit.row_end,
                    char_start=0,
                    char_end=len(text),
                    text=text,
                    metadata={"unit_location": unit.location},
                )
            )
            continue

        idx = 0
        c_num = 1
        n = len(text)
        while idx < n:
            end = min(idx + chunk_size, n)
            # Prefer breaking on whitespace/newline near boundary if not at end
            if end < n:
                ws = max(text.rfind("\n", idx + step // 2, end), text.rfind(" ", idx + step // 2, end))
                if ws > idx:
                    end = ws

            segment = text[idx:end].strip()
            if segment:
                chunk_id = f"{unit.document_id}:{loc_tag}:c{c_num}"
                chunks.append(
                    ChunkRecord(
                        chunk_id=chunk_id,
                        document_id=unit.document_id,
                        file_path=unit.file_path,
                        source_type=unit.source_type,
                        location=unit.location,
                        page=unit.page,
                        section=unit.section,
                        row_start=unit.row_start,
                        row_end=unit.row_end,
                        char_start=idx,
                        char_end=end,
                        text=segment,
                        metadata={"unit_location": unit.location},
                    )
                )
                c_num += 1

            if end >= n:
                break
            next_idx = max(idx + 1, end - chunk_overlap)
            idx = next_idx

    return chunks
