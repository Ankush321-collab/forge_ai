"""End-to-end corpus ingestion pipeline for Phase 1."""

from __future__ import annotations

from pathlib import Path

from forgeai.documents.chunker import chunk_units
from forgeai.documents.extractor import ExtractedUnit, extract_corpus
from forgeai.documents.retriever import HybridRetriever
from forgeai.llm import LLMProvider
from forgeai.schemas.documents import (
    ChunkManifest,
    ChunkRecord,
    DocumentRecord,
    ExtractionWarning,
    SourceInventory,
)


def index_corpus(
    source_dir: Path,
    output_dir: Path,
    chunk_size: int = 700,
    chunk_overlap: int = 100,
    provider: LLMProvider | None = None,
    lexical_weight: float = 0.4,
    vector_weight: float = 0.6,
) -> tuple[SourceInventory, ChunkManifest, HybridRetriever]:
    """Extract, chunk, index, and persist source inventory and chunk manifest."""
    output_dir.mkdir(parents=True, exist_ok=True)
    extracted_docs = extract_corpus(source_dir)

    records: list[DocumentRecord] = []
    all_warnings: list[ExtractionWarning] = []
    all_chunks: list[ChunkRecord] = []

    for ext_doc in extracted_docs:
        all_warnings.extend(ext_doc.warnings)
        doc_chunks: list[ChunkRecord] = []
        if ext_doc.units:
            doc_chunks = chunk_units(
                ext_doc.units,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
        rec = ext_doc.record.model_copy(update={"chunk_count": len(doc_chunks)})
        records.append(rec)
        all_chunks.extend(doc_chunks)

    indexed_files = sum(1 for r in records if r.status == "indexed")
    inventory = SourceInventory(
        source_dir=str(source_dir),
        total_files=len(records),
        indexed_files=indexed_files,
        total_chunks=len(all_chunks),
        documents=records,
        warnings=all_warnings,
    )
    manifest = ChunkManifest(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        total_chunks=len(all_chunks),
        chunks=all_chunks,
    )

    retriever = HybridRetriever.build(
        chunks=all_chunks,
        provider=provider,
        lexical_weight=lexical_weight,
        vector_weight=vector_weight,
    )

    (output_dir / "source_inventory.json").write_text(
        inventory.model_dump_json(indent=2), encoding="utf-8"
    )
    (output_dir / "chunk_manifest.json").write_text(
        manifest.model_dump_json(indent=2), encoding="utf-8"
    )
    retriever.save(output_dir)

    return inventory, manifest, retriever


def extract_units_preview(source_dir: Path) -> list[ExtractedUnit]:
    """Return extracted units without persisting artifacts (helper for quick inspection)."""
    units: list[ExtractedUnit] = []
    for doc in extract_corpus(source_dir):
        units.extend(doc.units)
    return units
