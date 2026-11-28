"""Unit and reliability tests for Phase 1 extraction, warnings, chunking, and retrieval."""

from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest
from docx import Document as DocxDocument
from typer.testing import CliRunner

from forgeai.cli import app
from forgeai.documents.pipeline import index_corpus
from forgeai.documents.retriever import HybridRetriever
from forgeai.llm import MockLLMProvider

cli_runner = CliRunner()


def _build_fixture_corpus(corpus_dir: Path) -> None:
    corpus_dir.mkdir(parents=True, exist_ok=True)

    # 1. Multi-page PDF
    pdf_path = corpus_dir / "leave_policy.pdf"
    pdf = pymupdf.open()
    p1 = pdf.new_page()
    p1.insert_text((72, 72), "Shore Staff HR Policy Overview.\nSection 1: General conduct and attendance.")
    p2 = pdf.new_page()
    p2.insert_text((72, 72), "Annual Leave Entitlement: Shore staff receive 24 paid annual leave days per year.")
    pdf.save(str(pdf_path))
    pdf.close()

    # 2. CSV catalogue
    (corpus_dir / "spares_catalogue.csv").write_text(
        "part_no,name,stock,unit_price_usd\n"
        "SP-100,Bilge Pump Impeller,14,85.50\n"
        "SP-200,Fuel Filter Element,42,19.00\n",
        encoding="utf-8",
    )

    # 3. DOCX document
    docx = DocxDocument()
    docx.add_heading("Procurement Rules", level=1)
    docx.add_paragraph("Emergency spares under 500 USD require superintendent approval only.")
    docx.save(str(corpus_dir / "procurement.docx"))

    # 4. Markdown file + exact duplicate
    md_text = "# Overtime Policy\nShore staff overtime above 40 hours requires manager sign-off.\n"
    (corpus_dir / "overtime.md").write_text(md_text, encoding="utf-8")
    (corpus_dir / "overtime_copy.md").write_text(md_text, encoding="utf-8")

    # 5. Empty file
    (corpus_dir / "empty_notes.txt").write_text("", encoding="utf-8")

    # 6. Corrupt PDF
    (corpus_dir / "broken.pdf").write_bytes(b"NOT_A_VALID_PDF_BINARY_STREAM")

    # 7. Unsupported extension
    (corpus_dir / "archive.bin").write_bytes(b"\x00\x01\x02\x03")

    # 8. Scanned PDF without extractable text (blank/vector-only page)
    scanned_path = corpus_dir / "scanned_form.pdf"
    scanned = pymupdf.open()
    sp = scanned.new_page()
    sp.draw_rect(pymupdf.Rect(50, 50, 200, 200))
    scanned.save(str(scanned_path))
    scanned.close()


@pytest.mark.unit
@pytest.mark.reliability
def test_phase1_extraction_traceability_and_warnings(tmp_path: Path) -> None:
    corpus_dir = tmp_path / "docs"
    index_dir = tmp_path / "index"
    _build_fixture_corpus(corpus_dir)

    provider = MockLLMProvider()
    inventory, manifest, retriever = index_corpus(
        source_dir=corpus_dir,
        output_dir=index_dir,
        chunk_size=400,
        chunk_overlap=50,
        provider=provider,
    )

    assert (index_dir / "source_inventory.json").exists()
    assert (index_dir / "chunk_manifest.json").exists()
    assert (index_dir / "embeddings.npz").exists()

    by_name = {d.file_name: d for d in inventory.documents}
    assert by_name["leave_policy.pdf"].status == "indexed"
    assert by_name["leave_policy.pdf"].page_count == 2
    assert by_name["spares_catalogue.csv"].status == "indexed"
    assert by_name["spares_catalogue.csv"].row_count == 2
    assert by_name["procurement.docx"].status == "indexed"
    assert by_name["overtime_copy.md"].status == "duplicate"
    assert by_name["empty_notes.txt"].status == "empty"
    assert by_name["broken.pdf"].status == "corrupt"
    assert by_name["archive.bin"].status == "unsupported"
    assert by_name["scanned_form.pdf"].status == "scanned_no_text"

    warning_codes = {w.code for w in inventory.warnings}
    assert {"duplicate_file", "empty_file", "corrupt_file", "unsupported_extension", "scanned_no_text"} <= warning_codes

    # PDF citation maps to valid page 2
    pdf_hits = retriever.retrieve("24 paid annual leave days", top_k=3)
    assert pdf_hits
    top_pdf_chunk = retriever.get_chunk(pdf_hits[0].chunk_id)
    assert top_pdf_chunk is not None
    assert top_pdf_chunk.document_id == "leave_policy.pdf"
    assert top_pdf_chunk.page == 2

    # CSV citation maps to valid row range containing SP-100
    csv_hits = retriever.retrieve("Bilge Pump Impeller SP-100", top_k=3)
    assert csv_hits
    csv_chunk = retriever.get_chunk(csv_hits[0].chunk_id)
    assert csv_chunk is not None
    assert csv_chunk.document_id == "spares_catalogue.csv"
    assert csv_chunk.row_start == 1
    assert csv_chunk.row_end == 2
    assert "Row 1" in csv_chunk.text


@pytest.mark.unit
def test_lexical_fallback_and_persisted_reload(tmp_path: Path) -> None:
    corpus_dir = tmp_path / "docs"
    index_dir = tmp_path / "index"
    _build_fixture_corpus(corpus_dir)

    # Lexical-only build (provider=None)
    index_corpus(source_dir=corpus_dir, output_dir=index_dir, provider=None)
    reloaded = HybridRetriever.load(index_dir, provider=None)
    hits = reloaded.retrieve("superintendent approval 500 USD", top_k=2)
    assert hits
    assert hits[0].document_id == "procurement.docx"


@pytest.mark.unit
def test_cli_index_command(tmp_path: Path) -> None:
    corpus_dir = tmp_path / "docs"
    out_dir = tmp_path / "out"
    _build_fixture_corpus(corpus_dir)

    res = cli_runner.invoke(
        app,
        ["index", "--documents", str(corpus_dir), "--output", str(out_dir), "--no-embeddings"],
    )
    assert res.exit_code == 0
    assert (out_dir / "source_inventory.json").exists()
    assert (out_dir / "chunk_manifest.json").exists()
