"""Document extraction with traceability and explicit warning detection."""

from __future__ import annotations

import hashlib
import json
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path

import pandas as pd
import pymupdf
from docx import Document as DocxDocument

from forgeai.schemas.documents import DocumentRecord, DocumentStatus, ExtractionWarning

SUPPORTED_EXTENSIONS = {".txt", ".md", ".markdown", ".pdf", ".docx", ".csv", ".html", ".htm", ".json", ".xlsx"}


@dataclass
class ExtractedUnit:
    """A contiguous unit of extracted text with source location metadata."""

    document_id: str
    file_path: str
    source_type: str
    location: str
    text: str
    page: int | None = None
    section: str | None = None
    row_start: int | None = None
    row_end: int | None = None


@dataclass
class ExtractedDocument:
    """Extraction outcome for a single file."""

    record: DocumentRecord
    units: list[ExtractedUnit] = field(default_factory=list)
    warnings: list[ExtractionWarning] = field(default_factory=list)


def compute_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(65536), b""):
            hasher.update(block)
    return hasher.hexdigest()


def make_document_id(rel_path: Path, seen_ids: set[str]) -> str:
    """Create a clean, unique document ID derived from relative path."""
    stem = rel_path.as_posix().replace("/", "__")
    base = "".join(ch if ch.isalnum() or ch in ("_", "-", ".") else "_" for ch in stem)
    candidate = base
    suffix = 2
    while candidate in seen_ids:
        candidate = f"{base}_{suffix}"
        suffix += 1
    seen_ids.add(candidate)
    return candidate


def _extract_text_file(path: Path, doc_id: str) -> tuple[list[ExtractedUnit], list[str]]:
    raw = path.read_bytes()
    try:
        content = raw.decode("utf-8")
    except UnicodeDecodeError:
        content = raw.decode("latin-1", errors="replace")

    if not content.strip():
        return [], ["Empty text/markdown file"]

    # Split markdown/text into logical sections by headings if present
    lines = content.splitlines(keepends=True)
    units: list[ExtractedUnit] = []
    current_section = "section_1"
    sec_num = 1
    buf: list[str] = []

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("#") and buf and "".join(buf).strip():
            units.append(
                ExtractedUnit(
                    document_id=doc_id,
                    file_path=str(path),
                    source_type=path.suffix.lstrip(".").lower() or "txt",
                    location=current_section,
                    section=current_section,
                    text="".join(buf).strip(),
                )
            )
            buf = []
            sec_num += 1
            heading = stripped.lstrip("#").strip()[:60]
            current_section = f"s{sec_num}:{heading}" if heading else f"section_{sec_num}"
        buf.append(line)

    if buf and "".join(buf).strip():
        units.append(
            ExtractedUnit(
                document_id=doc_id,
                file_path=str(path),
                source_type=path.suffix.lstrip(".").lower() or "txt",
                location=current_section,
                section=current_section,
                text="".join(buf).strip(),
            )
        )
    return units, []


def _extract_pdf_file(path: Path, doc_id: str) -> tuple[list[ExtractedUnit], int, DocumentStatus, list[str]]:
    doc = pymupdf.open(path)
    try:
        page_count = len(doc)
        if page_count == 0:
            return [], 0, "empty", ["PDF contains 0 pages"]

        units: list[ExtractedUnit] = []
        for idx in range(page_count):
            page_num = idx + 1
            text = doc[idx].get_text("text") or ""
            if text.strip():
                units.append(
                    ExtractedUnit(
                        document_id=doc_id,
                        file_path=str(path),
                        source_type="pdf",
                        location=f"p{page_num}",
                        page=page_num,
                        text=text.strip(),
                    )
                )
        if not units:
            return [], page_count, "scanned_no_text", [
                f"PDF has {page_count} page(s) with no extractable text (likely scanned image)"
            ]
        return units, page_count, "indexed", []
    finally:
        doc.close()


def _extract_docx_file(path: Path, doc_id: str) -> tuple[list[ExtractedUnit], list[str]]:
    doc = DocxDocument(str(path))
    units: list[ExtractedUnit] = []
    current_section = "s1"
    sec_idx = 1
    buf: list[str] = []

    for para in doc.paragraphs:
        text = para.text.strip()
        if not text:
            continue
        style_name = (para.style.name if para.style else "") or ""
        if style_name.lower().startswith("heading"):
            if buf:
                units.append(
                    ExtractedUnit(
                        document_id=doc_id,
                        file_path=str(path),
                        source_type="docx",
                        location=current_section,
                        section=current_section,
                        text="\n".join(buf),
                    )
                )
                buf = []
                sec_idx += 1
            current_section = f"s{sec_idx}:{text[:50]}"
        buf.append(text)

    # Also capture table rows so tabular specs in DOCX are never lost
    for t_idx, table in enumerate(doc.tables, start=1):
        rows_txt: list[str] = []
        for row in table.rows:
            cells = [c.text.strip().replace("\n", " ") for c in row.cells]
            if any(cells):
                rows_txt.append(" | ".join(cells))
        if rows_txt:
            units.append(
                ExtractedUnit(
                    document_id=doc_id,
                    file_path=str(path),
                    source_type="docx",
                    location=f"table_{t_idx}",
                    section=f"table_{t_idx}",
                    text="\n".join(rows_txt),
                )
            )

    if buf:
        units.append(
            ExtractedUnit(
                document_id=doc_id,
                file_path=str(path),
                source_type="docx",
                location=current_section,
                section=current_section,
                text="\n".join(buf),
            )
        )

    if not units:
        return [], ["DOCX contains no extractable paragraphs or tables"]
    return units, []


def _extract_csv_file(
    path: Path, doc_id: str, rows_per_unit: int = 20
) -> tuple[list[ExtractedUnit], int, list[str]]:
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    row_count = len(df)
    if row_count == 0 or len(df.columns) == 0:
        return [], 0, ["CSV file contains 0 data rows"]

    columns = [str(c) for c in df.columns]
    units: list[ExtractedUnit] = []
    for start in range(0, row_count, rows_per_unit):
        end = min(start + rows_per_unit, row_count)
        lines: list[str] = []
        for r_idx in range(start, end):
            row_num = r_idx + 1  # 1-based data row index
            row_pairs = [f"{col}: {df.iloc[r_idx][col]}" for col in columns]
            lines.append(f"Row {row_num} | " + " | ".join(row_pairs))
        r_start = start + 1
        r_end = end
        units.append(
            ExtractedUnit(
                document_id=doc_id,
                file_path=str(path),
                source_type="csv",
                location=f"r{r_start}-{r_end}",
                row_start=r_start,
                row_end=r_end,
                text="\n".join(lines),
            )
        )
    return units, row_count, []


class _HTMLTextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self.chunks: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() in ("script", "style", "noscript"):
            self._skip_depth += 1

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in ("script", "style", "noscript") and self._skip_depth > 0:
            self._skip_depth -= 1
        elif tag.lower() in ("p", "div", "li", "tr", "h1", "h2", "h3", "h4", "br"):
            self.chunks.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0 and data.strip():
            self.chunks.append(data.strip() + " ")


def _extract_html_file(path: Path, doc_id: str) -> tuple[list[ExtractedUnit], list[str]]:
    raw = path.read_text(encoding="utf-8", errors="replace")
    parser = _HTMLTextExtractor()
    parser.feed(raw)
    text = "\n".join(line.strip() for line in "".join(parser.chunks).splitlines() if line.strip())
    if not text:
        return [], ["HTML file contains no extractable text"]
    return [
        ExtractedUnit(
            document_id=doc_id,
            file_path=str(path),
            source_type="html",
            location="body",
            section="body",
            text=text,
        )
    ], []


def _extract_json_file(path: Path, doc_id: str) -> tuple[list[ExtractedUnit], list[str]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data in (None, {}, []):
        return [], ["JSON file is empty"]
    if isinstance(data, list):
        units: list[ExtractedUnit] = []
        for idx in range(0, len(data), 20):
            batch = data[idx : idx + 20]
            lines = [f"Item {idx + i + 1}: {json.dumps(item, ensure_ascii=False)}" for i, item in enumerate(batch)]
            r_start = idx + 1
            r_end = idx + len(batch)
            units.append(
                ExtractedUnit(
                    document_id=doc_id,
                    file_path=str(path),
                    source_type="json",
                    location=f"items_{r_start}-{r_end}",
                    row_start=r_start,
                    row_end=r_end,
                    text="\n".join(lines),
                )
            )
        return units, []
    formatted = json.dumps(data, indent=2, ensure_ascii=False)
    return [
        ExtractedUnit(
            document_id=doc_id,
            file_path=str(path),
            source_type="json",
            location="root",
            section="root",
            text=formatted,
        )
    ], []


def _extract_xlsx_file(path: Path, doc_id: str, rows_per_unit: int = 20) -> tuple[list[ExtractedUnit], int, list[str]]:
    """Lightweight dependency-free XLSX reader using stdlib zipfile + XML."""
    with zipfile.ZipFile(path, "r") as zf:
        shared_strings: list[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in root.iter():
                if si.tag.endswith("}si") or si.tag == "si":
                    parts = [t.text or "" for t in si.iter() if (t.tag.endswith("}t") or t.tag == "t")]
                    shared_strings.append("".join(parts))

        sheet_names = sorted(
            n for n in zf.namelist() if n.startswith("xl/worksheets/sheet") and n.endswith(".xml")
        )
        if not sheet_names:
            return [], 0, ["XLSX archive contains no worksheets"]

        units: list[ExtractedUnit] = []
        total_rows = 0
        for s_idx, sheet_path in enumerate(sheet_names, start=1):
            s_root = ET.fromstring(zf.read(sheet_path))
            rows_data: list[list[str]] = []
            for row_el in s_root.iter():
                if not (row_el.tag.endswith("}row") or row_el.tag == "row"):
                    continue
                vals: list[str] = []
                for cell in row_el:
                    if not (cell.tag.endswith("}c") or cell.tag == "c"):
                        continue
                    ctype = cell.attrib.get("t", "")
                    val_text = ""
                    for child in cell:
                        if child.tag.endswith("}v") or child.tag == "v":
                            raw_v = child.text or ""
                            if ctype == "s" and raw_v.isdigit() and int(raw_v) < len(shared_strings):
                                val_text = shared_strings[int(raw_v)]
                            else:
                                val_text = raw_v
                        elif child.tag.endswith("}is") or child.tag == "is":
                            val_text = "".join(t.text or "" for t in child.iter() if (t.tag.endswith("}t") or t.tag == "t"))
                    vals.append(val_text.strip())
                if any(vals):
                    rows_data.append(vals)

            if not rows_data:
                continue
            headers = rows_data[0]
            data_rows = rows_data[1:] if len(rows_data) > 1 else []
            if not data_rows:
                total_rows += 1
                units.append(
                    ExtractedUnit(
                        document_id=doc_id,
                        file_path=str(path),
                        source_type="xlsx",
                        location=f"sheet{s_idx}_r1",
                        section=f"sheet{s_idx}",
                        row_start=1,
                        row_end=1,
                        text=" | ".join(headers),
                    )
                )
                continue

            total_rows += len(data_rows)
            for start in range(0, len(data_rows), rows_per_unit):
                end = min(start + rows_per_unit, len(data_rows))
                lines = []
                for r_i in range(start, end):
                    row_vals = data_rows[r_i]
                    pairs = [
                        f"{headers[c] if c < len(headers) else f'col_{c+1}'}: {v}"
                        for c, v in enumerate(row_vals)
                    ]
                    lines.append(f"Row {r_i + 1} | " + " | ".join(pairs))
                r_start = start + 1
                units.append(
                    ExtractedUnit(
                        document_id=doc_id,
                        file_path=str(path),
                        source_type="xlsx",
                        location=f"sheet{s_idx}_r{r_start}-{end}",
                        section=f"sheet{s_idx}",
                        row_start=r_start,
                        row_end=end,
                        text="\n".join(lines),
                    )
                )
        if not units:
            return [], 0, ["XLSX contains 0 non-empty rows"]
        return units, total_rows, []


def extract_corpus(source_dir: Path) -> list[ExtractedDocument]:
    """Walk source_dir deterministically and extract all files with explicit warnings."""
    if not source_dir.exists() or not source_dir.is_dir():
        raise FileNotFoundError(f"Documents directory not found: {source_dir}")

    files = sorted(p for p in source_dir.rglob("*") if p.is_file())
    seen_hashes: dict[str, str] = {}
    seen_ids: set[str] = set()
    results: list[ExtractedDocument] = []

    for path in files:
        rel_path = path.relative_to(source_dir)
        ext = path.suffix.lower()
        size_bytes = path.stat().st_size
        checksum = compute_sha256(path)
        doc_id = make_document_id(rel_path, seen_ids)
        warnings: list[ExtractionWarning] = []

        if checksum in seen_hashes:
            orig_id = seen_hashes[checksum]
            msg = f"Duplicate content of '{orig_id}'"
            warnings.append(
                ExtractionWarning(
                    file_path=str(path),
                    document_id=doc_id,
                    code="duplicate_file",
                    severity="warning",
                    message=msg,
                )
            )
            results.append(
                ExtractedDocument(
                    record=DocumentRecord(
                        document_id=doc_id,
                        file_name=path.name,
                        file_path=str(path),
                        relative_path=rel_path.as_posix(),
                        extension=ext,
                        size_bytes=size_bytes,
                        checksum_sha256=checksum,
                        status="duplicate",
                        duplicate_of=orig_id,
                        warnings=[msg],
                    ),
                    units=[],
                    warnings=warnings,
                )
            )
            continue

        seen_hashes[checksum] = doc_id

        if size_bytes == 0:
            msg = "File is 0 bytes"
            warnings.append(
                ExtractionWarning(
                    file_path=str(path),
                    document_id=doc_id,
                    code="empty_file",
                    severity="warning",
                    message=msg,
                )
            )
            results.append(
                ExtractedDocument(
                    record=DocumentRecord(
                        document_id=doc_id,
                        file_name=path.name,
                        file_path=str(path),
                        relative_path=rel_path.as_posix(),
                        extension=ext,
                        size_bytes=0,
                        checksum_sha256=checksum,
                        status="empty",
                        warnings=[msg],
                    ),
                    units=[],
                    warnings=warnings,
                )
            )
            continue

        if ext not in SUPPORTED_EXTENSIONS:
            msg = f"Unsupported file extension '{ext or '<none>'}'"
            warnings.append(
                ExtractionWarning(
                    file_path=str(path),
                    document_id=doc_id,
                    code="unsupported_extension",
                    severity="warning",
                    message=msg,
                )
            )
            results.append(
                ExtractedDocument(
                    record=DocumentRecord(
                        document_id=doc_id,
                        file_name=path.name,
                        file_path=str(path),
                        relative_path=rel_path.as_posix(),
                        extension=ext,
                        size_bytes=size_bytes,
                        checksum_sha256=checksum,
                        status="unsupported",
                        warnings=[msg],
                    ),
                    units=[],
                    warnings=warnings,
                )
            )
            continue

        try:
            page_count: int | None = None
            row_count: int | None = None
            status: DocumentStatus = "indexed"
            warn_msgs: list[str] = []
            units: list[ExtractedUnit] = []

            if ext in (".txt", ".md", ".markdown"):
                units, warn_msgs = _extract_text_file(path, doc_id)
                if not units:
                    status = "empty"
            elif ext == ".pdf":
                units, page_count, status, warn_msgs = _extract_pdf_file(path, doc_id)
            elif ext == ".docx":
                units, warn_msgs = _extract_docx_file(path, doc_id)
                if not units:
                    status = "empty"
            elif ext == ".csv":
                units, row_count, warn_msgs = _extract_csv_file(path, doc_id)
                if not units:
                    status = "empty"
            elif ext in (".html", ".htm"):
                units, warn_msgs = _extract_html_file(path, doc_id)
                if not units:
                    status = "empty"
            elif ext == ".json":
                units, warn_msgs = _extract_json_file(path, doc_id)
                if not units:
                    status = "empty"
            elif ext == ".xlsx":
                units, row_count, warn_msgs = _extract_xlsx_file(path, doc_id)
                if not units:
                    status = "empty"

            for msg in warn_msgs:
                code = "scanned_no_text" if status == "scanned_no_text" else "empty_file"
                warnings.append(
                    ExtractionWarning(
                        file_path=str(path),
                        document_id=doc_id,
                        code=code,
                        severity="warning",
                        message=msg,
                    )
                )

            results.append(
                ExtractedDocument(
                    record=DocumentRecord(
                        document_id=doc_id,
                        file_name=path.name,
                        file_path=str(path),
                        relative_path=rel_path.as_posix(),
                        extension=ext,
                        size_bytes=size_bytes,
                        checksum_sha256=checksum,
                        status=status,
                        page_count=page_count,
                        row_count=row_count,
                        warnings=warn_msgs,
                    ),
                    units=units,
                    warnings=warnings,
                )
            )
        except Exception as exc:
            msg = f"Failed to parse file: {exc}"
            warnings.append(
                ExtractionWarning(
                    file_path=str(path),
                    document_id=doc_id,
                    code="corrupt_file",
                    severity="error",
                    message=msg,
                )
            )
            results.append(
                ExtractedDocument(
                    record=DocumentRecord(
                        document_id=doc_id,
                        file_name=path.name,
                        file_path=str(path),
                        relative_path=rel_path.as_posix(),
                        extension=ext,
                        size_bytes=size_bytes,
                        checksum_sha256=checksum,
                        status="corrupt",
                        warnings=[msg],
                    ),
                    units=[],
                    warnings=warnings,
                )
            )

    return results
