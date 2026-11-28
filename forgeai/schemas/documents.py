"""Schemas for document extraction, source inventory, and chunk manifests."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from forgeai.schemas.common import SCHEMA_VERSION, utc_now_iso

WarningSeverity = Literal["info", "warning", "error"]
DocumentStatus = Literal["indexed", "empty", "corrupt", "unsupported", "scanned_no_text", "duplicate"]


class ExtractionWarning(BaseModel):
    """Explicit warning emitted during corpus ingestion."""

    file_path: str
    document_id: str | None = None
    code: str
    severity: WarningSeverity = "warning"
    message: str


class DocumentRecord(BaseModel):
    """Metadata for a single discovered file in the input corpus."""

    document_id: str
    file_name: str
    file_path: str
    relative_path: str
    extension: str
    size_bytes: int = Field(ge=0)
    checksum_sha256: str
    status: DocumentStatus
    chunk_count: int = Field(default=0, ge=0)
    page_count: int | None = None
    row_count: int | None = None
    duplicate_of: str | None = None
    warnings: list[str] = Field(default_factory=list)


class SourceInventory(BaseModel):
    """Complete source inventory for a document folder."""

    schema_version: str = SCHEMA_VERSION
    generated_at: str = Field(default_factory=utc_now_iso)
    source_dir: str
    total_files: int = Field(ge=0)
    indexed_files: int = Field(ge=0)
    total_chunks: int = Field(ge=0)
    documents: list[DocumentRecord] = Field(default_factory=list)
    warnings: list[ExtractionWarning] = Field(default_factory=list)


class ChunkRecord(BaseModel):
    """Traceable text chunk linked to its source document and location."""

    chunk_id: str = Field(..., min_length=1)
    document_id: str = Field(..., min_length=1)
    file_path: str
    source_type: str
    location: str
    page: int | None = None
    section: str | None = None
    row_start: int | None = None
    row_end: int | None = None
    char_start: int = Field(ge=0)
    char_end: int = Field(ge=0)
    text: str = Field(..., min_length=1)
    metadata: dict[str, Any] = Field(default_factory=dict)


class ChunkManifest(BaseModel):
    """Manifest of all indexed chunks for a corpus."""

    schema_version: str = SCHEMA_VERSION
    generated_at: str = Field(default_factory=utc_now_iso)
    chunk_size: int = Field(gt=0)
    chunk_overlap: int = Field(ge=0)
    total_chunks: int = Field(ge=0)
    chunks: list[ChunkRecord] = Field(default_factory=list)
