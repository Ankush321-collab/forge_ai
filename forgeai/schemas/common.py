"""Common schema types and shared references."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, Field

SCHEMA_VERSION = "1.0"


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(UTC).isoformat()


class EvidenceRef(BaseModel):
    """Reference to an indexed document chunk."""

    document_id: str = Field(..., min_length=1)
    chunk_id: str = Field(..., min_length=1)
    score: float | None = Field(default=None, ge=0.0, le=1.0)
    location: str | None = None
    excerpt: str | None = None


class RunMetadata(BaseModel):
    """Metadata recorded for a factory run."""

    schema_version: str = SCHEMA_VERSION
    run_id: str
    created_at: str = Field(default_factory=utc_now_iso)
    mode: str = "unattended"
    provider: str = "gemini"
    model: str = "gemini-3.5-flash"
    judge_model: str = "gemini-3.1-flash-lite"
    max_iterations: int = Field(default=3, ge=0, le=3)
    extra: dict[str, Any] = Field(default_factory=dict)
