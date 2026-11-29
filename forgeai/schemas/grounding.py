"""Schemas for intake requirements and groundability verification."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from forgeai.schemas.common import SCHEMA_VERSION, EvidenceRef, utc_now_iso


class RequirementsArtifact(BaseModel):
    """Structured requirements produced by the intake interviewer."""

    schema_version: str = SCHEMA_VERSION
    brief_summary: str = Field(..., min_length=1)
    purpose: str = ""
    audience: list[str] = Field(default_factory=list)
    tone: str = "professional and concise"
    output_expectations: str = "structured JSON with citations and refusal reason when unsupported"
    in_scope_topics: list[str] = Field(default_factory=list)
    must_answer_topics: list[str] = Field(default_factory=list)
    must_refuse_topics: list[str] = Field(default_factory=list)
    allowed_tools: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    clarifying_questions: list[str] = Field(default_factory=list, max_length=5)
    unresolved_risks: list[str] = Field(default_factory=list)

    @field_validator(
        "audience",
        "in_scope_topics",
        "must_answer_topics",
        "must_refuse_topics",
        "allowed_tools",
        "assumptions",
        "clarifying_questions",
        "unresolved_risks",
        mode="before",
    )
    @classmethod
    def _normalize_str_list_fields(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, str):
            cleaned = value.strip()
            return [cleaned] if cleaned else []
        if isinstance(value, (list, tuple, set)):
            return [str(item).strip() for item in value if str(item).strip()]
        raise TypeError(f"Expected a list of strings or a string, got {type(value).__name__}")


GroundabilityStatus = Literal["SUPPORTED", "PARTIALLY_SUPPORTED", "UNSUPPORTED", "OUT_OF_SCOPE"]


class GroundabilityClaim(BaseModel):
    """Verification of one requested capability claim against indexed chunks."""

    claim: str = Field(..., min_length=1)
    status: GroundabilityStatus
    evidence: list[EvidenceRef] = Field(default_factory=list)
    recommended_behavior: str = Field(..., min_length=1)
    rationale: str = ""

    @model_validator(mode="after")
    def _require_evidence_when_supported(self) -> GroundabilityClaim:
        if self.status == "SUPPORTED" and not self.evidence:
            raise ValueError("SUPPORTED claim must reference at least one real evidence chunk")
        return self


class GroundabilityReport(BaseModel):
    """Source-groundability report generated before agent creation."""

    schema_version: str = SCHEMA_VERSION
    generated_at: str = Field(default_factory=utc_now_iso)
    claims: list[GroundabilityClaim] = Field(default_factory=list)
    capability_gaps: list[str] = Field(default_factory=list)
    forced_refusal_topics: list[str] = Field(default_factory=list)
    summary: str = ""
