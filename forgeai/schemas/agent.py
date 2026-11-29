"""Schemas for declarative agent definitions."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from forgeai.schemas.common import SCHEMA_VERSION


class RetrievalProfile(BaseModel):
    """Retrieval parameters embedded in an agent definition."""

    chunk_size: int = Field(default=700, ge=100, le=4000)
    chunk_overlap: int = Field(default=100, ge=0, le=1000)
    top_k: int = Field(default=4, ge=1, le=20)
    citation_required: bool = True
    min_evidence_score: float = Field(default=0.25, ge=0.0, le=1.0)
    metadata_filters: dict[str, Any] = Field(default_factory=dict)


class OutputContractConfig(BaseModel):
    """Structured output contract enforced by the generic runner."""

    type: Literal["json"] = "json"
    fields: list[str] = Field(
        default_factory=lambda: ["answer", "citations", "confidence", "refusal_reason"]
    )


class AgentPolicies(BaseModel):
    """Safety and grounding policies for the generated agent."""

    refuse_when_not_grounded: bool = True
    never_invent_policy: bool = True


class ToolSelectionDecision(BaseModel):
    """Auditable record explaining why a registry tool was attached or omitted."""

    tool_name: str
    attached: bool
    rationale: str
    evidence_signals: list[str] = Field(default_factory=list)


class AgentDefinition(BaseModel):
    """Declarative YAML schema for a ForgeAI-generated agent."""

    schema_version: str = SCHEMA_VERSION
    name: str = Field(..., min_length=1)
    system_prompt: str = Field(..., min_length=1)
    retrieval: RetrievalProfile = Field(default_factory=RetrievalProfile)
    tools: list[str] = Field(default_factory=list)
    tool_decisions: list[ToolSelectionDecision] = Field(default_factory=list)
    output_contract: OutputContractConfig = Field(default_factory=OutputContractConfig)
    policies: AgentPolicies = Field(default_factory=AgentPolicies)
