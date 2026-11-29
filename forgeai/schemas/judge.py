"""Schemas for runner output, hybrid judge scoring, and failure taxonomy."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from forgeai.schemas.common import SCHEMA_VERSION, EvidenceRef, utc_now_iso

FailureCategory = Literal[
    "retrieval_miss",
    "retrieval_noise",
    "prompt_defect",
    "hallucination",
    "wrong_refusal",
    "missing_refusal",
    "tool_selection_defect",
    "tool_execution_defect",
    "output_contract_defect",
    "source_conflict",
    "judge_uncertain",
]


class StructuredAgentResponse(BaseModel):
    """Structured JSON output returned by any generated agent."""

    answer: str
    citations: list[str] = Field(default_factory=list)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    refusal_reason: str | None = None
    tool_evidence: list[str] = Field(default_factory=list)


class AgentRunTrace(BaseModel):
    """Execution trace captured by the generic agent runner."""

    schema_version: str = SCHEMA_VERSION
    question: str
    retrieved_chunks: list[EvidenceRef] = Field(default_factory=list)
    invoked_tools: list[dict[str, Any]] = Field(default_factory=list)
    raw_output: str = ""
    parsed_output: StructuredAgentResponse | None = None
    contract_passed: bool = False
    retried: bool = False
    error: str | None = None
    latency_ms: float = 0.0
    tokens_used: int = 0


class CaseScorecard(BaseModel):
    """Evidence-linked scorecard for a single eval case."""

    iteration: int = Field(ge=0)
    case_id: str
    category: str
    question: str
    generated_answer: dict[str, Any] | str
    retrieved_chunks: list[EvidenceRef] = Field(default_factory=list)
    contract_passed: bool
    citation_validity_score: float = Field(ge=0.0, le=1.0)
    grounding_score: float = Field(ge=0.0, le=1.0)
    correctness_score: float = Field(ge=0.0, le=1.0)
    refusal_score: float = Field(ge=0.0, le=1.0)
    tool_use_score: float = Field(ge=0.0, le=1.0)
    overall_score: float = Field(ge=0.0, le=1.0)
    passed: bool
    failure_category: FailureCategory | None = None
    rationale: str = ""
    judge_version: str = "1.0"
    evidence_links: list[str] = Field(default_factory=list)
    invoked_tools: list[str] = Field(default_factory=list)


class IterationScorecard(BaseModel):
    """Aggregate scorecard for an optimization iteration."""

    schema_version: str = SCHEMA_VERSION
    iteration: int = Field(ge=0)
    generated_at: str = Field(default_factory=utc_now_iso)
    total_cases: int = Field(ge=0)
    passed_cases: int = Field(ge=0)
    mean_score: float = Field(ge=0.0, le=1.0)
    category_scores: dict[str, float] = Field(default_factory=dict)
    dimension_averages: dict[str, float] = Field(default_factory=dict)
    failure_counts: dict[str, int] = Field(default_factory=dict)
    cases: list[CaseScorecard] = Field(default_factory=list)
