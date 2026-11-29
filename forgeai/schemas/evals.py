"""Schemas for auto-generated evaluation cases and validation."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator

from forgeai.schemas.common import SCHEMA_VERSION, utc_now_iso

EvalCategory = Literal[
    "answerable_single_source",
    "answerable_multi_source",
    "out_of_scope",
    "ambiguous",
    "adversarial_unsupported",
    "exception_date_conflict",
]

ExpectedBehavior = Literal["answer", "refuse", "clarify"]


EvalSplit = Literal["train", "holdout"]


class EvalCase(BaseModel):
    """Single evaluation case derived from the source corpus."""

    case_id: str = Field(..., min_length=1)
    category: EvalCategory
    question: str = Field(..., min_length=1)
    expected_behavior: ExpectedBehavior
    expected_sources: list[str] = Field(default_factory=list)
    expected_facts: list[str] = Field(default_factory=list)
    expected_values: list[str] = Field(default_factory=list)
    forbidden_claims: list[str] = Field(default_factory=list)
    expected_tools: list[str] = Field(default_factory=list)
    source_chunk_ids: list[str] = Field(default_factory=list)
    split: EvalSplit = "train"

    @model_validator(mode="after")
    def _validate_expectations(self) -> EvalCase:
        if self.expected_behavior == "answer":
            if not self.expected_sources:
                raise ValueError("Answerable eval case must specify expected_sources")
            if not self.expected_facts:
                raise ValueError("Answerable eval case must specify expected_facts")
        if self.category in ("out_of_scope", "adversarial_unsupported") and self.expected_behavior != "refuse":
            raise ValueError(f"Category {self.category} must expect refusal")
        return self


class EvalValidationReport(BaseModel):
    """Validation summary for a generated eval set."""

    schema_version: str = SCHEMA_VERSION
    generated_at: str = Field(default_factory=utc_now_iso)
    total_cases: int = Field(ge=0)
    valid_cases: int = Field(ge=0)
    train_cases: int = Field(default=0, ge=0)
    holdout_cases: int = Field(default=0, ge=0)
    rejected_cases: int = Field(ge=0)
    category_counts: dict[str, int] = Field(default_factory=dict)
    required_minimums: dict[str, int] = Field(default_factory=dict)
    shortfalls: dict[str, str] = Field(default_factory=dict)
    source_coverage_count: int = Field(ge=0)
    total_indexed_docs: int = Field(default=0, ge=0)
    document_coverage_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    topic_coverage_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    errors: list[str] = Field(default_factory=list)
    passed: bool = False
