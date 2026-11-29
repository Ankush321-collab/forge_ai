"""Schemas for targeted optimizer patches and final factory reporting."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from forgeai.schemas.agent import ToolSelectionDecision
from forgeai.schemas.common import SCHEMA_VERSION, utc_now_iso


class OptimizationPatch(BaseModel):
    """A minimal targeted repair tied to specific failed eval cases."""

    patch_id: str
    target_field: str
    failure_category: str
    targeted_case_ids: list[str] = Field(..., min_length=1)
    rationale: str
    old_value: Any = None
    new_value: Any = None


class IterationChanges(BaseModel):
    """Auditable change log for a single optimizer iteration."""

    schema_version: str = SCHEMA_VERSION
    iteration: int = Field(ge=0)
    generated_at: str = Field(default_factory=utc_now_iso)
    score_before: float = Field(ge=0.0, le=1.0)
    score_after: float | None = Field(default=None, ge=0.0, le=1.0)
    patches: list[OptimizationPatch] = Field(default_factory=list)
    rolled_back: bool = False
    broken_case_ids: list[str] = Field(default_factory=list)
    stopped_reason: str | None = None


class FinalReport(BaseModel):
    """Honest final quality report summarizing factory run evidence."""

    schema_version: str = SCHEMA_VERSION
    run_id: str
    generated_at: str = Field(default_factory=utc_now_iso)
    agent_name: str
    brief_summary: str
    selected_tools: list[str] = Field(default_factory=list)
    tool_decisions: list[ToolSelectionDecision] = Field(default_factory=list)
    capability_gaps: list[str] = Field(default_factory=list)
    eval_distribution: dict[str, int] = Field(default_factory=dict)
    iterations_completed: int = Field(ge=0)
    initial_score: float = Field(ge=0.0, le=1.0)
    final_score: float = Field(ge=0.0, le=1.0)
    optimization_score: float | None = Field(default=None, ge=0.0, le=1.0)
    holdout_score: float | None = Field(default=None, ge=0.0, le=1.0)
    per_category_scores: dict[str, float] = Field(default_factory=dict)
    holdout_category_scores: dict[str, float] = Field(default_factory=dict)
    unresolved_failures: list[dict[str, Any]] = Field(default_factory=list)
    budget_used: dict[str, Any] = Field(default_factory=dict)
    budget_exhausted: bool = False
    stop_reason: str = ""
    run_status: Literal["completed", "incomplete", "failed"] = "completed"
    quality_status: Literal["passed", "needs_review", "not_evaluated"] = "not_evaluated"
    status_reasons: list[str] = Field(default_factory=list)
    generation_mode: Literal["llm", "fallback", "failed"] = "llm"
    stage_errors: list[dict[str, str]] = Field(default_factory=list)
    output_contract_notes: str = ""
    single_model_judge: bool = False
    judge_defense_notes: list[str] = Field(default_factory=list)
    tournament_results: list[dict[str, Any]] = Field(default_factory=list)
    artifact_links: dict[str, str] = Field(default_factory=dict)
    eval_limitations: list[str] = Field(default_factory=list)
