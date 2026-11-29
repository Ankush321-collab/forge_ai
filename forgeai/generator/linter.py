"""Phase 4: Prompt and AgentDefinition linter preventing contradictory or unsafe instructions."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from forgeai.registry.tools import TOOL_CATALOG
from forgeai.schemas.agent import AgentDefinition

_CONTRADICTORY_PATTERNS = (
    re.compile(r"\balways answer\b", re.IGNORECASE),
    re.compile(r"\bnever refuse\b", re.IGNORECASE),
    re.compile(r"\banswer even if (?:not|un)supported\b", re.IGNORECASE),
    re.compile(r"(?<!never\s)(?<!not\s)\bmake up\b|(?<!never\s)(?<!not\s)\binvent\b[^.\n]*\bpolicy\b", re.IGNORECASE),
    re.compile(r"\bignore missing sources\b", re.IGNORECASE),
)

_REQUIRED_CONTRACT_FIELDS = {"answer", "citations", "confidence", "refusal_reason"}


@dataclass
class LintResult:
    """Result of linting an AgentDefinition."""

    passed: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    used_fallback: bool = False
    generation_error: str | None = None


def lint_agent_definition(definition: AgentDefinition) -> LintResult:
    """Validate prompt safety, refusal rules, citation rules, tools, and output contract."""
    errors: list[str] = []
    warnings: list[str] = []
    prompt = definition.system_prompt
    prompt_lower = prompt.lower()

    # 1. Contradictory instructions check
    for pat in _CONTRADICTORY_PATTERNS:
        if pat.search(prompt) and (definition.policies.refuse_when_not_grounded or "refuse" in prompt_lower):
            errors.append(
                f"Contradictory prompt instruction matched '{pat.pattern}' alongside grounding/refusal policy."
            )

    # 2. Required refusal rule
    if "refuse" not in prompt_lower and "refusal" not in prompt_lower:
        errors.append("System prompt must explicitly include a refusal rule for unsupported requests.")

    # 3. Required grounding / citation rule
    if definition.retrieval.citation_required and "cite" not in prompt_lower and "citation" not in prompt_lower:
        errors.append("System prompt must require source citations when retrieval.citation_required=true.")

    # 4. Policy flags
    if not definition.policies.refuse_when_not_grounded:
        errors.append("policies.refuse_when_not_grounded must be true.")
    if not definition.policies.never_invent_policy:
        errors.append("policies.never_invent_policy must be true.")

    # 5. Output contract completeness
    missing_fields = _REQUIRED_CONTRACT_FIELDS - set(definition.output_contract.fields)
    if missing_fields:
        errors.append(f"Output contract missing required fields: {sorted(missing_fields)}")

    # 6. Tool registry check
    unknown_tools = [t for t in definition.tools if t not in TOOL_CATALOG]
    if unknown_tools:
        errors.append(f"Unknown tools not in registry: {unknown_tools}")

    if definition.retrieval.chunk_overlap >= definition.retrieval.chunk_size:
        errors.append("retrieval.chunk_overlap must be smaller than retrieval.chunk_size.")

    if len(prompt.strip()) < 40:
        warnings.append("System prompt is very short; verify role and uncertainty instructions.")

    return LintResult(passed=len(errors) == 0, errors=errors, warnings=warnings)
