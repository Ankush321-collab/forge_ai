"""Phase 4: Declarative YAML agent definition generator."""

from __future__ import annotations

from pathlib import Path

import yaml

from forgeai.config import RetrievalConfig
from forgeai.generator.linter import LintResult, lint_agent_definition
from forgeai.llm import LLMProvider, generate_json_with_retry
from forgeai.registry.tools import select_tools_from_requirements
from forgeai.schemas.agent import (
    AgentDefinition,
    AgentPolicies,
    OutputContractConfig,
    RetrievalProfile,
)
from forgeai.schemas.documents import SourceInventory
from forgeai.schemas.grounding import GroundabilityReport
from forgeai.schemas.requirements import RequirementsArtifact

_PROMPT_PATH = Path("prompts/agent_generator.md")


def _load_generator_prompt() -> str:
    if _PROMPT_PATH.exists():
        return _PROMPT_PATH.read_text(encoding="utf-8")
    return (
        "Generate a grounded, non-contradictory agent name and system_prompt "
        "requiring citations, refusal of unsupported topics, and JSON output."
    )


def _deterministic_fallback_prompt(
    req: RequirementsArtifact,
    grounding: GroundabilityReport,
    tools: list[str],
) -> tuple[str, str]:
    name = f"{req.audience[0].title()} Assistant" if req.audience else "Grounded Domain Assistant"
    refusals = list(dict.fromkeys([*req.must_refuse_topics, *grounding.forced_refusal_topics]))
    tool_line = (
        f"Enabled tools: {', '.join(tools)}. Use only enabled tools when strictly needed."
        if tools
        else "No external tools are enabled; rely solely on retrieved source chunks."
    )
    refusal_line = (
        "You MUST refuse and explain the gap for unsupported requests, including: "
        + "; ".join(refusals)
        + "."
        if refusals
        else "You MUST refuse and explain the gap whenever retrieved sources do not support the request."
    )
    prompt = (
        f"You are {name} serving {', '.join(req.audience)}.\n"
        f"Scope: {req.brief_summary}\n"
        f"Tone: {req.tone}.\n"
        "Answer ONLY from retrieved source material and verified tool outputs.\n"
        "Cite real chunk IDs in `citations` for every factual claim.\n"
        f"{refusal_line}\n"
        "If evidence is partial or uncertain, state what is missing and never invent facts or policy.\n"
        f"{tool_line}\n"
        "Respond ONLY with valid JSON containing keys: answer, citations, confidence, refusal_reason."
    )
    return name, prompt


def generate_agent_definition(
    req: RequirementsArtifact,
    grounding: GroundabilityReport,
    inventory: SourceInventory,
    provider: LLMProvider,
    *,
    brief: str = "",
    retrieval_cfg: RetrievalConfig | None = None,
    output_dir: Path | None = None,
) -> tuple[AgentDefinition, LintResult]:
    """Produce a linted declarative AgentDefinition YAML from grounded requirements."""
    r_cfg = retrieval_cfg or RetrievalConfig()
    selected_tools = select_tools_from_requirements(req, inventory, brief=brief)
    refusal_topics = list(dict.fromkeys([*req.must_refuse_topics, *grounding.forced_refusal_topics]))

    sys_prompt = _load_generator_prompt()
    user_prompt = (
        f"REQUIREMENTS:\n{req.model_dump_json(indent=2)}\n\n"
        f"GROUNDABILITY SUMMARY:\n{grounding.summary}\n"
        f"FORCED REFUSAL TOPICS: {refusal_topics}\n"
        f"CAPABILITY GAPS: {grounding.capability_gaps}\n"
        f"SELECTED TOOLS: {selected_tools}\n\n"
        'Return JSON: {"name": "...", "system_prompt": "..."}'
    )

    name, agent_sys_prompt = _deterministic_fallback_prompt(req, grounding, selected_tools)
    try:
        parsed = generate_json_with_retry(
            provider,
            user_prompt,
            system_prompt=sys_prompt,
            temperature=0.1,
            max_output_tokens=2048,
            retries=1,
        )
        if isinstance(parsed, dict):
            cand_name = str(parsed.get("name") or "").strip()
            cand_prompt = str(parsed.get("system_prompt") or "").strip()
            if cand_name and len(cand_prompt) >= 40:
                name = cand_name
                agent_sys_prompt = cand_prompt
    except Exception:
        pass

    # Ensure forced refusal topics and citation/JSON rules are explicitly present
    if refusal_topics and not any(t.lower() in agent_sys_prompt.lower() for t in refusal_topics[:2]):
        agent_sys_prompt += "\nMandatory refusal topics: " + "; ".join(refusal_topics) + "."
    if "refuse" not in agent_sys_prompt.lower():
        agent_sys_prompt += "\nRefuse unsupported requests and explain the missing source evidence."
    if "cit" not in agent_sys_prompt.lower():
        agent_sys_prompt += "\nCite exact source chunk IDs for every factual statement."

    definition = AgentDefinition(
        schema_version="1.0",
        name=name,
        system_prompt=agent_sys_prompt,
        retrieval=RetrievalProfile(
            chunk_size=r_cfg.chunk_size,
            chunk_overlap=r_cfg.chunk_overlap,
            top_k=r_cfg.top_k,
            citation_required=r_cfg.citation_required,
            min_evidence_score=r_cfg.min_evidence_score,
        ),
        tools=selected_tools,
        output_contract=OutputContractConfig(
            type="json",
            fields=["answer", "citations", "confidence", "refusal_reason"],
        ),
        policies=AgentPolicies(refuse_when_not_grounded=True, never_invent_policy=True),
    )

    lint_result = lint_agent_definition(definition)
    if not lint_result.passed:
        # Fallback to deterministic clean template if LLM prompt tripped linter
        fb_name, fb_prompt = _deterministic_fallback_prompt(req, grounding, selected_tools)
        definition = definition.model_copy(update={"name": fb_name, "system_prompt": fb_prompt})
        lint_result = lint_agent_definition(definition)

    if output_dir is not None:
        save_agent_definition(definition, output_dir / "agent_definition.yaml")
        (output_dir / "prompt_lint.json").write_text(
            yaml.safe_dump({"passed": lint_result.passed, "errors": lint_result.errors, "warnings": lint_result.warnings}),
            encoding="utf-8",
        )

    return definition, lint_result


def save_agent_definition(definition: AgentDefinition, path: Path) -> None:
    """Persist AgentDefinition to YAML."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(definition.model_dump(), sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )


def load_agent_definition(path: Path) -> AgentDefinition:
    """Load and validate an AgentDefinition YAML file."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return AgentDefinition.model_validate(raw)
