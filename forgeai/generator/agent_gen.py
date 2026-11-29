"""Phase 4: Declarative YAML agent definition generator."""

from __future__ import annotations

from pathlib import Path

import yaml

from forgeai.config import RetrievalConfig
from forgeai.generator.linter import LintResult, lint_agent_definition
from forgeai.llm import LLMProvider, generate_json_with_retry
from forgeai.registry.tools import select_tools_with_rationale
from forgeai.resources import load_prompt_resource
from forgeai.schemas.agent import (
    AgentDefinition,
    AgentPolicies,
    OutputContractConfig,
    RetrievalProfile,
)
from forgeai.schemas.documents import SourceInventory
from forgeai.schemas.grounding import GroundabilityReport
from forgeai.schemas.requirements import RequirementsArtifact


def _load_generator_prompt() -> str:
    return load_prompt_resource("agent_generator.md")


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
        f"Answer formatting expectations (inside the `answer` field): {req.output_expectations}.\n"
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
    selected_tools, tool_decisions = select_tools_with_rationale(req, inventory, brief=brief)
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
    used_fallback = False
    generation_error: str | None = None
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
            else:
                used_fallback = True
                generation_error = "Model response lacked valid name or >=40 char system_prompt"
        else:
            used_fallback = True
            generation_error = "Model response was not a JSON object"
    except Exception as exc:
        used_fallback = True
        generation_error = f"{type(exc).__name__}: {exc}"

    # Ensure forced refusal topics, citation rules, tool cues, and requester formatting are explicit
    if refusal_topics and not any(t.lower() in agent_sys_prompt.lower() for t in refusal_topics[:2]):
        agent_sys_prompt += "\nMandatory refusal topics: " + "; ".join(refusal_topics) + "."
    if "refuse" not in agent_sys_prompt.lower():
        agent_sys_prompt += "\nRefuse unsupported requests and explain the missing source evidence."
    if "cit" not in agent_sys_prompt.lower():
        agent_sys_prompt += "\nCite exact source chunk IDs for every factual statement."
    if "csv_lookup" in selected_tools and "csv_lookup" not in agent_sys_prompt.lower():
        agent_sys_prompt += "\nFor part/catalogue/stock/price lookups, call `csv_lookup` before finalizing your answer."
    if req.output_expectations and req.output_expectations.lower() not in agent_sys_prompt.lower():
        agent_sys_prompt += (
            f"\nFormat the `answer` text to match user output expectations ({req.output_expectations}) "
            "while always preserving the required JSON envelope."
        )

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
        tool_decisions=tool_decisions,
        output_contract=OutputContractConfig(
            type="json",
            fields=["answer", "citations", "confidence", "refusal_reason"],
        ),
        policies=AgentPolicies(refuse_when_not_grounded=True, never_invent_policy=True),
    )

    lint_result = lint_agent_definition(definition)
    if not lint_result.passed:
        # Fallback to deterministic clean template if LLM prompt tripped linter
        orig_errors = list(lint_result.errors)
        fb_name, fb_prompt = _deterministic_fallback_prompt(req, grounding, selected_tools)
        definition = definition.model_copy(update={"name": fb_name, "system_prompt": fb_prompt})
        lint_result = lint_agent_definition(definition)
        used_fallback = True
        generation_error = generation_error or f"Generated prompt failed lint: {orig_errors}"

    lint_result.used_fallback = used_fallback
    lint_result.generation_error = generation_error

    if output_dir is not None:
        save_agent_definition(definition, output_dir / "agent_definition.yaml")
        (output_dir / "prompt_lint.json").write_text(
            yaml.safe_dump(
                {
                    "passed": lint_result.passed,
                    "used_fallback": lint_result.used_fallback,
                    "generation_error": lint_result.generation_error,
                    "errors": lint_result.errors,
                    "warnings": lint_result.warnings,
                }
            ),
            encoding="utf-8",
        )

    if not lint_result.passed:
        raise RuntimeError(f"Agent definition failed prompt linter even after fallback: {lint_result.errors}")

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


def generate_agent_candidates(
    req: RequirementsArtifact,
    grounding: GroundabilityReport,
    inventory: SourceInventory,
    provider: LLMProvider,
    *,
    brief: str = "",
    retrieval_cfg: RetrievalConfig | None = None,
    num_candidates: int = 3,
) -> list[tuple[str, AgentDefinition]]:
    """Generate 2-3 distinct linted AgentDefinition candidates for prompt tournament."""
    base_def, _ = generate_agent_definition(
        req,
        grounding,
        inventory,
        provider,
        brief=brief,
        retrieval_cfg=retrieval_cfg,
    )
    candidates: list[tuple[str, AgentDefinition]] = [("primary_generated", base_def)]

    # Variant 2: Strictly concise + citation-first framing
    refusals = list(dict.fromkeys([*req.must_refuse_topics, *grounding.forced_refusal_topics]))
    tool_hint = (
        f"Always call enabled tools ({', '.join(base_def.tools)}) via tool_call when data lookup or math is needed."
        if base_def.tools
        else "No external tools are enabled."
    )
    concise_prompt = (
        f"You are {base_def.name} for {', '.join(req.audience)}.\n"
        "RULE 1 (CONCISE & FACTUAL): Answer concisely using ONLY retrieved <source_chunk> facts and tool results.\n"
        "RULE 2 (CITE FIRST): Include exact chunk_id strings in `citations` for every fact.\n"
        f"RULE 3 (REFUSE GAPS): Refuse unsupported asks (including: {'; '.join(refusals) or 'out-of-scope topics'}) "
        "with citations=[] and a clear `refusal_reason`.\n"
        f"RULE 4 (TOOLS): {tool_hint}\n"
        'RULE 5 (JSON CONTRACT): Output ONLY valid JSON {"answer": str, "citations": [str], "confidence": float, "refusal_reason": str|null}.'
    )
    v2 = base_def.model_copy(update={"system_prompt": concise_prompt})
    if lint_agent_definition(v2).passed:
        candidates.append(("citation_first_strict", v2))

    if num_candidates >= 3:
        # Variant 3: Step-by-step verification & partial-uncertainty explicit framing
        fb_name, fb_prompt = _deterministic_fallback_prompt(req, grounding, base_def.tools)
        v3_prompt = (
            fb_prompt
            + "\nBefore finalizing your JSON response, verify each claim against <source_chunk> text "
            "and ensure confidence is a float between 0.0 and 1.0."
        )
        v3 = base_def.model_copy(update={"name": fb_name, "system_prompt": v3_prompt})
        if lint_agent_definition(v3).passed:
            candidates.append(("deterministic_verified", v3))

    return candidates[:max(2, min(num_candidates, 3))]
