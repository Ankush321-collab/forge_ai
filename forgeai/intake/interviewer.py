"""Phase 2: Intake interviewer producing structured requirements with <=5 questions."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from forgeai.documents.retriever import HybridRetriever
from forgeai.llm import LLMProvider, generate_json_with_retry
from forgeai.registry.tools import SUPPORTED_TOOL_NAMES, select_tools_from_requirements
from forgeai.resources import load_prompt_resource
from forgeai.schemas.documents import ChunkManifest, SourceInventory
from forgeai.schemas.requirements import RequirementsArtifact


def _load_intake_system_prompt() -> str:
    return load_prompt_resource("requirements.md")


def _coerce_str_list(value: Any, *, default: list[str] | None = None) -> list[str]:
    """Normalize string or sequence fields into a list[str] without splitting characters."""
    if value is None:
        return list(default) if default else []
    if isinstance(value, str):
        cleaned = value.strip()
        return [cleaned] if cleaned else (list(default) if default else [])
    if isinstance(value, (list, tuple, set)):
        items = [str(item).strip() for item in value if str(item).strip()]
        return items if items else (list(default) if default else [])
    raise ValueError(f"Requirements list field expected str or list[str], got {type(value).__name__}")


def _apply_clarifications_to_data(
    provider: LLMProvider,
    sys_prompt: str,
    data: dict[str, Any],
    answered_pairs: list[tuple[str, str]],
) -> dict[str, Any]:
    """Revise structured requirement fields using interactive clarification answers."""
    if not answered_pairs:
        return data
    qa_lines = "\n".join(f"- Q: {q}\n  A: {a}" for q, a in answered_pairs)
    revision_prompt = (
        "Revise the structured requirements JSON below so the user's clarification answers directly update "
        "purpose, brief_summary, audience, tone, output_expectations, in_scope_topics, must_answer_topics, "
        "must_refuse_topics, and unresolved_risks (do NOT just leave them only in assumptions).\n\n"
        f"CURRENT REQUIREMENTS JSON:\n{json.dumps(data, ensure_ascii=False, indent=2)}\n\n"
        f"CLARIFICATION ANSWERS FROM USER:\n{qa_lines}\n\n"
        "Return ONLY the revised full JSON object with the exact same keys."
    )
    updated: dict[str, Any] = dict(data)
    llm_applied = False
    try:
        revised = generate_json_with_retry(
            provider,
            revision_prompt,
            system_prompt=sys_prompt,
            temperature=0.1,
            max_output_tokens=2048,
            retries=1,
        )
        if isinstance(revised, dict) and (revised.get("purpose") or revised.get("in_scope_topics") is not None):
            for key in (
                "brief_summary",
                "purpose",
                "audience",
                "tone",
                "output_expectations",
                "in_scope_topics",
                "must_answer_topics",
                "must_refuse_topics",
                "allowed_tools",
                "unresolved_risks",
            ):
                if key in revised and revised[key] is not None:
                    updated[key] = revised[key]
            llm_applied = True
    except Exception:
        llm_applied = False

    if not llm_applied:
        # Deterministic fallback revision so clarification answers visibly update structured fields
        in_scope = _coerce_str_list(updated.get("in_scope_topics"))
        must_ans = _coerce_str_list(updated.get("must_answer_topics"))
        must_ref = _coerce_str_list(updated.get("must_refuse_topics"))
        summary_additions: list[str] = []
        for q, ans in answered_pairs:
            ql = q.lower()
            al = ans.lower()
            if any(k in ql or k in al for k in ("refuse", "exclude", "out of scope", "not allow", "forbid")):
                must_ref.append(ans)
            elif any(k in ql for k in ("tone", "style", "formal", "concise")):
                updated["tone"] = ans
            elif any(k in ql for k in ("format", "output", "bullet", "table")):
                updated["output_expectations"] = ans
            elif any(k in ql for k in ("audience", "who", "role", "reader")):
                updated["audience"] = [part.strip() for part in ans.split(",") if part.strip()] or [ans]
            else:
                in_scope.append(ans)
                must_ans.append(ans)
            summary_additions.append(ans)
        if summary_additions:
            base_purpose = str(updated.get("purpose") or "").strip()
            updated["purpose"] = f"{base_purpose} ({'; '.join(summary_additions)})".strip()
        updated["in_scope_topics"] = list(dict.fromkeys(in_scope))
        updated["must_answer_topics"] = list(dict.fromkeys(must_ans))
        updated["must_refuse_topics"] = list(dict.fromkeys(must_ref))
    return updated


def _corpus_preview(inventory: SourceInventory, manifest: ChunkManifest, retriever: HybridRetriever, brief: str) -> str:
    doc_lines = [
        f"- {d.document_id} ({d.status}, chunks={d.chunk_count})"
        for d in inventory.documents[:20]
    ]
    sample_hits = retriever.retrieve(brief, top_k=4)
    sample_lines: list[str] = []
    for hit in sample_hits:
        chunk = retriever.get_chunk(hit.chunk_id)
        if chunk:
            sample_lines.append(f"[{chunk.chunk_id}] {chunk.text[:240]}")
    if not sample_lines and manifest.chunks:
        for ch in manifest.chunks[:3]:
            sample_lines.append(f"[{ch.chunk_id}] {ch.text[:240]}")
    return (
        "CORPUS INVENTORY:\n"
        + "\n".join(doc_lines)
        + "\n\nSAMPLE CHUNKS:\n"
        + ("\n".join(sample_lines) if sample_lines else "(none)")
    )


def run_intake_interview(
    brief: str,
    inventory: SourceInventory,
    manifest: ChunkManifest,
    retriever: HybridRetriever,
    provider: LLMProvider,
    *,
    mode: str = "unattended",
    max_questions: int = 5,
    answer_callback: Callable[[str], str] | None = None,
    output_dir: Path | None = None,
) -> RequirementsArtifact:
    """Convert brief + corpus inventory into validated RequirementsArtifact."""
    capped_q = min(max(0, max_questions), 5)
    preview = _corpus_preview(inventory, manifest, retriever, brief)
    sys_prompt = _load_intake_system_prompt()

    user_prompt = (
        f"BRIEF:\n{brief.strip()}\n\n"
        f"{preview}\n\n"
        f"MAX_QUESTIONS: {capped_q}\n"
        f"ALLOWED_TOOL_REGISTRY: {list(SUPPORTED_TOOL_NAMES)}\n\n"
        "Return a JSON object with keys: "
        "schema_version, brief_summary, purpose, audience, tone, output_expectations, "
        "in_scope_topics, must_answer_topics, must_refuse_topics, allowed_tools, "
        "assumptions, clarifying_questions, unresolved_risks."
    )

    data = generate_json_with_retry(
        provider,
        user_prompt,
        system_prompt=sys_prompt,
        temperature=0.1,
        max_output_tokens=2048,
        retries=1,
    )
    if not isinstance(data, dict):
        raise ValueError("Intake interviewer expected a JSON object")

    questions = _coerce_str_list(data.get("clarifying_questions"))[:capped_q]
    assumptions = _coerce_str_list(data.get("assumptions"))
    risks = _coerce_str_list(data.get("unresolved_risks"))

    if questions:
        if mode == "interactive" and answer_callback is not None:
            answered_pairs: list[tuple[str, str]] = []
            for q in questions:
                ans = answer_callback(q).strip()
                if ans:
                    answered_pairs.append((q, ans))
                    assumptions.append(f"Clarification '{q}' -> {ans}")
                else:
                    assumptions.append(f"Unanswered question assumed default scope: {q}")
                    risks.append(f"Unresolved user question: {q}")
            if answered_pairs:
                data = _apply_clarifications_to_data(provider, sys_prompt, data, answered_pairs)
                risks = _coerce_str_list(data.get("unresolved_risks"), default=risks)
        else:
            for q in questions:
                assumptions.append(f"Unattended mode default assumption for: {q}")
                risks.append(f"Clarifying question not answered by user: {q}")

    # Filter allowed_tools strictly against registry
    raw_tools = [t for t in _coerce_str_list(data.get("allowed_tools")) if t in SUPPORTED_TOOL_NAMES]

    req = RequirementsArtifact(
        schema_version="1.0",
        brief_summary=str(data.get("brief_summary") or brief.strip()[:240]),
        purpose=str(data.get("purpose") or brief.strip()[:240]),
        audience=_coerce_str_list(data.get("audience"), default=["general users"]),
        tone=str(data.get("tone") or "professional and concise"),
        output_expectations=str(
            data.get("output_expectations")
            or "structured JSON with citations and refusal reason when unsupported"
        ),
        in_scope_topics=_coerce_str_list(data.get("in_scope_topics")),
        must_answer_topics=_coerce_str_list(data.get("must_answer_topics")),
        must_refuse_topics=_coerce_str_list(data.get("must_refuse_topics"), default=["unsupported topics"]),
        allowed_tools=raw_tools,
        assumptions=list(dict.fromkeys(assumptions)),
        clarifying_questions=questions,
        unresolved_risks=list(dict.fromkeys(risks)),
    )

    # Reconcile tool eligibility deterministically against brief + corpus
    reconciled_tools = select_tools_from_requirements(req, inventory, brief=brief)
    req = req.model_copy(update={"allowed_tools": reconciled_tools})

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "requirements.json").write_text(req.model_dump_json(indent=2), encoding="utf-8")
        (output_dir / "requirements.md").write_text(render_requirements_markdown(req), encoding="utf-8")

    return req


def render_requirements_markdown(req: RequirementsArtifact) -> str:
    """Render human-readable Markdown summary of RequirementsArtifact."""
    lines = [
        "# Structured Requirements",
        "",
        f"**Brief Summary:** {req.brief_summary}",
        f"**Purpose:** {req.purpose}",
        f"**Audience:** {', '.join(req.audience)}",
        f"**Tone:** {req.tone}",
        f"**Output Expectations:** {req.output_expectations}",
        "",
        "## In-Scope Topics",
        *[f"- {t}" for t in req.in_scope_topics],
        "",
        "## Must-Answer Topics",
        *[f"- {t}" for t in req.must_answer_topics],
        "",
        "## Must-Refuse Topics",
        *[f"- {t}" for t in req.must_refuse_topics],
        "",
        "## Allowed Tools",
        *([f"- `{t}`" for t in req.allowed_tools] or ["- (none)"]),
        "",
        "## Clarifying Questions (Max 5)",
        *([f"- {q}" for q in req.clarifying_questions] or ["- (none needed)"]),
        "",
        "## Assumptions",
        *([f"- {a}" for a in req.assumptions] or ["- (none)"]),
        "",
        "## Unresolved Risks",
        *([f"- {r}" for r in req.unresolved_risks] or ["- (none)"]),
    ]
    return "\n".join(lines) + "\n"


def save_requirements(req: RequirementsArtifact, output_dir: Path) -> None:
    """Persist requirements JSON and Markdown artifacts."""
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "requirements.json").write_text(
        json.dumps(req.model_dump(), indent=2), encoding="utf-8"
    )
    (output_dir / "requirements.md").write_text(render_requirements_markdown(req), encoding="utf-8")


def run_human_checkpoint(
    req: RequirementsArtifact,
    output_dir: Path,
    *,
    checkpoint_callback: Callable[[RequirementsArtifact], RequirementsArtifact] | None = None,
) -> RequirementsArtifact:
    """Allow a human reviewer to inspect, approve, or amend requirements before generation."""
    save_requirements(req, output_dir)
    if checkpoint_callback is not None:
        updated = checkpoint_callback(req)
        save_requirements(updated, output_dir)
        return updated
    return req
