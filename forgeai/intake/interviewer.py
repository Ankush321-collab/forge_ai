"""Phase 2: Intake interviewer producing structured requirements with <=5 questions."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

from forgeai.documents.retriever import HybridRetriever
from forgeai.llm import LLMProvider, generate_json_with_retry
from forgeai.registry.tools import SUPPORTED_TOOL_NAMES, select_tools_from_requirements
from forgeai.schemas.documents import ChunkManifest, SourceInventory
from forgeai.schemas.requirements import RequirementsArtifact

_PROMPT_PATH = Path("prompts/requirements.md")


def _load_intake_system_prompt() -> str:
    if _PROMPT_PATH.exists():
        return _PROMPT_PATH.read_text(encoding="utf-8")
    return (
        "Extract structured requirements JSON (RequirementsArtifact) from the brief and corpus. "
        "Ask at most 5 clarifying questions only when material ambiguity exists."
    )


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

    questions = list(data.get("clarifying_questions") or [])[:capped_q]
    assumptions = list(data.get("assumptions") or [])
    risks = list(data.get("unresolved_risks") or [])

    if questions:
        if mode == "interactive" and answer_callback is not None:
            answered_pairs: list[str] = []
            for q in questions:
                ans = answer_callback(q).strip()
                if ans:
                    answered_pairs.append(f"Clarification '{q}' -> {ans}")
                else:
                    assumptions.append(f"Unanswered question assumed default scope: {q}")
                    risks.append(f"Unresolved user question: {q}")
            assumptions.extend(answered_pairs)
        else:
            for q in questions:
                assumptions.append(f"Unattended mode default assumption for: {q}")
                risks.append(f"Clarifying question not answered by user: {q}")

    # Filter allowed_tools strictly against registry
    raw_tools = [str(t) for t in (data.get("allowed_tools") or []) if str(t) in SUPPORTED_TOOL_NAMES]

    req = RequirementsArtifact(
        schema_version="1.0",
        brief_summary=str(data.get("brief_summary") or brief.strip()[:240]),
        purpose=str(data.get("purpose") or brief.strip()[:240]),
        audience=[str(a) for a in (data.get("audience") or ["general users"])],
        tone=str(data.get("tone") or "professional and concise"),
        output_expectations=str(
            data.get("output_expectations")
            or "structured JSON with citations and refusal reason when unsupported"
        ),
        in_scope_topics=[str(x) for x in (data.get("in_scope_topics") or [])],
        must_answer_topics=[str(x) for x in (data.get("must_answer_topics") or [])],
        must_refuse_topics=[str(x) for x in (data.get("must_refuse_topics") or ["unsupported topics"])],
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
