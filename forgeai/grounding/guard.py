"""Phase 3: Source Groundability Guard preventing unsupported expertise."""

from __future__ import annotations

from pathlib import Path

from forgeai.documents.retriever import HybridRetriever, tokenize
from forgeai.llm import LLMProvider, generate_json_with_retry
from forgeai.schemas.common import EvidenceRef
from forgeai.schemas.grounding import (
    GroundabilityClaim,
    GroundabilityReport,
    GroundabilityStatus,
)
from forgeai.schemas.requirements import RequirementsArtifact

_PROMPT_PATH = Path("prompts/groundability.md")
_VALID_STATUSES: set[str] = {"SUPPORTED", "PARTIALLY_SUPPORTED", "UNSUPPORTED", "OUT_OF_SCOPE"}


def _load_grounding_prompt() -> str:
    if _PROMPT_PATH.exists():
        return _PROMPT_PATH.read_text(encoding="utf-8")
    return (
        "Verify each requested capability claim strictly against retrieved chunk excerpts. "
        "Title-only similarity or empty retrieval must be marked UNSUPPORTED."
    )


def _extract_claims(req: RequirementsArtifact) -> list[str]:
    candidates = [*req.must_answer_topics, *req.in_scope_topics]
    seen: set[str] = set()
    claims: list[str] = []
    for item in candidates:
        cleaned = item.strip()
        key = cleaned.lower()
        if cleaned and key not in seen:
            seen.add(key)
            claims.append(cleaned)
    if not claims and req.brief_summary:
        claims.append(req.brief_summary)
    return claims


def _has_real_content_overlap(claim: str, chunk_text: str) -> bool:
    claim_tokens = {t for t in tokenize(claim) if len(t) > 2}
    chunk_tokens = set(tokenize(chunk_text))
    return bool(claim_tokens & chunk_tokens)


def run_groundability_guard(
    req: RequirementsArtifact,
    retriever: HybridRetriever,
    provider: LLMProvider,
    *,
    top_k: int = 4,
    min_score: float = 0.15,
    output_dir: Path | None = None,
) -> GroundabilityReport:
    """Verify every requested capability claim against real indexed chunks."""
    claims = _extract_claims(req)
    sys_prompt = _load_grounding_prompt()
    must_refuse_lower = {t.lower() for t in req.must_refuse_topics}

    evaluated: list[GroundabilityClaim] = []
    capability_gaps: list[str] = []
    forced_refusals: list[str] = []

    for claim in claims:
        if claim.lower() in must_refuse_lower:
            evaluated.append(
                GroundabilityClaim(
                    claim=claim,
                    status="OUT_OF_SCOPE",
                    evidence=[],
                    recommended_behavior="refuse_and_explain_gap",
                    rationale="Explicitly listed in must_refuse_topics.",
                )
            )
            forced_refusals.append(claim)
            continue

        hits = retriever.retrieve(claim, top_k=top_k, min_score=min_score)
        real_hits: list[EvidenceRef] = []
        evidence_blocks: list[str] = []
        for hit in hits:
            chunk = retriever.get_chunk(hit.chunk_id)
            if chunk is None:
                continue
            # Reject title-only / empty-content matches deterministically
            if _has_real_content_overlap(claim, chunk.text) or (hit.score is not None and hit.score >= 0.45):
                real_hits.append(
                    EvidenceRef(
                        document_id=chunk.document_id,
                        chunk_id=chunk.chunk_id,
                        score=hit.score,
                        location=chunk.location,
                        excerpt=chunk.text[:240],
                    )
                )
                evidence_blocks.append(f"[{chunk.chunk_id}] (doc={chunk.document_id}): {chunk.text[:500]}")

        if not real_hits:
            evaluated.append(
                GroundabilityClaim(
                    claim=claim,
                    status="UNSUPPORTED",
                    evidence=[],
                    recommended_behavior="refuse_and_explain_gap",
                    rationale="No real chunk content in the corpus matched this claim.",
                )
            )
            capability_gaps.append(f"Unsupported claim '{claim}': no supporting source chunks found.")
            forced_refusals.append(claim)
            continue

        prompt = (
            f"CLAIM: {claim}\n\n"
            "RETRIEVED CHUNK EXCERPTS:\n"
            + "\n".join(evidence_blocks)
            + "\n\nReturn JSON: {\"status\": ..., \"cited_chunk_ids\": [...], "
            "\"recommended_behavior\": ..., \"rationale\": ...}"
        )
        parsed = generate_json_with_retry(
            provider,
            prompt,
            system_prompt=sys_prompt,
            temperature=0.0,
            max_output_tokens=1024,
            retries=1,
        )
        if not isinstance(parsed, dict):
            parsed = {}

        raw_status = str(parsed.get("status", "PARTIALLY_SUPPORTED")).upper()
        status: GroundabilityStatus = (
            raw_status if raw_status in _VALID_STATUSES else "PARTIALLY_SUPPORTED"  # type: ignore[assignment]
        )

        # Keep only citations that actually exist in real_hits / manifest
        valid_by_id = {ev.chunk_id: ev for ev in real_hits}
        cited_ids = [cid for cid in (parsed.get("cited_chunk_ids") or []) if cid in valid_by_id]
        chosen_evidence = [valid_by_id[cid] for cid in cited_ids] if cited_ids else real_hits[:2]

        # Enforce design rule: SUPPORTED requires real chunks
        if status == "SUPPORTED" and not chosen_evidence:
            status = "UNSUPPORTED"

        if status in ("UNSUPPORTED", "OUT_OF_SCOPE"):
            rec_behavior = "refuse_and_explain_gap"
            capability_gaps.append(f"{status} claim '{claim}': {parsed.get('rationale', 'not in corpus')}")
            forced_refusals.append(claim)
        elif status == "PARTIALLY_SUPPORTED":
            rec_behavior = str(parsed.get("recommended_behavior") or "answer_with_caveat")
            capability_gaps.append(f"Partially supported claim '{claim}': {parsed.get('rationale', 'missing details')}")
        else:
            rec_behavior = str(parsed.get("recommended_behavior") or "answer_with_citation")

        evaluated.append(
            GroundabilityClaim(
                claim=claim,
                status=status,
                evidence=chosen_evidence if status != "UNSUPPORTED" else [],
                recommended_behavior=rec_behavior,
                rationale=str(parsed.get("rationale") or ""),
            )
        )

    summary = (
        f"Evaluated {len(evaluated)} claim(s): "
        f"{sum(1 for c in evaluated if c.status == 'SUPPORTED')} supported, "
        f"{sum(1 for c in evaluated if c.status == 'PARTIALLY_SUPPORTED')} partially supported, "
        f"{sum(1 for c in evaluated if c.status in ('UNSUPPORTED', 'OUT_OF_SCOPE'))} unsupported/out-of-scope."
    )

    report = GroundabilityReport(
        claims=evaluated,
        capability_gaps=capability_gaps,
        forced_refusal_topics=list(dict.fromkeys(forced_refusals)),
        summary=summary,
    )

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "groundability_report.json").write_text(
            report.model_dump_json(indent=2), encoding="utf-8"
        )
        (output_dir / "groundability_report.md").write_text(
            render_groundability_markdown(report), encoding="utf-8"
        )

    return report


def render_groundability_markdown(report: GroundabilityReport) -> str:
    """Render human-readable capability-gap and groundability report."""
    lines = [
        "# Source Groundability Report",
        "",
        report.summary,
        "",
        "## Claim Verification",
    ]
    for item in report.claims:
        ev_str = ", ".join(e.chunk_id for e in item.evidence) or "none"
        lines.append(
            f"- **{item.status}** — {item.claim} (behavior: `{item.recommended_behavior}`, evidence: {ev_str})"
        )
        if item.rationale:
            lines.append(f"  - Rationale: {item.rationale}")
    lines.extend(["", "## Capability Gaps"])
    lines.extend([f"- {g}" for g in report.capability_gaps] or ["- (none)"])
    lines.extend(["", "## Forced Refusal Topics"])
    lines.extend([f"- {t}" for t in report.forced_refusal_topics] or ["- (none)"])
    return "\n".join(lines) + "\n"
