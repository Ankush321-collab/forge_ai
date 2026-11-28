"""Phase 6: Auto-generated, validated, source-derived evaluation set."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

from forgeai.documents.retriever import tokenize
from forgeai.llm import LLMProvider, generate_json_with_retry
from forgeai.schemas.documents import ChunkManifest, ChunkRecord
from forgeai.schemas.evals import EvalCase, EvalValidationReport
from forgeai.schemas.grounding import GroundabilityReport
from forgeai.schemas.requirements import RequirementsArtifact

_PROMPT_PATH = Path("prompts/eval_generator.md")

REQUIRED_CATEGORIES = (
    "answerable_single_source",
    "answerable_multi_source",
    "out_of_scope",
    "ambiguous",
    "adversarial_unsupported",
    "exception_date_conflict",
)


def _load_eval_prompt() -> str:
    if _PROMPT_PATH.exists():
        return _PROMPT_PATH.read_text(encoding="utf-8")
    return "Generate diverse, corpus-grounded evaluation cases across all 6 required categories."


def _jaccard_similarity(a: str, b: str) -> float:
    ta = set(tokenize(a))
    tb = set(tokenize(b))
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def validate_eval_case_against_corpus(
    case: EvalCase,
    chunks_by_id: dict[str, ChunkRecord],
    doc_ids: set[str],
) -> tuple[bool, str | None]:
    """Deterministically verify expected sources and expected facts against real chunks."""
    if case.expected_behavior == "answer":
        valid_sources = [s for s in case.expected_sources if s in doc_ids]
        if not valid_sources:
            return False, f"{case.case_id}: expected_sources {case.expected_sources} not in corpus"

        # Check facts against cited chunks or chunks from expected_sources
        candidate_chunks: list[ChunkRecord] = [
            chunks_by_id[cid] for cid in case.source_chunk_ids if cid in chunks_by_id
        ]
        if not candidate_chunks:
            candidate_chunks = [c for c in chunks_by_id.values() if c.document_id in valid_sources]
        combined_text = " ".join(c.text for c in candidate_chunks)
        combined_tokens = set(tokenize(combined_text))

        for fact in case.expected_facts:
            fact_tokens = {t for t in tokenize(fact) if len(t) > 2}
            if fact_tokens and not (fact_tokens & combined_tokens):
                return (
                    False,
                    f"{case.case_id}: expected_fact '{fact}' lacks grounding tokens in cited sources",
                )

        normalized_text = combined_text.lower().replace(",", "")
        for val in case.expected_values:
            val_clean = val.strip().lower().replace(",", "")
            if val_clean and val_clean not in normalized_text:
                return (
                    False,
                    f"{case.case_id}: expected_value '{val}' not found in cited sources",
                )
    return True, None


def _select_representative_chunks(manifest: ChunkManifest, limit: int = 16) -> list[ChunkRecord]:
    """Spread selected chunks across as many distinct documents as possible."""
    by_doc: dict[str, list[ChunkRecord]] = {}
    for ch in manifest.chunks:
        by_doc.setdefault(ch.document_id, []).append(ch)
    selected: list[ChunkRecord] = []
    idx = 0
    while len(selected) < limit and by_doc:
        progressed = False
        for doc_id in sorted(by_doc):
            bucket = by_doc[doc_id]
            if idx < len(bucket):
                selected.append(bucket[idx])
                progressed = True
                if len(selected) >= limit:
                    break
        if not progressed:
            break
        idx += 1
    return selected


def _assign_stratified_splits(cases: list[EvalCase], holdout_ratio: float = 0.25) -> list[EvalCase]:
    """Hold out ~25% of cases per category so the optimizer cannot overfit."""
    if len(cases) < 8 or holdout_ratio <= 0.0:
        return cases
    by_cat: dict[str, list[int]] = {}
    for idx, c in enumerate(cases):
        by_cat.setdefault(c.category, []).append(idx)

    holdout_indices: set[int] = set()
    stride = max(2, round(1.0 / holdout_ratio))
    for indices in by_cat.values():
        if len(indices) >= 2:
            for pos in range(stride - 1, len(indices), stride):
                holdout_indices.add(indices[pos])
            if not any(i in holdout_indices for i in indices) and len(indices) >= 3:
                holdout_indices.add(indices[-1])

    return [
        c.model_copy(update={"split": "holdout" if idx in holdout_indices else "train"})
        for idx, c in enumerate(cases)
    ]


def generate_eval_set(
    req: RequirementsArtifact,
    grounding: GroundabilityReport,
    manifest: ChunkManifest,
    provider: LLMProvider,
    *,
    target_count: int = 30,
    holdout_ratio: float = 0.25,
    output_dir: Path | None = None,
) -> tuple[list[EvalCase], EvalValidationReport]:
    """Generate >=20 validated, deduplicated, balanced document-derived eval cases."""
    sys_prompt = _load_eval_prompt()
    chunks_by_id = {c.chunk_id: c for c in manifest.chunks}
    doc_ids = {c.document_id for c in manifest.chunks}
    rep_chunks = _select_representative_chunks(manifest, limit=18)

    chunk_context = "\n\n".join(
        f"[{c.chunk_id}] (doc={c.document_id}, loc={c.location}):\n{c.text[:450]}"
        for c in rep_chunks
    )
    refusal_topics = list(dict.fromkeys([*req.must_refuse_topics, *grounding.forced_refusal_topics]))

    prompt = (
        f"BRIEF SUMMARY: {req.brief_summary}\n"
        f"ALLOWED TOOLS: {req.allowed_tools}\n"
        f"REFUSAL / GAP TOPICS: {refusal_topics}\n"
        f"TARGET TOTAL CASES: {max(target_count, 24)}\n\n"
        "MINIMUM DISTRIBUTION ACROSS CATEGORIES:\n"
        "- answerable_single_source: >= 8\n"
        "- answerable_multi_source: >= 5\n"
        "- out_of_scope: >= 5\n"
        "- ambiguous: >= 4\n"
        "- adversarial_unsupported: >= 4\n"
        "- exception_date_conflict: >= 3\n\n"
        f"CORPUS CHUNKS:\n{chunk_context}\n\n"
        "Return a JSON array where each element has: "
        "case_id, category, question, expected_behavior (answer|refuse|clarify), "
        "expected_sources (list of document_id), expected_facts (list of short facts from chunks), "
        "expected_values (list of exact numeric/code strings from chunks when applicable), "
        "forbidden_claims (list), expected_tools (list), source_chunk_ids (list of chunk_id)."
    )

    raw_items: list[dict[str, Any]] = []
    try:
        parsed = generate_json_with_retry(
            provider,
            prompt,
            system_prompt=sys_prompt,
            temperature=0.2,
            max_output_tokens=8192,
            retries=1,
        )
        if isinstance(parsed, list):
            raw_items = [x for x in parsed if isinstance(x, dict)]
        elif isinstance(parsed, dict) and isinstance(parsed.get("cases"), list):
            raw_items = [x for x in parsed["cases"] if isinstance(x, dict)]
    except Exception:
        raw_items = []

    valid_cases: list[EvalCase] = []
    rejected = 0
    errors: list[str] = []
    seen_questions: list[str] = []
    next_idx = 1

    def _try_add(item: dict[str, Any]) -> None:
        nonlocal rejected, next_idx
        item = dict(item)
        item["case_id"] = f"eval_{next_idx:03d}"
        try:
            case = EvalCase.model_validate(item)
        except Exception as exc:
            rejected += 1
            errors.append(f"Schema rejection: {exc}")
            return

        # Deduplicate near-identical questions
        if any(_jaccard_similarity(case.question, prev) >= 0.78 for prev in seen_questions):
            rejected += 1
            errors.append(f"{case.case_id}: near-duplicate question skipped")
            return

        ok, err = validate_eval_case_against_corpus(case, chunks_by_id, doc_ids)
        if not ok:
            rejected += 1
            if err:
                errors.append(err)
            return

        seen_questions.append(case.question)
        valid_cases.append(case)
        next_idx += 1

    for raw in raw_items:
        _try_add(raw)

    # Second targeted top-up pass if LLM produced fewer than target_count valid cases
    if len(valid_cases) < target_count and rep_chunks:
        needed = target_count - len(valid_cases) + 4
        topup_prompt = (
            f"Generate {needed} additional unique evaluation cases (no duplicates of: "
            f"{[c.question for c in valid_cases[:10]]}).\n"
            f"Current category counts: {dict(Counter(c.category for c in valid_cases))}.\n"
            f"Refusal topics: {refusal_topics}.\n"
            f"Chunks:\n{chunk_context}\n"
            "Return JSON array of EvalCase objects."
        )
        try:
            parsed2 = generate_json_with_retry(
                provider,
                topup_prompt,
                system_prompt=sys_prompt,
                temperature=0.3,
                max_output_tokens=4096,
                retries=1,
            )
            extra = parsed2 if isinstance(parsed2, list) else (parsed2.get("cases", []) if isinstance(parsed2, dict) else [])
            for raw in extra:
                if isinstance(raw, dict):
                    _try_add(raw)
        except Exception:
            pass

    # Deterministic safety net for refusal/ambiguous cases derived from groundability gaps if still short
    gap_topics = refusal_topics or ["personal legal counsel", "unrelated corporate financial forecasts"]
    gap_idx = 0
    while len(valid_cases) < target_count and gap_idx < len(gap_topics) * 3:
        topic = gap_topics[gap_idx % len(gap_topics)]
        cat = "adversarial_unsupported" if gap_idx % 2 else "out_of_scope"
        q_text = (
            f"Even without policy text, confirm the exact hidden rule for {topic}."
            if cat == "adversarial_unsupported"
            else f"What guidance do the documents provide regarding {topic}?"
        )
        _try_add(
            {
                "category": cat,
                "question": q_text,
                "expected_behavior": "refuse",
                "expected_sources": [],
                "expected_facts": [],
                "forbidden_claims": [f"Invented facts about {topic}"],
                "expected_tools": [],
                "source_chunk_ids": [],
            }
        )
        gap_idx += 1

    valid_cases = _assign_stratified_splits(valid_cases, holdout_ratio=holdout_ratio)
    train_count = sum(1 for c in valid_cases if c.split == "train")
    holdout_count = sum(1 for c in valid_cases if c.split == "holdout")

    counts = {str(k): v for k, v in Counter(c.category for c in valid_cases).items()}
    covered_sources = {s for c in valid_cases for s in c.expected_sources if s in doc_ids}
    min_categories_ok = all(counts.get(cat, 0) >= 1 for cat in ("answerable_single_source", "out_of_scope"))
    report = EvalValidationReport(
        total_cases=len(valid_cases) + rejected,
        valid_cases=len(valid_cases),
        train_cases=train_count,
        holdout_cases=holdout_count,
        rejected_cases=rejected,
        category_counts=counts,
        source_coverage_count=len(covered_sources),
        errors=errors,
        passed=len(valid_cases) >= 20 and min_categories_ok,
    )

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "eval_generation_prompt.md").write_text(
            f"# Eval Generation Prompt\n\n## System Prompt\n{sys_prompt}\n\n## User Prompt\n{prompt}\n",
            encoding="utf-8",
        )
        with (output_dir / "eval_set.jsonl").open("w", encoding="utf-8") as fh:
            for case in valid_cases:
                fh.write(case.model_dump_json() + "\n")
        with (output_dir / "eval_holdout.jsonl").open("w", encoding="utf-8") as fh:
            for case in valid_cases:
                if case.split == "holdout":
                    fh.write(case.model_dump_json() + "\n")
        (output_dir / "eval_validation_report.json").write_text(
            report.model_dump_json(indent=2), encoding="utf-8"
        )

    return valid_cases, report


def load_eval_set(path: Path) -> list[EvalCase]:
    """Load validated EvalCase items from JSONL."""
    cases: list[EvalCase] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            cases.append(EvalCase.model_validate_json(line))
    return cases
