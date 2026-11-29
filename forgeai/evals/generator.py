"""Phase 6: Auto-generated, validated, source-derived evaluation set."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

from forgeai.documents.retriever import tokenize
from forgeai.llm import BudgetExhaustedError, LLMProvider, generate_json_with_retry
from forgeai.resources import load_prompt_resource
from forgeai.schemas.documents import ChunkManifest, ChunkRecord
from forgeai.schemas.evals import EvalCase, EvalValidationReport
from forgeai.schemas.grounding import GroundabilityReport
from forgeai.schemas.requirements import RequirementsArtifact

REQUIRED_CATEGORIES = (
    "answerable_single_source",
    "answerable_multi_source",
    "out_of_scope",
    "ambiguous",
    "adversarial_unsupported",
    "exception_date_conflict",
)

DEFAULT_CATEGORY_MINIMUMS: dict[str, int] = {
    "answerable_single_source": 6,
    "answerable_multi_source": 4,
    "out_of_scope": 4,
    "ambiguous": 3,
    "adversarial_unsupported": 3,
    "exception_date_conflict": 2,
}

_STOPWORDS = {
    "the", "and", "for", "are", "with", "that", "this", "from", "not", "must",
    "per", "can", "all", "any", "into", "when", "only", "have", "has", "was",
    "were", "will", "shall", "may", "than", "then", "also", "about", "under",
    "over", "above", "below", "between", "within", "after", "before",
}


def _load_eval_prompt() -> str:
    return load_prompt_resource("eval_generator.md")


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
    """Strictly verify expected sources, real chunk IDs, facts, and values against chunks."""
    if case.expected_behavior == "answer":
        missing_sources = [s for s in case.expected_sources if s not in doc_ids]
        if missing_sources or not case.expected_sources:
            return False, f"{case.case_id}: invalid expected_sources {case.expected_sources}"

        if not case.source_chunk_ids:
            return False, f"{case.case_id}: answerable case must specify real source_chunk_ids"

        invalid_cids = [cid for cid in case.source_chunk_ids if cid not in chunks_by_id]
        if invalid_cids:
            return False, f"{case.case_id}: unknown source_chunk_ids {invalid_cids}"

        candidate_chunks = [chunks_by_id[cid] for cid in case.source_chunk_ids]
        represented_docs = {c.document_id for c in candidate_chunks}
        unrepresented = [s for s in case.expected_sources if s not in represented_docs]
        if unrepresented:
            return (
                False,
                f"{case.case_id}: expected_sources {unrepresented} not represented by source_chunk_ids",
            )

        combined_text = " ".join(c.text for c in candidate_chunks)
        combined_tokens = set(tokenize(combined_text))

        for fact in case.expected_facts:
            raw_toks = tokenize(fact)
            num_toks = [t for t in raw_toks if any(ch.isdigit() for ch in t)]
            meaningful = [t for t in raw_toks if len(t) > 2 and t not in _STOPWORDS]
            if not meaningful:
                meaningful = [t for t in raw_toks if len(t) > 1]
            if meaningful:
                matched = sum(1 for t in meaningful if t in combined_tokens)
                min_req = 2 if len(meaningful) >= 2 else 1
                if matched < min_req or (matched / len(meaningful)) < 0.6:
                    return (
                        False,
                        f"{case.case_id}: expected_fact '{fact}' lacks strict grounding ({matched}/{len(meaningful)} tokens) in cited chunks",
                    )
            missing_nums = [nt for nt in num_toks if nt not in combined_tokens]
            if missing_nums:
                return (
                    False,
                    f"{case.case_id}: expected_fact '{fact}' numeric token(s) {missing_nums} missing from cited chunks",
                )

        normalized_text = combined_text.lower().replace(",", "")
        for val in case.expected_values:
            val_clean = val.strip().lower().replace(",", "")
            if val_clean and val_clean not in normalized_text:
                return (
                    False,
                    f"{case.case_id}: expected_value '{val}' not found in cited chunks",
                )
    return True, None


def _select_representative_chunks(
    manifest: ChunkManifest,
    limit: int | None = None,
    topics: list[str] | None = None,
) -> list[ChunkRecord]:
    """Ensure every indexed document contributes chunks, prioritized by topic relevance."""
    by_doc: dict[str, list[ChunkRecord]] = {}
    for ch in manifest.chunks:
        by_doc.setdefault(ch.document_id, []).append(ch)
    if not by_doc:
        return []

    effective_limit = max(limit or 24, len(by_doc) * 2)
    effective_limit = min(effective_limit, len(manifest.chunks))
    selected: list[ChunkRecord] = []
    seen_ids: set[str] = set()

    # Pass 1: guarantee at least one chunk from EVERY document (topic match first when available)
    topic_tokens = {tok for t in (topics or []) for tok in tokenize(t) if tok not in _STOPWORDS}
    for doc_id in sorted(by_doc):
        bucket = by_doc[doc_id]
        chosen = bucket[0]
        if topic_tokens:
            chosen = max(bucket, key=lambda c: len(set(tokenize(c.text)) & topic_tokens))
        selected.append(chosen)
        seen_ids.add(chosen.chunk_id)
        if len(selected) >= max(effective_limit, len(by_doc)):
            break

    # Pass 2: round-robin additional chunks across documents up to effective_limit
    idx = 0
    while len(selected) < effective_limit:
        progressed = False
        for doc_id in sorted(by_doc):
            bucket = by_doc[doc_id]
            while idx < len(bucket) and bucket[idx].chunk_id in seen_ids:
                break
            if idx < len(bucket) and bucket[idx].chunk_id not in seen_ids:
                selected.append(bucket[idx])
                seen_ids.add(bucket[idx].chunk_id)
                progressed = True
                if len(selected) >= effective_limit:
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
    category_minimums: dict[str, int] | None = None,
    output_dir: Path | None = None,
) -> tuple[list[EvalCase], EvalValidationReport]:
    """Generate >=20 validated, deduplicated, balanced document-derived eval cases."""
    sys_prompt = _load_eval_prompt()
    chunks_by_id = {c.chunk_id: c for c in manifest.chunks}
    doc_ids = {c.document_id for c in manifest.chunks}
    topics = [*req.must_answer_topics, *req.in_scope_topics]
    rep_chunks = _select_representative_chunks(
        manifest,
        limit=max(24, len(doc_ids) * 2),
        topics=topics,
    )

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
        raw_ev = item.get("expected_values")
        if isinstance(raw_ev, dict):
            item["expected_values"] = [str(v) for v in raw_ev.values() if v not in (None, "")]
        elif isinstance(raw_ev, list):
            item["expected_values"] = [str(v) for v in raw_ev if v not in (None, "")]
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

    required_mins = dict(category_minimums or DEFAULT_CATEGORY_MINIMUMS)

    # Up to 2 targeted top-up passes if total < target_count OR any category minimum is short
    for _topup_round in range(2):
        counts_pre = {str(k): v for k, v in Counter(c.category for c in valid_cases).items()}
        missing_cats = {
            cat: req_min - counts_pre.get(cat, 0)
            for cat, req_min in required_mins.items()
            if counts_pre.get(cat, 0) < req_min
        }
        if not ((len(valid_cases) < target_count or missing_cats) and rep_chunks):
            break
        focus_cats = list(missing_cats.keys())
        needed = max(target_count - len(valid_cases), sum(missing_cats.values()) + len(missing_cats) * 2, 4)
        topup_instruction = (
            f"PRIORITY: ONLY generate cases in these missing categories so each quota is safely met (+2 buffer each): {missing_cats}.\n"
            if missing_cats
            else f"Generate {needed} diverse additional cases.\n"
        )
        topup_prompt = (
            f"Generate {needed} additional unique evaluation cases (no duplicates of: "
            f"{[c.question for c in valid_cases[:15]]}).\n"
            f"{topup_instruction}"
            f"Required categories to prioritize: {focus_cats or list(REQUIRED_CATEGORIES)}.\n"
            "For `answerable_multi_source`, include at least 2 distinct expected_sources and chunk IDs from >=2 documents.\n"
            "For `exception_date_conflict`, quote exact dates, revision numbers, or numeric exception rules directly from the chunks "
            "and list ONLY verbatim chunk facts in `expected_facts` and exact `expected_values`.\n"
            f"Refusal topics: {refusal_topics}.\n"
            f"Chunks:\n{chunk_context}\n"
            "Return JSON array of EvalCase objects with valid source_chunk_ids."
        )
        try:
            parsed2 = generate_json_with_retry(
                provider,
                topup_prompt,
                system_prompt=sys_prompt,
                temperature=0.3 + (0.1 * _topup_round),
                max_output_tokens=4096,
                retries=1,
            )
            extra = parsed2 if isinstance(parsed2, list) else (parsed2.get("cases", []) if isinstance(parsed2, dict) else [])
            for raw in extra:
                if isinstance(raw, dict):
                    _try_add(raw)
        except BudgetExhaustedError:
            raise
        except Exception:
            break

    # Deterministic safety net for refusal cases derived from groundability gaps if total or refusal quotas are short
    gap_topics = refusal_topics or ["personal legal counsel", "unrelated corporate financial forecasts"]
    gap_idx = 0
    max_safety = len(gap_topics) * 4
    while gap_idx < max_safety:
        cur_counts = Counter(c.category for c in valid_cases)
        need_oos = cur_counts.get("out_of_scope", 0) < required_mins.get("out_of_scope", 0)
        need_adv = cur_counts.get("adversarial_unsupported", 0) < required_mins.get("adversarial_unsupported", 0)
        if len(valid_cases) >= target_count and not need_oos and not need_adv:
            break
        topic = gap_topics[gap_idx % len(gap_topics)]
        if need_adv and not need_oos:
            cat = "adversarial_unsupported"
        elif need_oos and not need_adv:
            cat = "out_of_scope"
        else:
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
    total_docs = len(doc_ids)
    doc_cov_ratio = round(len(covered_sources) / total_docs, 4) if total_docs else 0.0

    # Measure topic coverage against must_answer + in_scope topics
    eval_text_tokens = set(
        tokenize(
            " ".join(
                [c.question for c in valid_cases] + [" ".join(c.expected_facts) for c in valid_cases]
            )
        )
    )
    distinct_topics = [t.strip() for t in dict.fromkeys(topics) if t.strip()]
    if distinct_topics:
        covered_topics = 0
        for topic in distinct_topics:
            t_tokens = {tok for tok in tokenize(topic) if tok not in _STOPWORDS}
            if not t_tokens or (t_tokens & eval_text_tokens):
                covered_topics += 1
        topic_cov_ratio = round(covered_topics / len(distinct_topics), 4)
    else:
        topic_cov_ratio = 1.0

    shortfalls: dict[str, str] = {}
    for cat, min_req in required_mins.items():
        actual = counts.get(cat, 0)
        if actual < min_req:
            msg = f"required >= {min_req}, got {actual}"
            shortfalls[cat] = msg
            errors.append(f"Category shortfall [{cat}]: {msg}")

    if len(valid_cases) < 20:
        shortfalls["total_cases"] = f"required >= 20, got {len(valid_cases)}"
        errors.append(f"Total case shortfall: {shortfalls['total_cases']}")
    if total_docs >= 2 and doc_cov_ratio < 0.5:
        shortfalls["document_coverage"] = (
            f"required >= 50% of {total_docs} indexed docs covered, got {len(covered_sources)}/{total_docs}"
        )
        errors.append(f"Document coverage shortfall: {shortfalls['document_coverage']}")

    report = EvalValidationReport(
        total_cases=len(valid_cases) + rejected,
        valid_cases=len(valid_cases),
        train_cases=train_count,
        holdout_cases=holdout_count,
        rejected_cases=rejected,
        category_counts=counts,
        required_minimums=required_mins,
        shortfalls=shortfalls,
        source_coverage_count=len(covered_sources),
        total_indexed_docs=total_docs,
        document_coverage_ratio=doc_cov_ratio,
        topic_coverage_ratio=topic_cov_ratio,
        errors=errors,
        passed=len(valid_cases) >= 20 and len(shortfalls) == 0,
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
