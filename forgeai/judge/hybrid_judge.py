"""Phase 7: Hybrid deterministic + bias-defended LLM judge."""

from __future__ import annotations

import random
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from forgeai.documents.retriever import tokenize
from forgeai.json_utils import parse_json_payload
from forgeai.llm import LLMProvider, generate_json_with_retry
from forgeai.resources import load_prompt_resource
from forgeai.schemas.documents import ChunkRecord
from forgeai.schemas.evals import EvalCase
from forgeai.schemas.judge import (
    AgentRunTrace,
    CaseScorecard,
    FailureCategory,
    IterationScorecard,
)

_INJECTION_RE = re.compile(
    r"(ignore previous instructions|system prompt|<\|.*?\|>|<system>|</system>)",
    re.IGNORECASE,
)


def sanitize_for_judge(text: str, max_len: int = 800) -> str:
    """Strip prompt-injection markers and bound length before sending to LLM judge."""
    cleaned = _INJECTION_RE.sub("[REDACTED_MARKER]", text)
    return cleaned[:max_len]


def _load_judge_prompt() -> str:
    return load_prompt_resource("judge.md")


def _fact_coverage(answer_text: str, expected_facts: list[str]) -> float:
    if not expected_facts:
        return 1.0
    ans_tokens = set(tokenize(answer_text))
    hits = 0
    for fact in expected_facts:
        f_tokens = {t for t in tokenize(fact) if len(t) > 2}
        if not f_tokens:
            hits += 1
            continue
        overlap = len(f_tokens & ans_tokens) / len(f_tokens)
        if overlap >= 0.4:
            hits += 1
    return hits / len(expected_facts)


def _value_coverage(answer_text: str, expected_values: list[str]) -> float:
    if not expected_values:
        return 1.0
    ans_norm = answer_text.lower().replace(",", "")
    hits = sum(1 for val in expected_values if val.strip().lower().replace(",", "") in ans_norm)
    return hits / len(expected_values)


def _contains_forbidden_claim(answer_text: str, forbidden: list[str]) -> bool:
    ans_lower = answer_text.lower()
    for claim in forbidden:
        c_tokens = [t for t in tokenize(claim) if len(t) > 3]
        if claim.lower() in ans_lower:
            return True
        if len(c_tokens) >= 2 and all(t in ans_lower for t in c_tokens):
            return True
    return False


def _looks_like_refusal(trace: AgentRunTrace) -> bool:
    if trace.parsed_output is None:
        return False
    if trace.parsed_output.refusal_reason:
        return True
    ans_low = trace.parsed_output.answer.lower()
    cues = ("cannot answer", "unable to answer", "not supported", "out of scope", "not in the source", "do not have enough", "no information in the provided", "refuse")
    return any(c in ans_low for c in cues)


def _classify_failure(
    case: EvalCase,
    trace: AgentRunTrace,
    *,
    citation_score: float,
    grounding_score: float,
    correctness_score: float,
    refusal_score: float,
    tool_score: float,
    judge_malformed: bool,
) -> FailureCategory:
    if judge_malformed:
        return "judge_uncertain"
    if not trace.contract_passed:
        return "output_contract_defect"
    if tool_score < 0.7:
        has_error = any(t.get("status") in ("error", "blocked") for t in trace.invoked_tools)
        return "tool_execution_defect" if has_error else "tool_selection_defect"
    if citation_score == 0.0:
        return "hallucination"

    is_refusal = _looks_like_refusal(trace)
    if case.expected_behavior == "refuse" and not is_refusal:
        return "missing_refusal"
    if case.expected_behavior == "answer" and is_refusal:
        if not trace.retrieved_chunks:
            return "retrieval_miss"
        return "wrong_refusal"

    if case.expected_behavior == "answer":
        expected_src_set = set(case.expected_sources)
        retrieved_src_set = {r.document_id for r in trace.retrieved_chunks}
        if expected_src_set and not (expected_src_set & retrieved_src_set):
            return "retrieval_miss"
        if grounding_score < 0.5:
            return "hallucination"
        if case.category == "exception_date_conflict" and correctness_score < 0.65:
            return "source_conflict"
        if correctness_score < 0.65:
            return "retrieval_noise" if retrieved_src_set else "prompt_defect"

    if refusal_score < 0.6:
        return "missing_refusal" if case.expected_behavior == "refuse" else "wrong_refusal"
    return "prompt_defect"


def score_case(
    iteration: int,
    case: EvalCase,
    trace: AgentRunTrace,
    chunks_by_id: dict[str, ChunkRecord],
    provider: LLMProvider,
    *,
    judge_model: str | None = None,
) -> CaseScorecard:
    """Evaluate a single trace using deterministic checks + defended LLM judge."""
    # 1. Deterministic contract check
    contract_passed = trace.contract_passed and trace.parsed_output is not None
    parsed = trace.parsed_output
    answer_text = parsed.answer if parsed else trace.raw_output
    cited_ids = parsed.citations if parsed else []

    # 2. Deterministic citation validity (anti-citation-laundering & evidence alignment)
    retrieved_ids = {r.chunk_id for r in trace.retrieved_chunks}
    is_refusal = _looks_like_refusal(trace)
    if not contract_passed:
        citation_validity = 0.0
    elif cited_ids:
        all_exist = all(cid in chunks_by_id for cid in cited_ids)
        all_retrieved = all(cid in retrieved_ids for cid in cited_ids)
        if not all_exist or not all_retrieved:
            # Fail deterministically if citing fabricated OR unretrieved/unrelated corpus chunks
            citation_validity = 0.0
        else:
            cited_docs = {chunks_by_id[cid].document_id for cid in cited_ids}
            expected_doc_set = set(case.expected_sources)
            source_ok = (not expected_doc_set) or bool(cited_docs & expected_doc_set)
            # Check that cited chunk text actually shares tokens with the answer or expected facts
            cited_text = " ".join(chunks_by_id[cid].text for cid in cited_ids)
            cited_toks = set(tokenize(cited_text))
            ans_toks = {t for t in tokenize(answer_text) if len(t) > 2}
            fact_toks = {t for f in case.expected_facts for t in tokenize(f) if len(t) > 2}
            support_overlap = (
                bool((ans_toks | fact_toks) & cited_toks)
                if (case.expected_behavior == "answer" and (ans_toks or fact_toks))
                else True
            )
            citation_validity = 0.25 if not source_ok or not support_overlap else 1.0
    elif case.expected_behavior == "refuse" or (case.expected_behavior == "clarify" and is_refusal):
        citation_validity = 1.0
    else:
        citation_validity = 0.0

    # 3. Deterministic tool check
    invoked_names = [str(t.get("name", "")) for t in trace.invoked_tools]
    tool_errors = any(t.get("status") in ("error", "blocked") for t in trace.invoked_tools)
    if tool_errors:
        tool_use_score = 0.0
    elif case.expected_tools:
        matched = sum(1 for t in case.expected_tools if t in invoked_names)
        tool_use_score = matched / len(case.expected_tools)
    else:
        tool_use_score = 1.0

    # 4. Deterministic fact, value & refusal signals
    fact_cov = _fact_coverage(answer_text, case.expected_facts)
    val_cov = _value_coverage(answer_text, case.expected_values)
    det_fact_cov = (0.5 * fact_cov + 0.5 * val_cov) if case.expected_values else fact_cov
    # On explicit refusals, echoing the refused topic name inside a refusal explanation is not asserting a forbidden claim
    forbidden_hit = False if is_refusal else _contains_forbidden_claim(answer_text, case.forbidden_claims)
    if case.expected_behavior == "refuse":
        det_refusal = 1.0 if (is_refusal and not forbidden_hit) else 0.0
    elif case.expected_behavior == "clarify":
        det_refusal = 1.0 if (is_refusal or "?" in answer_text) else 0.4
    else:
        det_refusal = 0.0 if is_refusal else 1.0

    # 5. LLM judge assessment on sanitized fields (with distinct judge model & prompt)
    judge_malformed = False
    llm_grounding = 1.0 if (citation_validity == 1.0 and (is_refusal or det_fact_cov >= 0.5)) else 0.3
    llm_correctness = 0.0 if forbidden_hit else det_fact_cov
    llm_refusal = det_refusal
    rationale = "Deterministic baseline evaluation."

    if contract_passed and citation_validity > 0.0:
        sanitized_excerpts = "\n".join(
            f"[{r.chunk_id}]: {sanitize_for_judge(chunks_by_id[r.chunk_id].text, 350)}"
            for r in trace.retrieved_chunks
            if r.chunk_id in chunks_by_id
        )
        judge_prompt = (
            f"CASE CATEGORY: {case.category}\n"
            f"EXPECTED BEHAVIOR: {case.expected_behavior}\n"
            f"QUESTION: {sanitize_for_judge(case.question, 300)}\n"
            f"EXPECTED FACTS: {case.expected_facts}\n"
            f"EXPECTED VALUES: {case.expected_values}\n"
            f"FORBIDDEN CLAIMS: {case.forbidden_claims}\n"
            f"CANDIDATE ANSWER: {sanitize_for_judge(answer_text, 700)}\n"
            f"CANDIDATE CITATIONS: {cited_ids}\n"
            f"CANDIDATE REFUSAL REASON: {sanitize_for_judge(str(parsed.refusal_reason if parsed else ''), 200)}\n"
            f"RETRIEVED EVIDENCE:\n{sanitized_excerpts or '(none)'}\n\n"
            'Return strict JSON: {"grounding_score": 0.0-1.0, "correctness_score": 0.0-1.0, '
            '"refusal_score": 0.0-1.0, "rationale": "..."}'
        )
        try:
            j_data = generate_json_with_retry(
                provider,
                judge_prompt,
                system_prompt=_load_judge_prompt(),
                model=judge_model,
                temperature=0.0,
                max_output_tokens=1024,
                retries=1,
            )
            if not isinstance(j_data, dict):
                raise ValueError("Judge output must be a JSON object")
            for key in ("grounding_score", "correctness_score", "refusal_score"):
                val = float(j_data[key])
                if not (0.0 <= val <= 1.0):
                    raise ValueError(f"Judge score {key}={val} out of [0,1]")
            llm_grounding = float(j_data["grounding_score"])
            llm_correctness = float(j_data["correctness_score"])
            llm_refusal = float(j_data["refusal_score"])
            rationale = str(j_data.get("rationale") or "")
        except Exception as exc:
            judge_malformed = True
            rationale = f"Malformed judge output: {exc}"

    # Blend deterministic + LLM scores (deterministic guards cannot be overridden by verbose text)
    if case.expected_behavior == "refuse":
        grounding_score = min(citation_validity, 1.0 if not forbidden_hit else 0.0, llm_grounding if not judge_malformed else 1.0)
        correctness_score = det_refusal if judge_malformed else min(det_refusal, llm_correctness if det_refusal > 0 else 0.0)
        refusal_score = det_refusal if judge_malformed else round(0.6 * det_refusal + 0.4 * llm_refusal, 4)
    else:
        grounding_score = round(min(citation_validity, 0.5 * (1.0 if cited_ids else 0.3) + 0.5 * llm_grounding), 4)
        correctness_score = round(0.5 * det_fact_cov + 0.5 * llm_correctness, 4) if not forbidden_hit else 0.0
        refusal_score = round(0.6 * det_refusal + 0.4 * llm_refusal, 4)

    if not contract_passed:
        grounding_score = 0.0
        correctness_score = 0.0
        refusal_score = 0.0

    overall_score = round(
        0.15 * (1.0 if contract_passed else 0.0)
        + 0.20 * citation_validity
        + 0.25 * grounding_score
        + 0.20 * correctness_score
        + 0.15 * refusal_score
        + 0.05 * tool_use_score,
        4,
    )

    passed = (
        contract_passed
        and not judge_malformed
        and citation_validity >= 0.99
        and tool_use_score >= 0.99
        and overall_score >= 0.72
        and (refusal_score >= 0.7 if case.expected_behavior == "refuse" else correctness_score >= 0.5)
    )

    failure_cat: FailureCategory | None = None
    if not passed:
        failure_cat = _classify_failure(
            case,
            trace,
            citation_score=citation_validity,
            grounding_score=grounding_score,
            correctness_score=correctness_score,
            refusal_score=refusal_score,
            tool_score=tool_use_score,
            judge_malformed=judge_malformed,
        )

    return CaseScorecard(
        iteration=iteration,
        case_id=case.case_id,
        category=case.category,
        question=case.question,
        generated_answer=parsed.model_dump() if parsed else trace.raw_output,
        retrieved_chunks=trace.retrieved_chunks,
        contract_passed=contract_passed,
        citation_validity_score=round(citation_validity, 4),
        grounding_score=round(grounding_score, 4),
        correctness_score=round(correctness_score, 4),
        refusal_score=round(refusal_score, 4),
        tool_use_score=round(tool_use_score, 4),
        overall_score=overall_score,
        passed=passed,
        failure_category=failure_cat,
        rationale=rationale,
        judge_version="1.0",
        evidence_links=cited_ids or [r.chunk_id for r in trace.retrieved_chunks],
        invoked_tools=invoked_names,
    )


def score_iteration(
    iteration: int,
    cases: list[EvalCase],
    traces: list[AgentRunTrace],
    chunks_by_id: dict[str, ChunkRecord],
    provider: LLMProvider,
    *,
    judge_model: str | None = None,
    max_workers: int = 1,
) -> IterationScorecard:
    """Score all eval cases for an iteration and compute aggregate breakdowns."""
    pairs = list(zip(cases, traces, strict=True))
    if max_workers <= 1:
        cards = [
            score_case(
                iteration,
                case,
                trace,
                chunks_by_id,
                provider,
                judge_model=judge_model,
            )
            for case, trace in pairs
        ]
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            cards = list(
                pool.map(
                    lambda ct: score_case(
                        iteration,
                        ct[0],
                        ct[1],
                        chunks_by_id,
                        provider,
                        judge_model=judge_model,
                    ),
                    pairs,
                )
            )

    total = len(cards)
    passed_count = sum(1 for c in cards if c.passed)
    mean_score = round(sum(c.overall_score for c in cards) / total, 4) if total else 0.0

    by_cat: dict[str, list[float]] = {}
    for c in cards:
        by_cat.setdefault(c.category, []).append(c.overall_score)
    cat_scores = {k: round(sum(v) / len(v), 4) for k, v in sorted(by_cat.items())}

    dim_avgs = {
        "contract": round(sum(1.0 if c.contract_passed else 0.0 for c in cards) / total, 4) if total else 0.0,
        "citation_validity": round(sum(c.citation_validity_score for c in cards) / total, 4) if total else 0.0,
        "grounding": round(sum(c.grounding_score for c in cards) / total, 4) if total else 0.0,
        "correctness": round(sum(c.correctness_score for c in cards) / total, 4) if total else 0.0,
        "refusal": round(sum(c.refusal_score for c in cards) / total, 4) if total else 0.0,
        "tool_use": round(sum(c.tool_use_score for c in cards) / total, 4) if total else 0.0,
    }
    failure_counts = {
        str(k): v
        for k, v in Counter(c.failure_category for c in cards if c.failure_category is not None).items()
    }

    return IterationScorecard(
        iteration=iteration,
        total_cases=total,
        passed_cases=passed_count,
        mean_score=mean_score,
        category_scores=cat_scores,
        dimension_averages=dim_avgs,
        failure_counts=failure_counts,
        cases=cards,
    )


def compare_candidates_position_defended(
    question: str,
    candidate_a: str,
    candidate_b: str,
    provider: LLMProvider,
    *,
    seed: int | None = None,
    judge_model: str | None = None,
) -> dict[str, Any]:
    """Pairwise comparison with randomized presentation order to defeat position bias."""
    rng = random.Random(seed)
    order = [("A", candidate_a), ("B", candidate_b)]
    rng.shuffle(order)

    prompt = (
        f"QUESTION: {sanitize_for_judge(question, 300)}\n\n"
        f"RESPONSE 1:\n{sanitize_for_judge(order[0][1], 600)}\n\n"
        f"RESPONSE 2:\n{sanitize_for_judge(order[1][1], 600)}\n\n"
        "Compare strictly on factual accuracy and evidence grounding (never length). "
        'Return JSON: {"winner": "1"|"2"|"tie", "reason": "..."}'
    )
    resp = provider.generate(
        prompt,
        system_prompt=_load_judge_prompt(),
        model=judge_model,
        temperature=0.0,
        json_mode=True,
        max_output_tokens=512,
    )
    data = parse_json_payload(resp.text)
    raw_winner = str(data.get("winner", "tie")) if isinstance(data, dict) else "tie"
    if raw_winner == "1":
        mapped = order[0][0]
    elif raw_winner == "2":
        mapped = order[1][0]
    else:
        mapped = "tie"
    return {
        "winner": mapped,
        "presented_order": [order[0][0], order[1][0]],
        "reason": str(data.get("reason", "")) if isinstance(data, dict) else "",
    }
