"""Phase 8: Failure classification, targeted minimal patches, and <=3 iteration optimizer."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from forgeai.generator.agent_gen import save_agent_definition
from forgeai.generator.linter import lint_agent_definition
from forgeai.registry.tools import SUPPORTED_TOOL_NAMES
from forgeai.schemas.agent import AgentDefinition
from forgeai.schemas.evals import EvalCase
from forgeai.schemas.judge import CaseScorecard, IterationScorecard
from forgeai.schemas.reporting import IterationChanges, OptimizationPatch

MAX_OPTIMIZER_ITERATIONS = 3


def propose_targeted_patches(
    definition: AgentDefinition,
    scorecard: IterationScorecard,
    cases_by_id: dict[str, EvalCase],
    iteration: int,
) -> list[OptimizationPatch]:
    """Aggregate failures and emit minimal targeted patches referencing failed case IDs."""
    failed = [c for c in scorecard.cases if not c.passed and c.failure_category is not None]
    if not failed:
        return []

    by_cat: dict[str, list[CaseScorecard]] = defaultdict(list)
    for card in failed:
        if card.failure_category is not None:
            by_cat[card.failure_category].append(card)

    patches: list[OptimizationPatch] = []
    patch_num = 1

    # 1. Retrieval miss -> expand top_k (capped at 8) and relax min_evidence_score slightly
    if "retrieval_miss" in by_cat:
        ids = [c.case_id for c in by_cat["retrieval_miss"]]
        old_k = definition.retrieval.top_k
        new_k = min(8, old_k + 2)
        if new_k != old_k:
            patches.append(
                OptimizationPatch(
                    patch_id=f"iter{iteration}_p{patch_num}",
                    target_field="retrieval.top_k",
                    failure_category="retrieval_miss",
                    targeted_case_ids=ids,
                    rationale="Increase top_k to recover missed source chunks.",
                    old_value=old_k,
                    new_value=new_k,
                )
            )
            patch_num += 1
        old_min = definition.retrieval.min_evidence_score
        new_min = round(max(0.10, old_min - 0.07), 2)
        if new_min != old_min:
            patches.append(
                OptimizationPatch(
                    patch_id=f"iter{iteration}_p{patch_num}",
                    target_field="retrieval.min_evidence_score",
                    failure_category="retrieval_miss",
                    targeted_case_ids=ids,
                    rationale="Lower evidence threshold to avoid dropping valid sparse chunks.",
                    old_value=old_min,
                    new_value=new_min,
                )
            )
            patch_num += 1

    # 2. Retrieval noise -> tighten min_evidence_score slightly
    if "retrieval_noise" in by_cat and "retrieval_miss" not in by_cat:
        ids = [c.case_id for c in by_cat["retrieval_noise"]]
        old_min = definition.retrieval.min_evidence_score
        new_min = round(min(0.40, old_min + 0.05), 2)
        if new_min != old_min:
            patches.append(
                OptimizationPatch(
                    patch_id=f"iter{iteration}_p{patch_num}",
                    target_field="retrieval.min_evidence_score",
                    failure_category="retrieval_noise",
                    targeted_case_ids=ids,
                    rationale="Raise min_evidence_score to filter noisy low-relevance chunks.",
                    old_value=old_min,
                    new_value=new_min,
                )
            )
            patch_num += 1

    # 3. Wrong refusal -> lower min_evidence_score if high and refine uncertainty threshold
    if "wrong_refusal" in by_cat:
        ids = [c.case_id for c in by_cat["wrong_refusal"]]
        old_min = definition.retrieval.min_evidence_score
        new_min = round(max(0.10, old_min - 0.06), 2)
        if new_min != old_min:
            patches.append(
                OptimizationPatch(
                    patch_id=f"iter{iteration}_p{patch_num}",
                    target_field="retrieval.min_evidence_score",
                    failure_category="wrong_refusal",
                    targeted_case_ids=ids,
                    rationale="Lower evidence threshold after verifying false refusals on answerable cases.",
                    old_value=old_min,
                    new_value=new_min,
                )
            )
            patch_num += 1
        addendum = (
            "\nOnly refuse when retrieved source chunks lack the requested facts; "
            "if relevant facts appear in retrieved chunks, answer concisely with citations."
        )
        if addendum.strip() not in definition.system_prompt:
            patches.append(
                OptimizationPatch(
                    patch_id=f"iter{iteration}_p{patch_num}",
                    target_field="system_prompt",
                    failure_category="wrong_refusal",
                    targeted_case_ids=ids,
                    rationale="Clarify refusal boundary so grounded answerable questions are answered.",
                    old_value="(prior system_prompt)",
                    new_value=definition.system_prompt + addendum,
                )
            )
            patch_num += 1

    # 4. Missing refusal / hallucination -> strengthen grounding & refusal instruction
    halluc_cards = by_cat.get("hallucination", []) + by_cat.get("missing_refusal", [])
    if halluc_cards:
        ids = [c.case_id for c in halluc_cards]
        addendum = (
            "\nSTRICT GROUNDING REPAIR: Every cited chunk_id MUST come verbatim from <source_chunk chunk_id=...>. "
            "If the retrieved chunks do not explicitly state the answer, set citations=[] and refuse with refusal_reason."
        )
        if addendum.strip() not in definition.system_prompt:
            patches.append(
                OptimizationPatch(
                    patch_id=f"iter{iteration}_p{patch_num}",
                    target_field="system_prompt",
                    failure_category=halluc_cards[0].failure_category or "hallucination",
                    targeted_case_ids=ids,
                    rationale="Require verbatim chunk_id citations and strict refusal when evidence is absent.",
                    old_value="(prior system_prompt)",
                    new_value=definition.system_prompt + addendum,
                )
            )
            patch_num += 1

    # 5. Tool selection defect -> attach missing justified tool if in expected_tools
    if "tool_selection_defect" in by_cat:
        cards = by_cat["tool_selection_defect"]
        ids = [c.case_id for c in cards]
        needed_tools = {
            t
            for card in cards
            for t in cases_by_id.get(card.case_id, EvalCase(
                case_id=card.case_id,
                category="answerable_single_source",
                question=card.question,
                expected_behavior="refuse",
            )).expected_tools
            if t in SUPPORTED_TOOL_NAMES
        }
        updated_tools = list(dict.fromkeys([*definition.tools, *sorted(needed_tools)]))
        if updated_tools != definition.tools:
            patches.append(
                OptimizationPatch(
                    patch_id=f"iter{iteration}_p{patch_num}",
                    target_field="tools",
                    failure_category="tool_selection_defect",
                    targeted_case_ids=ids,
                    rationale=f"Enable missing required tool(s) {sorted(needed_tools)} from registry.",
                    old_value=definition.tools,
                    new_value=updated_tools,
                )
            )
            patch_num += 1
        elif definition.tools:
            addendum = f"\nWhen answering catalogue or calculation questions, call enabled tools ({', '.join(definition.tools)}) via tool_call first."
            if addendum.strip() not in definition.system_prompt:
                patches.append(
                    OptimizationPatch(
                        patch_id=f"iter{iteration}_p{patch_num}",
                        target_field="system_prompt",
                        failure_category="tool_selection_defect",
                        targeted_case_ids=ids,
                        rationale="Add explicit tool-invocation trigger instruction.",
                        old_value="(prior system_prompt)",
                        new_value=definition.system_prompt + addendum,
                    )
                )
                patch_num += 1

    # 6. Output contract defect -> tighten JSON schema instruction
    if "output_contract_defect" in by_cat:
        ids = [c.case_id for c in by_cat["output_contract_defect"]]
        addendum = (
            '\nOUTPUT CONTRACT REPAIR: Return ONLY a single JSON object with keys '
            '{"answer": str, "citations": [str], "confidence": float, "refusal_reason": str|null}.'
        )
        if addendum.strip() not in definition.system_prompt:
            patches.append(
                OptimizationPatch(
                    patch_id=f"iter{iteration}_p{patch_num}",
                    target_field="system_prompt",
                    failure_category="output_contract_defect",
                    targeted_case_ids=ids,
                    rationale="Tighten JSON contract instruction for malformed outputs.",
                    old_value="(prior system_prompt)",
                    new_value=definition.system_prompt + addendum,
                )
            )
            patch_num += 1

    return patches


def apply_patches(definition: AgentDefinition, patches: list[OptimizationPatch]) -> AgentDefinition:
    """Apply targeted patches and verify the patched definition passes the linter."""
    updated = definition.model_copy(deep=True)
    for patch in patches:
        if patch.target_field == "retrieval.top_k":
            updated.retrieval.top_k = int(patch.new_value)
        elif patch.target_field == "retrieval.min_evidence_score":
            updated.retrieval.min_evidence_score = float(patch.new_value)
        elif patch.target_field == "tools" and isinstance(patch.new_value, list):
            updated.tools = [str(t) for t in patch.new_value if str(t) in SUPPORTED_TOOL_NAMES]
        elif patch.target_field == "system_prompt":
            # Append only the repair delta if multiple prompt patches occurred in the same iteration
            new_str = str(patch.new_value)
            if new_str.startswith(definition.system_prompt):
                delta = new_str[len(definition.system_prompt):]
                if delta and delta.strip() not in updated.system_prompt:
                    updated.system_prompt = updated.system_prompt + delta
            else:
                updated.system_prompt = new_str

    lint = lint_agent_definition(updated)
    if not lint.passed:
        return definition
    return updated


def save_iteration_artifacts(
    iterations_dir: Path,
    iteration: int,
    definition: AgentDefinition,
    scorecard: IterationScorecard,
    changes: IterationChanges | None = None,
) -> None:
    """Persist auditable definition, scorecard, and optional change log for an iteration."""
    iterations_dir.mkdir(parents=True, exist_ok=True)
    save_agent_definition(definition, iterations_dir / f"iteration_{iteration}_agent.yaml")
    (iterations_dir / f"iteration_{iteration}_scorecard.json").write_text(
        scorecard.model_dump_json(indent=2), encoding="utf-8"
    )
    if changes is not None:
        (iterations_dir / f"iteration_{iteration}_changes.json").write_text(
            changes.model_dump_json(indent=2), encoding="utf-8"
        )
