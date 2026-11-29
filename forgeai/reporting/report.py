"""Phase 9: Honest final quality reporting with artifact links and budget accounting."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from forgeai.schemas.agent import AgentDefinition
from forgeai.schemas.evals import EvalValidationReport
from forgeai.schemas.grounding import GroundabilityReport
from forgeai.schemas.judge import IterationScorecard
from forgeai.schemas.reporting import FinalReport, IterationChanges
from forgeai.schemas.requirements import RequirementsArtifact


def build_final_report(
    *,
    run_id: str,
    requirements: RequirementsArtifact,
    grounding: GroundabilityReport,
    definition: AgentDefinition,
    eval_validation: EvalValidationReport,
    scorecards: list[IterationScorecard],
    changes: list[IterationChanges],
    budget_used: dict[str, Any],
    budget_exhausted: bool,
    stop_reason: str,
    artifact_links: dict[str, str],
    accepted_scorecard: IterationScorecard | None = None,
    holdout_scorecard: IterationScorecard | None = None,
    single_model_judge: bool = False,
    tournament_results: list[dict[str, Any]] | None = None,
    run_status: Literal["completed", "incomplete", "failed"] = "completed",
    quality_status: Literal["passed", "needs_review", "not_evaluated"] | None = None,
    status_reasons: list[str] | None = None,
    generation_mode: Literal["llm", "fallback", "failed"] = "llm",
    stage_errors: list[dict[str, str]] | None = None,
    output_contract_notes: str = "",
    output_dir: Path | None = None,
) -> FinalReport:
    """Assemble honest final JSON and Markdown reports surfacing all unresolved failures."""
    initial_score = scorecards[0].mean_score if scorecards else 0.0
    final_card = accepted_scorecard or (scorecards[-1] if scorecards else None)
    final_score = final_card.mean_score if final_card else 0.0
    holdout_score = holdout_scorecard.mean_score if holdout_scorecard is not None else None

    unresolved: list[dict[str, Any]] = []
    for source_card, split_label in ((final_card, "train"), (holdout_scorecard, "holdout")):
        if source_card is not None:
            for case in source_card.cases:
                if not case.passed:
                    unresolved.append(
                        {
                            "case_id": case.case_id,
                            "split": split_label,
                            "category": case.category,
                            "failure_category": case.failure_category or "unknown",
                            "overall_score": case.overall_score,
                            "question": case.question,
                            "rationale": case.rationale,
                        }
                    )

    judge_defense_notes = [
        "Pointwise evaluation avoids pairwise position bias by design; pairwise prompt comparison uses randomized candidate order.",
        (
            "Single-model environment active (generator == judge): self-preference defense relies primarily on deterministic "
            "checks (JSON contract validation, citation chunk existence, expected_facts, and expected_values)."
            if single_model_judge
            else "Distinct judge model and sanitized judge prompt template active to mitigate self-preference bias."
        ),
        "Verbosity bias is mitigated by deterministic fact/value coverage and prompt instructions ignoring response length.",
        "Prompt injection is mitigated by wrapping source chunks as untrusted data and stripping injection markers before judging.",
    ]

    limitations = [
        "Evaluation cases were auto-generated from the supplied source corpus and require domain expert review before production sign-off.",
        "Iteration 0 represents the unpatched baseline; up to 3 optimization iterations (4 total scorecards) are permitted, with automatic rollback on regression.",
        "Hybrid judge scores combine deterministic checks with LLM-as-a-judge assessments, which can still miss subtle domain nuances.",
    ]
    if eval_validation.shortfalls:
        limitations.append(
            f"Evaluation category/coverage shortfalls detected ({eval_validation.shortfalls}); eval_validation.passed=False."
        )
    if eval_validation.valid_cases > 0 and not eval_validation.passed:
        limitations.append(
            "WARNING: Pipeline status is INCOMPLETE because eval coverage failed validation; any score shown is diagnostic only."
        )
    if generation_mode == "fallback":
        limitations.append(
            "Agent definition fell back to deterministic prompt generation due to model/lint issues."
        )
    if budget_exhausted:
        limitations.append(
            "Optimization stopped due to configured budget exhaustion; further iterations might alter scores."
        )

    if quality_status is not None:
        resolved_quality = quality_status
    elif run_status != "completed" or not scorecards or not eval_validation.passed:
        resolved_quality = "not_evaluated"
    elif len(unresolved) > 0:
        resolved_quality = "needs_review"
    else:
        resolved_quality = "passed"

    merged_reasons = list(status_reasons or [])
    if resolved_quality == "needs_review":
        review_msg = (
            f"Needs review: {len(unresolved)} unresolved evaluation failure(s) remain across train/holdout splits."
        )
        if review_msg not in merged_reasons:
            merged_reasons.append(review_msg)

    contract_notes = output_contract_notes or (
        "All agents enforce the product-wide JSON envelope "
        "{\"answer\", \"citations\", \"confidence\", \"refusal_reason\", \"tool_evidence\"} "
        "for deterministic contract validation; requested output formatting applies inside `answer`."
    )

    report = FinalReport(
        run_id=run_id,
        agent_name=definition.name,
        brief_summary=requirements.brief_summary,
        selected_tools=definition.tools,
        tool_decisions=definition.tool_decisions,
        capability_gaps=grounding.capability_gaps,
        eval_distribution=eval_validation.category_counts,
        iterations_completed=max(0, len(scorecards) - 1),
        initial_score=initial_score,
        final_score=final_score,
        optimization_score=final_score if scorecards else None,
        holdout_score=holdout_score,
        per_category_scores=final_card.category_scores if final_card else {},
        holdout_category_scores=holdout_scorecard.category_scores if holdout_scorecard else {},
        unresolved_failures=unresolved,
        budget_used=budget_used,
        budget_exhausted=budget_exhausted,
        stop_reason=stop_reason,
        run_status=run_status,
        quality_status=resolved_quality,
        status_reasons=merged_reasons,
        generation_mode=generation_mode,
        stage_errors=list(stage_errors or []),
        output_contract_notes=contract_notes,
        single_model_judge=single_model_judge,
        judge_defense_notes=judge_defense_notes,
        tournament_results=tournament_results or [],
        artifact_links=artifact_links,
        eval_limitations=limitations,
    )

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "final_report.json").write_text(
            report.model_dump_json(indent=2), encoding="utf-8"
        )
        (output_dir / "final_report.md").write_text(
            render_final_report_markdown(report, scorecards, changes),
            encoding="utf-8",
        )

    return report


def render_final_report_markdown(
    report: FinalReport,
    scorecards: list[IterationScorecard],
    changes: list[IterationChanges],
) -> str:
    """Render inspection-ready Markdown report with explicit residual risk."""
    lines = [
        f"# ForgeAI Final Report — {report.agent_name}",
        "",
        f"- **Run ID:** `{report.run_id}`",
        f"- **Run Status (Pipeline):** `{report.run_status.upper()}`",
        f"- **Agent Quality Status:** `{report.quality_status.upper()}`",
        f"- **Generation Mode:** `{report.generation_mode}`",
        f"- **Brief Summary:** {report.brief_summary}",
        f"- **Selected Tools:** `{', '.join(report.selected_tools) or 'none'}`",
        f"- **Initial Score (Iteration 0 Baseline):** `{report.initial_score:.4f}`",
        f"- **Final Optimization Score (Train Split):** `{report.final_score:.4f}`",
        f"- **Held-Out Eval Score (Unseen Split):** `{f'{report.holdout_score:.4f}' if report.holdout_score is not None else 'n/a'}`",
        f"- **Optimizer Iterations Completed (Max 3):** `{report.iterations_completed}`",
        f"- **Stop Reason:** {report.stop_reason}",
        f"- **Budget Exhausted:** `{report.budget_exhausted}`",
        "",
    ]
    if report.status_reasons:
        lines.append("## Readiness / Status Warnings")
        lines.extend([f"- {r}" for r in report.status_reasons])
        lines.append("")
    if report.stage_errors:
        lines.append("## Stage Errors & Fallbacks")
        for err in report.stage_errors:
            lines.append(f"- `{err.get('stage', 'unknown')}`: {err.get('error', '')}")
        lines.append("")
    if report.output_contract_notes:
        lines.append("## Output Contract Notes")
        lines.append(f"- {report.output_contract_notes}")
        lines.append("")
    lines.append("## Groundability & Capability Gaps")
    lines.extend([f"- {g}" for g in report.capability_gaps] or ["- (no corpus gaps detected)"])

    if report.tool_decisions:
        lines.extend(["", "## Tool Selection Decisions & Evidence"])
        for dec in report.tool_decisions:
            state = "ATTACHED" if dec.attached else "OMITTED"
            sigs = ", ".join(dec.evidence_signals) or "none"
            lines.append(f"- `{dec.tool_name}` (**{state}**): {dec.rationale} (signals: {sigs})")

    lines.extend(["", "## Evaluation Set Distribution"])
    for cat, count in sorted(report.eval_distribution.items()):
        lines.append(f"- `{cat}`: {count}")

    lines.extend(["", "## Final Per-Category Scores (Optimization Split)"])
    for cat, sc in sorted(report.per_category_scores.items()):
        lines.append(f"- `{cat}`: `{sc:.4f}`")

    if report.holdout_category_scores:
        lines.extend(["", "## Held-Out Per-Category Scores (Unseen Split)"])
        for cat, sc in sorted(report.holdout_category_scores.items()):
            lines.append(f"- `{cat}`: `{sc:.4f}`")

    lines.extend(["", "## Iteration History & Targeted Patches"])
    for it_card in scorecards:
        lines.append(
            f"- **Iteration {it_card.iteration}:** mean=`{it_card.mean_score:.4f}`, "
            f"passed=`{it_card.passed_cases}/{it_card.total_cases}`, failures=`{it_card.failure_counts}`"
        )
    for ch in changes:
        lines.append(f"### Patches Applied After Iteration {ch.iteration}")
        if ch.rolled_back:
            lines.append(f"- **Automatic Rollback Triggered:** broken_cases=`{ch.broken_case_ids}`, reason=`{ch.stopped_reason}`")
        if not ch.patches:
            lines.append(f"- No patches applied ({ch.stopped_reason or 'none needed'}).")
        for p in ch.patches:
            lines.append(
                f"- `{p.patch_id}` [{p.failure_category}] `{p.target_field}` -> cases `{p.targeted_case_ids}`: {p.rationale}"
            )

    lines.extend(["", f"## Unresolved Failures ({len(report.unresolved_failures)})"])
    if not report.unresolved_failures:
        lines.append("- None — all validated eval cases passed.")
    else:
        for uf in report.unresolved_failures:
            lines.append(
                f"- **{uf['case_id']}** (`{uf['category']}`, `{uf['failure_category']}`, score=`{uf['overall_score']}`): "
                f"{uf['question']} — {uf['rationale']}"
            )

    lines.extend(["", "## Budget & Latency Accounting"])
    for k, v in report.budget_used.items():
        lines.append(f"- `{k}`: `{v}`")

    lines.extend(["", "## Judge Defenses & Transparency"])
    for note in report.judge_defense_notes:
        lines.append(f"- {note}")

    if report.tournament_results:
        lines.extend(["", "## Prompt Tournament Comparison"])
        for tr in report.tournament_results:
            winner_tag = " **(WINNER)**" if tr.get("winner") else ""
            lines.append(
                f"- `{tr.get('candidate_id')}`{winner_tag}: mean_score=`{tr.get('mean_score', 0.0):.4f}`, "
                f"passed=`{tr.get('passed_cases', 0)}/{tr.get('total_cases', 0)}`"
            )

    lines.extend(["", "## Limitations & Review Notes"])
    for lim in report.eval_limitations:
        lines.append(f"- {lim}")

    lines.extend(["", "## Linked Artifacts"])
    for label, path in sorted(report.artifact_links.items()):
        lines.append(f"- **{label}:** `{path}`")

    return "\n".join(lines) + "\n"
