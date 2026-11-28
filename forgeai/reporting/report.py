"""Phase 9: Honest final quality reporting with artifact links and budget accounting."""

from __future__ import annotations

from pathlib import Path
from typing import Any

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
    if budget_exhausted:
        limitations.append(
            "Optimization stopped due to configured budget exhaustion; further iterations might alter scores."
        )

    report = FinalReport(
        run_id=run_id,
        agent_name=definition.name,
        brief_summary=requirements.brief_summary,
        selected_tools=definition.tools,
        capability_gaps=grounding.capability_gaps,
        eval_distribution=eval_validation.category_counts,
        iterations_completed=max(0, len(scorecards) - 1),
        initial_score=initial_score,
        final_score=final_score,
        optimization_score=final_score,
        holdout_score=holdout_score,
        per_category_scores=final_card.category_scores if final_card else {},
        holdout_category_scores=holdout_scorecard.category_scores if holdout_scorecard else {},
        unresolved_failures=unresolved,
        budget_used=budget_used,
        budget_exhausted=budget_exhausted,
        stop_reason=stop_reason,
        single_model_judge=single_model_judge,
        judge_defense_notes=judge_defense_notes,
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
        f"- **Brief Summary:** {report.brief_summary}",
        f"- **Selected Tools:** `{', '.join(report.selected_tools) or 'none'}`",
        f"- **Initial Score (Iteration 0 Baseline):** `{report.initial_score:.4f}`",
        f"- **Final Optimization Score (Train Split):** `{report.final_score:.4f}`",
        f"- **Held-Out Eval Score (Unseen Split):** `{f'{report.holdout_score:.4f}' if report.holdout_score is not None else 'n/a'}`",
        f"- **Optimizer Iterations Completed (Max 3):** `{report.iterations_completed}`",
        f"- **Stop Reason:** {report.stop_reason}",
        f"- **Budget Exhausted:** `{report.budget_exhausted}`",
        "",
        "## Groundability & Capability Gaps",
    ]
    lines.extend([f"- {g}" for g in report.capability_gaps] or ["- (no corpus gaps detected)"])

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

    lines.extend(["", "## Limitations & Review Notes"])
    for lim in report.eval_limitations:
        lines.append(f"- {lim}")

    lines.extend(["", "## Linked Artifacts"])
    for label, path in sorted(report.artifact_links.items()):
        lines.append(f"- **{label}:** `{path}`")

    return "\n".join(lines) + "\n"
