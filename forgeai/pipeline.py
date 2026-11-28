"""End-to-end ForgeAI agent factory orchestrator (Phases 0-9)."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from forgeai.config import ForgeAIConfig
from forgeai.documents.pipeline import index_corpus
from forgeai.evals.generator import generate_eval_set
from forgeai.generator.agent_gen import generate_agent_definition, save_agent_definition
from forgeai.grounding.guard import run_groundability_guard
from forgeai.intake.interviewer import run_intake_interview
from forgeai.judge.hybrid_judge import score_iteration
from forgeai.llm import BudgetExhaustedError, BudgetTracker, LLMProvider, create_provider
from forgeai.logging_utils import RunLogger, init_run_directories
from forgeai.optimizer.critic import (
    MAX_OPTIMIZER_ITERATIONS,
    apply_patches,
    propose_targeted_patches,
    save_iteration_artifacts,
)
from forgeai.reporting.report import build_final_report
from forgeai.runner.agent_runner import GenericAgentRunner
from forgeai.schemas.common import RunMetadata
from forgeai.schemas.judge import AgentRunTrace, IterationScorecard
from forgeai.schemas.reporting import FinalReport, IterationChanges


def run_factory_build(
    *,
    brief_text: str,
    documents_dir: Path,
    output_dir: Path,
    config: ForgeAIConfig,
    mode: str = "unattended",
    max_questions: int = 5,
    max_iterations: int = 3,
    provider: LLMProvider | None = None,
    answer_callback: Callable[[str], str] | None = None,
    run_id: str | None = None,
    eval_target_count: int = 30,
    dry_run: bool = False,
) -> FinalReport:
    """Execute the full ForgeAI pipeline from brief + documents to final report."""
    capped_iters = min(max(0, max_iterations), MAX_OPTIMIZER_ITERATIONS)
    tracker = BudgetTracker(config.budget)
    active_provider = provider or (None if dry_run else create_provider(config, tracker=tracker))

    # Phase 0: Initialize isolated workspace (or exact output_dir when run_id == ".")
    if run_id == ".":
        output_dir.mkdir(parents=True, exist_ok=True)
        resolved_id = output_dir.name
        root = output_dir
        from forgeai.logging_utils import RunPaths

        paths = RunPaths(
            root=root,
            logs_dir=root / "logs",
            index_dir=root / "index",
            iterations_dir=root / "iterations",
            log_file=root / "logs" / "events.jsonl",
        )
        for d in (paths.logs_dir, paths.index_dir, paths.iterations_dir):
            d.mkdir(parents=True, exist_ok=True)
    else:
        resolved_id, paths = init_run_directories(output_dir, run_id=run_id)

    logger = RunLogger(resolved_id, paths.log_file)
    meta = RunMetadata(
        run_id=resolved_id,
        mode=mode,
        provider=config.provider,
        model=config.model,
        judge_model=config.judge_model,
        max_iterations=capped_iters,
    )
    (paths.root / "run_metadata.json").write_text(meta.model_dump_json(indent=2), encoding="utf-8")
    (paths.root / "brief.md").write_text(brief_text.strip() + "\n", encoding="utf-8")
    logger.log("phase0", "run_started", payload={"documents_dir": str(documents_dir), "mode": mode})

    # Phase 1: Document extraction, source inventory, and indexing
    inventory, manifest, retriever = index_corpus(
        source_dir=documents_dir,
        output_dir=paths.index_dir,
        chunk_size=config.retrieval.chunk_size,
        chunk_overlap=config.retrieval.chunk_overlap,
        provider=active_provider if config.retrieval.use_embeddings else None,
        lexical_weight=config.retrieval.lexical_weight,
        vector_weight=config.retrieval.vector_weight,
    )
    logger.log(
        "phase1",
        "corpus_indexed",
        payload={
            "total_files": inventory.total_files,
            "indexed_files": inventory.indexed_files,
            "total_chunks": manifest.total_chunks,
            "warnings": len(inventory.warnings),
        },
    )

    if dry_run:
        from forgeai.registry.tools import select_tools_from_requirements
        from forgeai.schemas.agent import AgentDefinition
        from forgeai.schemas.evals import EvalValidationReport
        from forgeai.schemas.grounding import GroundabilityReport
        from forgeai.schemas.requirements import RequirementsArtifact

        dry_req = RequirementsArtifact(brief_summary=brief_text.strip()[:240] or "Dry run")
        dry_tools = select_tools_from_requirements(dry_req, inventory, brief=brief_text)
        dry_def = AgentDefinition(
            name="DryRun Preview Agent",
            system_prompt="Dry-run preview only. Answer from sources, cite chunk IDs, and refuse unsupported asks.",
            tools=dry_tools,
        )
        save_agent_definition(dry_def, paths.root / "agent_definition.yaml")
        logger.log("dry_run", "smoke_check_completed", payload={"tools": dry_tools})
        return build_final_report(
            run_id=resolved_id,
            requirements=dry_req,
            grounding=GroundabilityReport(summary="Dry run skipped LLM groundability checks."),
            definition=dry_def,
            eval_validation=EvalValidationReport(total_cases=0, valid_cases=0, rejected_cases=0, source_coverage_count=0),
            scorecards=[],
            changes=[],
            budget_used=tracker.snapshot(),
            budget_exhausted=False,
            stop_reason="dry_run_completed_without_llm",
            artifact_links={
                "source_inventory_json": "index/source_inventory.json",
                "chunk_manifest_json": "index/chunk_manifest.json",
                "agent_definition_yaml": "agent_definition.yaml",
                "events_jsonl": "logs/events.jsonl",
            },
            output_dir=paths.root,
        )

    assert active_provider is not None

    # Phase 2: Intake interviewer
    requirements = run_intake_interview(
        brief=brief_text,
        inventory=inventory,
        manifest=manifest,
        retriever=retriever,
        provider=active_provider,
        mode=mode,
        max_questions=min(max_questions, config.max_questions),
        answer_callback=answer_callback,
        output_dir=paths.root,
    )
    logger.log("phase2", "requirements_extracted", payload={"allowed_tools": requirements.allowed_tools})

    # Phase 3: Source Groundability Guard
    grounding = run_groundability_guard(
        req=requirements,
        retriever=retriever,
        provider=active_provider,
        top_k=config.retrieval.top_k,
        output_dir=paths.root,
    )
    logger.log("phase3", "groundability_checked", payload={"gaps": len(grounding.capability_gaps)})

    # Phase 4: Declarative agent generation + prompt linter
    definition, lint = generate_agent_definition(
        req=requirements,
        grounding=grounding,
        inventory=inventory,
        provider=active_provider,
        brief=brief_text,
        retrieval_cfg=config.retrieval,
        output_dir=paths.root,
    )
    logger.log("phase4", "agent_generated", payload={"lint_passed": lint.passed, "tools": definition.tools})

    # Phase 6: Auto-generated evaluation set (20+ cases)
    eval_cases, eval_validation = generate_eval_set(
        req=requirements,
        grounding=grounding,
        manifest=manifest,
        provider=active_provider,
        target_count=eval_target_count,
        output_dir=paths.root,
    )
    logger.log(
        "phase6",
        "eval_set_generated",
        payload={"valid_cases": eval_validation.valid_cases, "passed": eval_validation.passed},
    )

    chunks_by_id = {c.chunk_id: c for c in manifest.chunks}
    csv_paths = [
        Path(d.file_path)
        for d in inventory.documents
        if d.status == "indexed" and d.extension == ".csv" and Path(d.file_path).exists()
    ]
    train_cases = [c for c in eval_cases if c.split == "train"] or eval_cases
    holdout_cases = [c for c in eval_cases if c.split == "holdout"]
    cases_by_id = {c.case_id: c for c in train_cases}

    scorecards: list[IterationScorecard] = []
    accepted_card: IterationScorecard | None = None
    holdout_card: IterationScorecard | None = None
    changes_log: list[IterationChanges] = []
    budget_exhausted = False
    stop_reason = "completed"

    judge_model_arg = config.judge_model if config.provider != "mock" else None
    max_workers = 2 if config.provider != "mock" else 1
    single_model_judge = config.provider == "mock" or (config.model == config.judge_model)

    def _run_eval_traces(active_runner: GenericAgentRunner, target_cases: list, iteration: int) -> list[AgentRunTrace]:
        if max_workers <= 1:
            return [active_runner.ask(case.question, iteration=iteration) for case in target_cases]
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            return list(pool.map(lambda c: active_runner.ask(c.question, iteration=iteration), target_cases))

    # Iteration 0 baseline evaluation (optimization split only; holdout stays unseen)
    try:
        runner = GenericAgentRunner(
            definition=definition,
            retriever=retriever,
            provider=active_provider,
            csv_paths=csv_paths,
            logger=logger,
        )
        traces = _run_eval_traces(runner, train_cases, 0)
        sc0 = score_iteration(
            0,
            train_cases,
            traces,
            chunks_by_id,
            active_provider,
            judge_model=judge_model_arg,
            max_workers=max_workers,
        )
        scorecards.append(sc0)
        accepted_card = sc0
        save_iteration_artifacts(paths.iterations_dir, 0, definition, sc0)
        logger.log("phase7", "iteration_scored", iteration=0, payload={"mean_score": sc0.mean_score})
    except BudgetExhaustedError as exc:
        budget_exhausted = True
        stop_reason = f"budget_exhausted_at_iteration_0: {exc}"

    # Phase 8: Targeted optimization loop (max 3 iterations; automatic regression rollback)
    if not budget_exhausted and scorecards:
        for it in range(1, capped_iters + 1):
            prev_card = accepted_card or scorecards[-1]
            if prev_card.passed_cases == prev_card.total_cases:
                stop_reason = "all_cases_passed"
                break

            patches = propose_targeted_patches(definition, prev_card, cases_by_id, iteration=it)
            if not patches:
                stop_reason = "no_actionable_patches"
                break

            candidate_def = apply_patches(definition, patches)
            try:
                cand_runner = GenericAgentRunner(
                    definition=candidate_def,
                    retriever=retriever,
                    provider=active_provider,
                    csv_paths=csv_paths,
                    logger=logger,
                )
                cand_traces = _run_eval_traces(cand_runner, train_cases, it)
                cand_card = score_iteration(
                    it,
                    train_cases,
                    cand_traces,
                    chunks_by_id,
                    active_provider,
                    judge_model=judge_model_arg,
                    max_workers=max_workers,
                )
            except BudgetExhaustedError as exc:
                budget_exhausted = True
                stop_reason = f"budget_exhausted_at_iteration_{it}: {exc}"
                changes_log.append(
                    IterationChanges(
                        iteration=it - 1,
                        score_before=prev_card.mean_score,
                        score_after=None,
                        patches=patches,
                        rolled_back=True,
                        stopped_reason=stop_reason,
                    )
                )
                break

            prev_passed = {c.case_id for c in prev_card.cases if c.passed}
            cand_passed = {c.case_id for c in cand_card.cases if c.passed}
            broken_ids = sorted(prev_passed - cand_passed)
            improvement = cand_card.mean_score - prev_card.mean_score

            should_rollback = bool(broken_ids) or improvement < config.budget.min_score_improvement
            rollback_reason = None
            if broken_ids:
                rollback_reason = f"regression_broken_cases ({len(broken_ids)} broken: {broken_ids[:5]})"
            elif improvement < config.budget.min_score_improvement:
                rollback_reason = f"non_improvement ({improvement:.4f} < {config.budget.min_score_improvement})"

            ch = IterationChanges(
                iteration=it - 1,
                score_before=prev_card.mean_score,
                score_after=cand_card.mean_score,
                patches=patches,
                rolled_back=should_rollback,
                broken_case_ids=broken_ids,
                stopped_reason=rollback_reason,
            )
            changes_log.append(ch)
            save_iteration_artifacts(paths.iterations_dir, it, candidate_def, cand_card, changes=ch)
            scorecards.append(cand_card)

            if not should_rollback:
                definition = candidate_def
                accepted_card = cand_card
                save_agent_definition(definition, paths.root / "agent_definition.yaml")
                logger.log("phase8", "patch_accepted", iteration=it, payload={"mean_score": cand_card.mean_score})
            else:
                stop_reason = f"rollback_stop_after_iteration_{it}: {rollback_reason}"
                logger.log(
                    "phase8",
                    "rollback_triggered",
                    iteration=it,
                    payload={"delta": improvement, "broken_case_ids": broken_ids},
                )
                break
        else:
            if stop_reason == "completed":
                stop_reason = f"max_iterations_reached ({capped_iters})"

    # Evaluate final accepted definition once on unseen held-out eval cases
    if not budget_exhausted and holdout_cases:
        try:
            final_runner = GenericAgentRunner(
                definition=definition,
                retriever=retriever,
                provider=active_provider,
                csv_paths=csv_paths,
                logger=logger,
            )
            holdout_traces = _run_eval_traces(final_runner, holdout_cases, len(scorecards))
            holdout_card = score_iteration(
                max(0, len(scorecards) - 1),
                holdout_cases,
                holdout_traces,
                chunks_by_id,
                active_provider,
                judge_model=judge_model_arg,
                max_workers=max_workers,
            )
            (paths.iterations_dir / "holdout_scorecard.json").write_text(
                holdout_card.model_dump_json(indent=2), encoding="utf-8"
            )
            logger.log("phase8", "holdout_scored", payload={"holdout_score": holdout_card.mean_score})
        except BudgetExhaustedError as exc:
            budget_exhausted = True
            stop_reason = f"{stop_reason}; holdout_budget_exhausted: {exc}"

    # Ensure final agent_definition.yaml matches best accepted definition
    save_agent_definition(definition, paths.root / "agent_definition.yaml")

    artifact_links = {
        "requirements_json": "requirements.json",
        "groundability_report_json": "groundability_report.json",
        "agent_definition_yaml": "agent_definition.yaml",
        "eval_generation_prompt_md": "eval_generation_prompt.md",
        "eval_set_jsonl": "eval_set.jsonl",
        "eval_holdout_jsonl": "eval_holdout.jsonl",
        "eval_validation_report_json": "eval_validation_report.json",
        "source_inventory_json": "index/source_inventory.json",
        "chunk_manifest_json": "index/chunk_manifest.json",
        "events_jsonl": "logs/events.jsonl",
        "final_report_md": "final_report.md",
    }

    report = build_final_report(
        run_id=resolved_id,
        requirements=requirements,
        grounding=grounding,
        definition=definition,
        eval_validation=eval_validation,
        scorecards=scorecards,
        changes=changes_log,
        budget_used=tracker.snapshot(),
        budget_exhausted=budget_exhausted,
        stop_reason=stop_reason,
        artifact_links=artifact_links,
        accepted_scorecard=accepted_card,
        holdout_scorecard=holdout_card,
        single_model_judge=single_model_judge,
        output_dir=paths.root,
    )
    logger.log("phase9", "final_report_written", payload={"final_score": report.final_score, "stop_reason": stop_reason})
    return report
