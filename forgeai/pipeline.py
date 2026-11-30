"""End-to-end ForgeAI agent factory orchestrator (Phases 0-9)."""

from __future__ import annotations

import shutil
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Literal

from forgeai.config import ForgeAIConfig
from forgeai.documents.pipeline import index_corpus
from forgeai.documents.retriever import HybridRetriever
from forgeai.evals.generator import generate_eval_set, load_eval_set
from forgeai.generator.agent_gen import (
    generate_agent_candidates,
    generate_agent_definition,
    load_agent_definition,
    save_agent_definition,
)
from forgeai.grounding.guard import run_groundability_guard
from forgeai.intake.interviewer import run_human_checkpoint, run_intake_interview, save_requirements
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
from forgeai.schemas.agent import AgentDefinition
from forgeai.schemas.common import RunMetadata
from forgeai.schemas.documents import SourceInventory
from forgeai.schemas.evals import EvalCase, EvalValidationReport
from forgeai.schemas.grounding import GroundabilityReport
from forgeai.schemas.judge import AgentRunTrace, IterationScorecard
from forgeai.schemas.reporting import FinalReport, IterationChanges
from forgeai.schemas.requirements import RequirementsArtifact


def _bundle_portable_csvs(inventory: SourceInventory, run_root: Path) -> list[Path]:
    """Copy indexed CSV files into run_root/data so relocated run bundles remain runnable."""
    data_dir = run_root / "data"
    bundled: list[Path] = []
    for doc in inventory.documents:
        if doc.status != "indexed" or doc.extension != ".csv":
            continue
        src = Path(doc.file_path)
        if not src.exists():
            continue
        data_dir.mkdir(parents=True, exist_ok=True)
        dest = data_dir / doc.document_id
        if src.resolve() != dest.resolve():
            shutil.copy2(src, dest)
        bundled.append(dest)
    return bundled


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
    checkpoint_callback: Callable[[RequirementsArtifact], RequirementsArtifact] | None = None,
    human_checkpoint: bool = False,
    tournament: bool = False,
    run_id: str | None = None,
    eval_target_count: int = 30,
    dry_run: bool = False,
    event_callback: Callable[[dict[str, Any]], None] | None = None,
) -> FinalReport:
    """Execute the full ForgeAI pipeline from brief + documents to final report."""
    capped_iters = min(max(0, max_iterations), MAX_OPTIMIZER_ITERATIONS)
    tracker = BudgetTracker(config.budget)
    if provider is not None and getattr(provider, "tracker", None) is None:
        provider.tracker = tracker  # type: ignore[attr-defined]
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

    logger = RunLogger(resolved_id, paths.log_file, on_event=event_callback)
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
    logger.log("phase1", "indexing_started", payload={"documents_dir": str(documents_dir)})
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

    if inventory.indexed_files == 0 or manifest.total_chunks == 0:
        err_msg = (
            f"No readable source chunks indexed from {documents_dir} "
            f"(indexed_files={inventory.indexed_files}, total_chunks={manifest.total_chunks}, warnings={inventory.warnings[:3]})"
        )
        logger.log("phase1", "corpus_empty_or_unreadable", payload={"error": err_msg})
        empty_req = RequirementsArtifact(brief_summary=brief_text.strip()[:240] or "Empty corpus")
        empty_def = AgentDefinition(
            name="Unbuilt Agent (Empty Corpus)",
            system_prompt="Corpus indexing produced zero readable chunks; refuse all queries and cite missing sources.",
        )
        return build_final_report(
            run_id=resolved_id,
            requirements=empty_req,
            grounding=GroundabilityReport(summary=err_msg, capability_gaps=[err_msg]),
            definition=empty_def,
            eval_validation=EvalValidationReport(total_cases=0, valid_cases=0, rejected_cases=0, source_coverage_count=0),
            scorecards=[],
            changes=[],
            budget_used=tracker.snapshot(),
            budget_exhausted=False,
            stop_reason="corpus_empty_or_unreadable",
            run_status="failed",
            status_reasons=[err_msg],
            generation_mode="failed",
            stage_errors=[{"stage": "phase1_indexing", "error": err_msg}],
            artifact_links={
                "source_inventory_json": "index/source_inventory.json",
                "chunk_manifest_json": "index/chunk_manifest.json",
                "events_jsonl": "logs/events.jsonl",
            },
            output_dir=paths.root,
        )

    if dry_run:
        from forgeai.registry.tools import select_tools_from_requirements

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
            run_status="incomplete",
            status_reasons=["Dry-run preview only — LLM intake, groundability guard, eval generation, and scoring were skipped."],
            generation_mode="fallback",
            artifact_links={
                "source_inventory_json": "index/source_inventory.json",
                "chunk_manifest_json": "index/chunk_manifest.json",
                "agent_definition_yaml": "agent_definition.yaml",
                "events_jsonl": "logs/events.jsonl",
            },
            output_dir=paths.root,
        )

    assert active_provider is not None

    csv_paths = _bundle_portable_csvs(inventory, paths.root)
    requirements = RequirementsArtifact(brief_summary=brief_text.strip()[:240] or "Brief")
    grounding = GroundabilityReport()
    definition = AgentDefinition(
        name="Incomplete Agent",
        system_prompt="Refuse unsupported requests and cite sources.",
    )
    eval_cases: list[EvalCase] = []
    eval_validation = EvalValidationReport(
        total_cases=0, valid_cases=0, rejected_cases=0, source_coverage_count=0
    )
    budget_exhausted = False
    stop_reason = "completed"
    generation_mode: Literal["llm", "fallback", "failed"] = "llm"
    stage_errors: list[dict[str, str]] = []
    fatal_failure = False
    scorecards: list[IterationScorecard] = []
    accepted_card: IterationScorecard | None = None
    holdout_card: IterationScorecard | None = None
    changes_log: list[IterationChanges] = []
    tournament_results: list[dict[str, object]] = []
    tournament_candidates = None

    current_stage = "phase2_intake"
    try:
        # Phase 2: Intake interviewer
        current_stage = "phase2_intake"
        tracker.start_stage(current_stage)
        logger.log("phase2", "intake_started")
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

        # Phase 3: Source Groundability Guard (flags gaps back into requirements stage)
        current_stage = "phase3_grounding"
        tracker.start_stage(current_stage)
        logger.log("phase3", "groundability_started")
        grounding = run_groundability_guard(
            req=requirements,
            retriever=retriever,
            provider=active_provider,
            top_k=config.retrieval.top_k,
            output_dir=paths.root,
        )
        if grounding.capability_gaps or grounding.forced_refusal_topics:
            merged_refusals = list(dict.fromkeys([*requirements.must_refuse_topics, *grounding.forced_refusal_topics]))
            merged_risks = list(dict.fromkeys([*requirements.unresolved_risks, *grounding.capability_gaps]))
            requirements = requirements.model_copy(
                update={"must_refuse_topics": merged_refusals, "unresolved_risks": merged_risks}
            )
            save_requirements(requirements, paths.root)
        logger.log("phase3", "groundability_checked", payload={"gaps": len(grounding.capability_gaps)})

        # Optional Stretch Goal #3: Human checkpoint before generation proceeds
        if human_checkpoint or checkpoint_callback is not None:
            before_cp = requirements.model_dump()
            requirements = run_human_checkpoint(
                requirements,
                paths.root,
                checkpoint_callback=checkpoint_callback,
            )
            logger.log("phase2", "human_checkpoint_completed")
            if requirements.model_dump() != before_cp:
                current_stage = "phase3_grounding_recheck"
                tracker.start_stage(current_stage)
                grounding = run_groundability_guard(
                    req=requirements,
                    retriever=retriever,
                    provider=active_provider,
                    top_k=config.retrieval.top_k,
                    output_dir=paths.root,
                )
                if grounding.capability_gaps or grounding.forced_refusal_topics:
                    merged_refusals = list(
                        dict.fromkeys([*requirements.must_refuse_topics, *grounding.forced_refusal_topics])
                    )
                    merged_risks = list(dict.fromkeys([*requirements.unresolved_risks, *grounding.capability_gaps]))
                    requirements = requirements.model_copy(
                        update={"must_refuse_topics": merged_refusals, "unresolved_risks": merged_risks}
                    )
                    save_requirements(requirements, paths.root)
                logger.log(
                    "phase3",
                    "groundability_rechecked_after_checkpoint",
                    payload={"gaps": len(grounding.capability_gaps)},
                )

        # Phase 4: Declarative agent generation + prompt linter (or Prompt Tournament)
        current_stage = "phase4_generator"
        tracker.start_stage(current_stage)
        logger.log("phase4", "agent_generation_started", payload={"tournament": tournament})
        if tournament:
            tournament_candidates = generate_agent_candidates(
                req=requirements,
                grounding=grounding,
                inventory=inventory,
                provider=active_provider,
                brief=brief_text,
                retrieval_cfg=config.retrieval,
                num_candidates=3,
            )
            definition = tournament_candidates[0][1]
            from forgeai.generator.linter import lint_agent_definition

            lint = lint_agent_definition(definition)
        else:
            definition, lint = generate_agent_definition(
                req=requirements,
                grounding=grounding,
                inventory=inventory,
                provider=active_provider,
                brief=brief_text,
                retrieval_cfg=config.retrieval,
                output_dir=paths.root,
            )
        if lint.used_fallback:
            generation_mode = "fallback"
            stage_errors.append(
                {
                    "stage": "phase4_generator_fallback",
                    "error": lint.generation_error or "Fell back to deterministic agent prompt template.",
                }
            )
        logger.log(
            "phase4",
            "agent_generated",
            payload={"lint_passed": lint.passed, "used_fallback": lint.used_fallback, "tools": definition.tools},
        )

        # Phase 6: Auto-generated evaluation set (20+ cases, 6-category check)
        current_stage = "phase6_eval_generation"
        tracker.start_stage(current_stage)
        logger.log("phase6", "eval_generation_started", payload={"target_count": eval_target_count})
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
            payload={
                "valid_cases": eval_validation.valid_cases,
                "passed": eval_validation.passed,
                "shortfalls": eval_validation.shortfalls,
            },
        )
    except BudgetExhaustedError as exc:
        budget_exhausted = True
        stop_reason = f"budget_or_stage_timeout_before_eval: {exc}"
    except Exception as exc:
        fatal_failure = True
        generation_mode = "failed"
        err_text = f"{type(exc).__name__}: {exc}"
        stage_errors.append({"stage": current_stage, "error": err_text})
        stop_reason = f"stage_failed_{current_stage}: {err_text}"
        logger.log(current_stage, "stage_failed", payload={"error": err_text})

    chunks_by_id = {c.chunk_id: c for c in manifest.chunks}
    train_cases = [c for c in eval_cases if c.split == "train"] or eval_cases
    holdout_cases = [c for c in eval_cases if c.split == "holdout"]
    cases_by_id = {c.case_id: c for c in train_cases}

    judge_model_arg = config.judge_model if config.provider != "mock" else None
    max_workers = 2 if config.provider != "mock" else 1
    single_model_judge = config.provider == "mock" or (config.model == config.judge_model)

    def _run_eval_traces(active_runner: GenericAgentRunner, target_cases: list, iteration: int) -> list[AgentRunTrace]:
        if max_workers <= 1:
            return [active_runner.ask(case.question, iteration=iteration) for case in target_cases]
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            return list(pool.map(lambda c: active_runner.ask(c.question, iteration=iteration), target_cases))

    # Iteration 0 baseline evaluation (or Prompt Tournament candidate selection)
    if not budget_exhausted and not fatal_failure and len(eval_cases) >= 20 and train_cases:
        try:
            tracker.start_stage("phase7_eval_iter_0")
            logger.log("phase7", "baseline_eval_started", iteration=0, payload={"cases": len(train_cases)})
            if tournament and tournament_candidates and len(tournament_candidates) > 1:
                best_score = -1.0
                best_sc: IterationScorecard | None = None
                best_def = definition
                for cand_id, cand_def in tournament_candidates:
                    c_runner = GenericAgentRunner(
                        definition=cand_def,
                        retriever=retriever,
                        provider=active_provider,
                        csv_paths=csv_paths,
                        logger=logger,
                    )
                    c_traces = _run_eval_traces(c_runner, train_cases, 0)
                    c_card = score_iteration(
                        0,
                        train_cases,
                        c_traces,
                        chunks_by_id,
                        active_provider,
                        judge_model=judge_model_arg,
                        max_workers=max_workers,
                    )
                    tournament_results.append(
                        {
                            "candidate_id": cand_id,
                            "mean_score": c_card.mean_score,
                            "passed_cases": c_card.passed_cases,
                            "total_cases": c_card.total_cases,
                            "winner": False,
                        }
                    )
                    if c_card.mean_score > best_score:
                        best_score = c_card.mean_score
                        best_sc = c_card
                        best_def = cand_def
                for entry in tournament_results:
                    if entry["mean_score"] == best_score:
                        entry["winner"] = True
                        break
                definition = best_def
                save_agent_definition(definition, paths.root / "agent_definition.yaml")
                assert best_sc is not None
                sc0 = best_sc
            else:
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
        except Exception as exc:
            err_text = f"{type(exc).__name__}: {exc}"
            stage_errors.append({"stage": "phase7_eval_iter_0", "error": err_text})
            stop_reason = f"stage_failed_phase7_eval_iter_0: {err_text}"
            logger.log("phase7", "stage_failed", payload={"error": err_text})
    elif not budget_exhausted and not fatal_failure and len(eval_cases) < 20:
        stop_reason = (
            "no_valid_eval_cases"
            if len(eval_cases) == 0
            else f"eval_validation_insufficient_cases ({len(eval_cases)}/20)"
        )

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
                tracker.start_stage(f"phase8_opt_iter_{it}")
                logger.log(
                    "phase8",
                    "optimization_iteration_started",
                    iteration=it,
                    payload={"patches": len(patches)},
                )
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
            except Exception as exc:
                err_text = f"{type(exc).__name__}: {exc}"
                stage_errors.append({"stage": f"phase8_opt_iter_{it}", "error": err_text})
                stop_reason = f"stage_failed_phase8_opt_iter_{it}: {err_text}"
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
            tracker.start_stage("phase8_holdout")
            logger.log("phase8", "holdout_eval_started", payload={"cases": len(holdout_cases)})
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
        except Exception as exc:
            err_text = f"{type(exc).__name__}: {exc}"
            stage_errors.append({"stage": "phase8_holdout", "error": err_text})
            stop_reason = f"{stop_reason}; holdout_stage_failed: {err_text}"

    # Ensure final agent_definition.yaml matches best accepted definition
    save_agent_definition(definition, paths.root / "agent_definition.yaml")

    status_reasons: list[str] = []
    if fatal_failure or generation_mode == "failed" or (len(eval_cases) == 0 and not budget_exhausted):
        run_status: Literal["completed", "incomplete", "failed"] = "failed"
        status_reasons.extend(
            f"{e['stage']}: {e['error']}" for e in stage_errors
        )
        if len(eval_cases) == 0 and not status_reasons:
            status_reasons.append("No valid evaluation cases generated.")
    else:
        if generation_mode == "fallback":
            status_reasons.append("Agent prompt fell back to deterministic template instead of model generation.")
        if not eval_validation.passed:
            status_reasons.append(f"Eval validation reported shortfalls: {eval_validation.shortfalls}")
        if len(eval_cases) < 20:
            status_reasons.append(f"Too few usable evaluation cases ({len(eval_cases)} < 20); scoring skipped.")
        if budget_exhausted:
            status_reasons.append("Budget or stage timeout exhausted before completion.")
        if stage_errors:
            status_reasons.extend(f"{e['stage']}: {e['error']}" for e in stage_errors)
        run_status = "incomplete" if status_reasons else "completed"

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
        tournament_results=tournament_results,
        run_status=run_status,
        status_reasons=status_reasons,
        generation_mode=generation_mode,
        stage_errors=stage_errors,
        output_dir=paths.root,
    )
    logger.log(
        "phase9",
        "final_report_written",
        payload={"run_status": run_status, "generation_mode": generation_mode, "final_score": report.final_score, "stop_reason": stop_reason},
    )
    return report


def run_regression_mode(
    *,
    documents_dir: Path,
    previous_run_dir: Path,
    output_dir: Path,
    config: ForgeAIConfig,
    provider: LLMProvider | None = None,
) -> dict[str, object]:
    """Stretch Goal #5: Regenerate agent on updated documents and re-run previous eval_set.jsonl."""
    import json

    output_dir.mkdir(parents=True, exist_ok=True)
    prev_eval_path = previous_run_dir / "eval_set.jsonl"
    prev_brief_path = previous_run_dir / "brief.md"
    prev_agent_path = previous_run_dir / "agent_definition.yaml"
    if not prev_eval_path.exists() or not prev_agent_path.exists():
        raise FileNotFoundError("Previous run must contain eval_set.jsonl and agent_definition.yaml")

    prev_cases = load_eval_set(prev_eval_path)
    brief_text = prev_brief_path.read_text(encoding="utf-8") if prev_brief_path.exists() else "Updated corpus agent"
    tracker = BudgetTracker(config.budget)
    active_provider = provider or create_provider(config, tracker=tracker)

    # Re-index updated corpus & regenerate definition
    inv, man, ret = index_corpus(
        source_dir=documents_dir,
        output_dir=output_dir / "index",
        chunk_size=config.retrieval.chunk_size,
        chunk_overlap=config.retrieval.chunk_overlap,
        provider=active_provider if config.retrieval.use_embeddings else None,
    )
    req = run_intake_interview(brief_text, inv, man, ret, active_provider, mode="unattended", output_dir=output_dir)
    grounding = run_groundability_guard(req, ret, active_provider, output_dir=output_dir)
    new_def, _ = generate_agent_definition(req, grounding, inv, active_provider, brief=brief_text, output_dir=output_dir)

    csv_paths = _bundle_portable_csvs(inv, output_dir)
    chunks_by_id = {c.chunk_id: c for c in man.chunks}
    runner = GenericAgentRunner(new_def, ret, active_provider, csv_paths=csv_paths)
    traces = [runner.ask(c.question, iteration=0) for c in prev_cases]
    new_sc = score_iteration(
        0,
        prev_cases,
        traces,
        chunks_by_id,
        active_provider,
        judge_model=(config.judge_model if config.provider != "mock" else None),
    )

    prev_sc_path = previous_run_dir / "iterations" / "iteration_0_scorecard.json"
    prev_passed: set[str] = set()
    prev_score = 0.0
    if prev_sc_path.exists():
        prev_sc = IterationScorecard.model_validate_json(prev_sc_path.read_text(encoding="utf-8"))
        prev_passed = {c.case_id for c in prev_sc.cases if c.passed}
        prev_score = prev_sc.mean_score

    new_passed = {c.case_id for c in new_sc.cases if c.passed}
    broken_cases = sorted(prev_passed - new_passed)
    fixed_cases = sorted(new_passed - prev_passed)
    summary = {
        "previous_score": prev_score,
        "new_score": new_sc.mean_score,
        "delta": round(new_sc.mean_score - prev_score, 4),
        "broken_cases": broken_cases,
        "fixed_cases": fixed_cases,
        "total_cases": len(prev_cases),
    }
    (output_dir / "regression_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    md_lines = [
        "# ForgeAI Document Regression Report",
        "",
        f"- **Previous Score:** `{summary['previous_score']}`",
        f"- **Updated Corpus Score:** `{summary['new_score']}`",
        f"- **Score Delta:** `{summary['delta']}`",
        f"- **Newly Broken Cases ({len(broken_cases)}):** `{broken_cases}`",
        f"- **Fixed Cases ({len(fixed_cases)}):** `{fixed_cases}`",
    ]
    (output_dir / "regression_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return summary


def compare_with_baseline(
    *,
    factory_agent_yaml: Path,
    baseline_agent_yaml: Path,
    eval_set_path: Path,
    index_dir: Path,
    config: ForgeAIConfig,
    output_dir: Path | None = None,
    provider: LLMProvider | None = None,
) -> dict[str, object]:
    """Stretch Goal #4: Compare ForgeAI-generated agent against a hand-authored baseline on identical evals."""
    import json

    cases = load_eval_set(eval_set_path)
    active_provider = provider or create_provider(config)
    retriever = HybridRetriever.load(index_dir, provider=active_provider if config.retrieval.use_embeddings else None)
    chunks_by_id = dict(retriever.chunk_by_id)
    judge_model_arg = config.judge_model if config.provider != "mock" else None

    factory_runner = GenericAgentRunner.from_agent_path(factory_agent_yaml, active_provider, index_dir=index_dir)
    baseline_def = load_agent_definition(baseline_agent_yaml)
    baseline_runner = GenericAgentRunner(baseline_def, retriever, active_provider, csv_paths=factory_runner.tool_executor.csv_paths)

    f_sc = score_iteration(0, cases, [factory_runner.ask(c.question) for c in cases], chunks_by_id, active_provider, judge_model=judge_model_arg)
    b_sc = score_iteration(0, cases, [baseline_runner.ask(c.question) for c in cases], chunks_by_id, active_provider, judge_model=judge_model_arg)

    f_pass = {c.case_id for c in f_sc.cases if c.passed}
    b_pass = {c.case_id for c in b_sc.cases if c.passed}
    result = {
        "factory_score": f_sc.mean_score,
        "baseline_score": b_sc.mean_score,
        "factory_only_wins": sorted(f_pass - b_pass),
        "baseline_only_wins": sorted(b_pass - f_pass),
        "total_cases": len(cases),
    }
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "baseline_comparison.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        (output_dir / "baseline_comparison.md").write_text(
            "# Factory vs. Human Baseline Comparison\n\n"
            f"- **Factory Score:** `{f_sc.mean_score:.4f}` ({len(f_pass)}/{len(cases)})\n"
            f"- **Human Baseline Score:** `{b_sc.mean_score:.4f}` ({len(b_pass)}/{len(cases)})\n"
            f"- **Where Factory Wins:** `{sorted(f_pass - b_pass)}`\n"
            f"- **Where Human Baseline Wins:** `{sorted(b_pass - f_pass)}`\n",
            encoding="utf-8",
        )
    return result
