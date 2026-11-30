"""Rigorous tests for all 13 readiness, groundability, resource, error, and CLI fixes."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from forgeai.cli import app
from forgeai.config import BudgetConfig, ForgeAIConfig, RetrievalConfig, load_config
from forgeai.documents.pipeline import index_corpus
from forgeai.evals.generator import _select_representative_chunks, generate_eval_set
from forgeai.generator.agent_gen import generate_agent_definition
from forgeai.intake.interviewer import run_intake_interview
from forgeai.llm import MockLLMProvider
from forgeai.pipeline import run_factory_build
from forgeai.registry.tools import ToolExecutor
from forgeai.resources import load_prompt_resource, resolve_config_path
from forgeai.runner.agent_runner import GenericAgentRunner
from forgeai.schemas.agent import AgentDefinition
from forgeai.schemas.documents import ChunkManifest, ChunkRecord
from forgeai.schemas.grounding import GroundabilityReport
from forgeai.schemas.requirements import RequirementsArtifact


def test_interactive_clarifications_update_structured_requirements(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "policy.md").write_text("# HR Policy\nShore staff get 24 days annual leave.", encoding="utf-8")
    inv, man, ret = index_corpus(docs, tmp_path / "idx")

    def intake_mock(prompt: str, sys_p: str | None, jm: bool) -> str:
        if "CLARIFICATION ANSWERS FROM USER:" in prompt:
            return json.dumps(
                {
                    "brief_summary": "Shore staff HR leave assistant excluding contractors.",
                    "purpose": "Answer permanent shore staff leave questions and refuse contractor requests.",
                    "audience": ["permanent shore staff"],
                    "tone": "direct and formal",
                    "output_expectations": "bullet points",
                    "in_scope_topics": ["annual leave for permanent shore staff"],
                    "must_answer_topics": ["annual leave accrual"],
                    "must_refuse_topics": ["contractor pay", "stock options"],
                    "allowed_tools": [],
                    "unresolved_risks": [],
                }
            )
        return json.dumps(
            {
                "brief_summary": "HR assistant",
                "purpose": "Answer HR questions",
                "audience": ["staff"],
                "tone": "neutral",
                "output_expectations": "concise summary",
                "in_scope_topics": ["leave"],
                "must_answer_topics": ["leave"],
                "must_refuse_topics": ["stock options"],
                "allowed_tools": [],
                "assumptions": [],
                "clarifying_questions": ["Should contractors be excluded and answers formatted as bullets?"],
                "unresolved_risks": ["Unclear contractor inclusion"],
            }
        )

    out_dir = tmp_path / "out_intake"
    answers = iter(["Exclude contractors completely; respond using bullet points for permanent shore staff."])
    req = run_intake_interview(
        brief="HR policy assistant",
        inventory=inv,
        manifest=man,
        retriever=ret,
        provider=MockLLMProvider(responder=intake_mock),
        mode="interactive",
        answer_callback=lambda _q: next(answers),
        output_dir=out_dir,
    )
    assert "contractor pay" in req.must_refuse_topics
    assert "permanent shore staff" in req.audience
    assert req.output_expectations == "bullet points"
    saved = RequirementsArtifact.model_validate_json((out_dir / "requirements.json").read_text(encoding="utf-8"))
    assert "contractor pay" in saved.must_refuse_topics
    assert saved.tone == "direct and formal"


def test_groundability_rechecked_after_checkpoint_edits(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "leave.md").write_text("# Leave\nPermanent shore staff receive 24 days annual leave.", encoding="utf-8")

    grounding_calls: list[str] = []

    def mock_resp(p: str, s: str | None, jm: bool) -> str:
        if "ALLOWED_TOOL_REGISTRY" in p:
            return json.dumps(
                {
                    "brief_summary": "Shore leave helper",
                    "in_scope_topics": ["annual leave"],
                    "must_answer_topics": ["annual leave"],
                    "must_refuse_topics": ["salary"],
                    "allowed_tools": [],
                    "clarifying_questions": [],
                }
            )
        if "CLAIM:" in p:
            grounding_calls.append(p)
            if "cryptocurrency" in p.lower():
                return json.dumps(
                    {
                        "status": "UNSUPPORTED",
                        "cited_chunk_ids": [],
                        "explanation": "No crypto policy exists in corpus.",
                        "recommended_behavior": "refuse_and_explain_gap",
                    }
                )
            cids = re.findall(r"\[([^\]]+)\]", p)
            return json.dumps({"status": "SUPPORTED", "cited_chunk_ids": cids[:1], "recommended_behavior": "answer_with_citation"})
        if "GROUNDABILITY SUMMARY" in p:
            return json.dumps(
                {
                    "name": "Shore Leave Agent",
                    "system_prompt": "Answer annual leave questions, cite chunk IDs, and refuse cryptocurrency or salary asks.",
                }
            )
        if "TARGET TOTAL CASES" in p:
            return json.dumps([])
        return json.dumps({"answer": "Refused.", "citations": [], "confidence": 0.9, "refusal_reason": "Unsupported"})

    def add_unsupported_claim(req: RequirementsArtifact) -> RequirementsArtifact:
        return req.model_copy(update={"must_answer_topics": [*req.must_answer_topics, "cryptocurrency reimbursement"]})

    out_dir = tmp_path / "cp_recheck"
    cfg = ForgeAIConfig(
        provider="mock",
        max_iterations=0,
        retrieval=RetrievalConfig(use_embeddings=False, min_evidence_score=0.05),
        budget=BudgetConfig(max_tokens=100_000, max_llm_calls=100),
    )
    rep = run_factory_build(
        brief_text="Answer annual leave questions.",
        documents_dir=docs,
        output_dir=out_dir,
        config=cfg,
        provider=MockLLMProvider(responder=mock_resp),
        human_checkpoint=True,
        checkpoint_callback=add_unsupported_claim,
        run_id=".",
    )
    events_text = (out_dir / "logs" / "events.jsonl").read_text(encoding="utf-8")
    assert "groundability_rechecked_after_checkpoint" in events_text
    assert any("cryptocurrency reimbursement" in g.lower() for g in rep.capability_gaps)
    saved_req = RequirementsArtifact.model_validate_json((out_dir / "requirements.json").read_text(encoding="utf-8"))
    assert any("cryptocurrency" in t.lower() for t in saved_req.must_refuse_topics)


def test_resources_and_config_work_from_arbitrary_cwd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    cfg = load_config()
    assert cfg.retrieval.chunk_size > 0
    assert resolve_config_path("default.yaml").is_file()
    for fname in ("requirements.md", "groundability.md", "agent_generator.md", "eval_generator.md", "judge.md"):
        assert len(load_prompt_resource(fname)) > 50

    with pytest.raises(FileNotFoundError):
        load_config(config_path=tmp_path / "does_not_exist.yaml")


def test_empty_corpus_fails_explicitly(tmp_path: Path) -> None:
    empty_docs = tmp_path / "empty_docs"
    empty_docs.mkdir()
    brief = tmp_path / "brief.md"
    brief.write_text("Answer company policy questions.", encoding="utf-8")

    cfg = ForgeAIConfig(provider="mock", retrieval=RetrievalConfig(use_embeddings=False))
    rep = run_factory_build(
        brief_text="Answer company policy questions.",
        documents_dir=empty_docs,
        output_dir=tmp_path / "out_empty",
        config=cfg,
        provider=MockLLMProvider(),
        run_id=".",
    )
    assert rep.run_status == "failed"
    assert rep.stop_reason == "corpus_empty_or_unreadable"
    assert rep.generation_mode == "failed"
    assert rep.stage_errors and rep.stage_errors[0]["stage"] == "phase1_indexing"

    cli = CliRunner()
    res = cli.invoke(
        app,
        ["build", "--brief", str(brief), "--documents", str(empty_docs), "--output", str(tmp_path / "cli_empty"), "--dry-run"],
    )
    assert res.exit_code == 1
    assert "Build FAILED" in res.output


def test_stage_failure_and_generator_fallback_reporting(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "handbook.md").write_text("# Policy\nAll visits require badge sign-in.", encoding="utf-8")

    # 1. Intake stage crash -> explicit failed FinalReport instead of unhandled crash
    def broken_intake(p: str, s: str | None, jm: bool) -> str:
        raise RuntimeError("Upstream 503 service unavailable")

    cfg = ForgeAIConfig(provider="mock", retrieval=RetrievalConfig(use_embeddings=False))
    rep_fail = run_factory_build(
        brief_text="Visitor badge assistant",
        documents_dir=docs,
        output_dir=tmp_path / "out_stage_fail",
        config=cfg,
        provider=MockLLMProvider(responder=broken_intake),
        run_id=".",
    )
    assert rep_fail.run_status == "failed"
    assert rep_fail.generation_mode == "failed"
    assert any(e["stage"] == "phase2_intake" for e in rep_fail.stage_errors)

    # 2. Generator model error -> used_fallback tracked explicitly and status != ready
    inv, _man, _ret = index_corpus(docs, tmp_path / "idx_fb")
    req = RequirementsArtifact(
        brief_summary="Visitor assistant",
        audience=["front desk"],
        output_expectations="concise bullet points",
        in_scope_topics=["badge sign-in"],
        must_answer_topics=["badge sign-in"],
        must_refuse_topics=["payroll"],
    )
    grounding = GroundabilityReport(overall_groundable=True, summary="Supported")

    def broken_gen(p: str, s: str | None, jm: bool) -> str:
        raise RuntimeError("Generator quota exhausted")

    defn, lint = generate_agent_definition(
        req,
        grounding,
        inv,
        MockLLMProvider(responder=broken_gen),
        output_dir=tmp_path / "gen_fb",
    )
    assert lint.passed is True
    assert lint.used_fallback is True
    assert lint.generation_error and "Generator quota exhausted" in lint.generation_error
    assert "concise bullet points" in defn.system_prompt.lower()


def test_eval_shortfall_marks_run_incomplete_and_cli_exits_nonzero(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "guide.md").write_text("# Guide\nSafety vests are mandatory on deck.", encoding="utf-8")
    brief = tmp_path / "brief.md"
    brief.write_text("Deck safety vest guide.", encoding="utf-8")

    # Provider produces only 3 eval cases -> below 20 and below category minimums
    def short_eval_mock(p: str, s: str | None, jm: bool) -> str:
        if "ALLOWED_TOOL_REGISTRY" in p:
            return json.dumps(
                {
                    "brief_summary": "Deck safety assistant",
                    "in_scope_topics": ["safety vests"],
                    "must_answer_topics": ["safety vests"],
                    "must_refuse_topics": ["medical advice"],
                    "allowed_tools": [],
                    "clarifying_questions": [],
                }
            )
        if "CLAIM:" in p:
            cids = re.findall(r"\[([^\]]+)\]", p)
            return json.dumps({"status": "SUPPORTED", "cited_chunk_ids": cids[:1], "recommended_behavior": "answer_with_citation"})
        if "GROUNDABILITY SUMMARY" in p:
            return json.dumps(
                {
                    "name": "Deck Safety Assistant",
                    "system_prompt": "Answer safety vest rules, cite chunk IDs, and refuse medical advice.",
                }
            )
        if "TARGET TOTAL CASES" in p or "PRIORITY MISSING CATEGORY" in p:
            cids = re.findall(r"\[([^\]]+)\]", p)
            return json.dumps(
                [
                    {
                        "category": "answerable_single_source",
                        "question": "Are safety vests mandatory on deck?",
                        "expected_behavior": "answer",
                        "expected_sources": ["guide.md"],
                        "expected_facts": ["Safety vests are mandatory"],
                        "source_chunk_ids": [cids[0]],
                    }
                ]
            )
        return json.dumps({"answer": "Refused.", "citations": [], "confidence": 0.9, "refusal_reason": "Unsupported"})

    out_dir = tmp_path / "short_run"
    cfg = ForgeAIConfig(
        provider="mock",
        max_iterations=1,
        retrieval=RetrievalConfig(use_embeddings=False, min_evidence_score=0.05),
        budget=BudgetConfig(max_tokens=100_000, max_llm_calls=100),
    )
    rep = run_factory_build(
        brief_text="Deck safety vest guide.",
        documents_dir=docs,
        output_dir=out_dir,
        config=cfg,
        provider=MockLLMProvider(responder=short_eval_mock),
        run_id=".",
    )
    assert rep.run_status == "incomplete"
    assert rep.optimization_score is None
    assert rep.final_score == 0.0
    assert any("Too few usable evaluation cases" in r for r in rep.status_reasons)

    # Verify CLI exits with code 2 when incomplete
    cfg_file = tmp_path / "mock_cfg.yaml"
    cfg_file.write_text("provider: mock\nretrieval:\n  use_embeddings: false\n", encoding="utf-8")
    cli = CliRunner()
    res = cli.invoke(
        app,
        [
            "build",
            "--brief",
            str(brief),
            "--documents",
            str(docs),
            "--output",
            str(tmp_path / "cli_short"),
            "--config",
            str(cfg_file),
            "--provider",
            "mock",
        ],
    )
    assert res.exit_code == 1 or res.exit_code == 2
    assert "Build complete" not in res.output


def test_eval_sampling_covers_all_documents_beyond_18(tmp_path: Path) -> None:
    chunks = [
        ChunkRecord(
            chunk_id=f"doc_{i:02d}.md:sec:c1",
            document_id=f"doc_{i:02d}.md",
            file_path=f"doc_{i:02d}.md",
            source_type="md",
            location="sec",
            char_start=0,
            char_end=50,
            text=f"Unique policy fact {i} specifies threshold {100 + i}.",
        )
        for i in range(22)
    ]
    manifest = ChunkManifest(chunk_size=700, chunk_overlap=100, chunks=chunks, total_chunks=22)
    rep_chunks = _select_representative_chunks(manifest, limit=16, topics=["threshold"])
    represented_docs = {c.document_id for c in rep_chunks}
    assert len(represented_docs) == 22

    # Validate document_coverage shortfall if evals reference only 1 of 4 docs
    small_manifest = ChunkManifest(chunk_size=700, chunk_overlap=100, chunks=chunks[:4], total_chunks=4)
    req = RequirementsArtifact(brief_summary="Multi-doc policy", in_scope_topics=["policy"], must_refuse_topics=["none"])
    distinct_qs = [
        "Summarize alpha threshold requirements?",
        "Explain bravo compliance threshold limit?",
        "When does charlie inspection apply?",
        "Describe delta audit threshold calculation?",
        "State echo safety verification limit?",
        "Detail foxtrot operational reporting rule?",
    ]
    single_doc_evals = [
        {
            "category": "answerable_single_source",
            "question": q_txt,
            "expected_behavior": "answer",
            "expected_sources": ["doc_00.md"],
            "expected_facts": ["Unique policy fact 0"],
            "source_chunk_ids": ["doc_00.md:sec:c1"],
        }
        for q_txt in distinct_qs
    ]
    eval_cases, val = generate_eval_set(
        req,
        GroundabilityReport(overall_groundable=True),
        small_manifest,
        MockLLMProvider(responder=lambda *_: json.dumps(single_doc_evals)),
        target_count=20,
    )
    assert len(eval_cases) >= 6
    assert "document_coverage" in val.shortfalls
    assert val.passed is False


def test_tool_validation_multistep_loop_and_weather_requires_coords(tmp_path: Path) -> None:
    csv_file = tmp_path / "spares.csv"
    csv_file.write_text("part_no,unit_price_usd,stock\nSP-100,85.50,14\n", encoding="utf-8")
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "spares.csv").write_text(csv_file.read_text(encoding="utf-8"), encoding="utf-8")
    _inv, _man, ret = index_corpus(docs, tmp_path / "idx")

    exe = ToolExecutor(enabled_tools=["csv_lookup", "calculator", "weather_lookup"], csv_paths=[csv_file])
    with pytest.raises(ValueError, match="latitude"):
        exe.execute("weather_lookup", {})
    with pytest.raises(ValueError, match="query"):
        exe.execute("csv_lookup", {"query": "   "})
    with pytest.raises(ValueError, match="expression"):
        exe.execute("calculator", {"expression": ""})

    # Multi-step tool chaining: step 1 -> csv_lookup, step 2 -> calculator, step 3 -> final answer
    calls = 0

    def chain_mock(prompt: str, sys_p: str | None, jm: bool) -> str:
        nonlocal calls
        calls += 1
        if calls == 1:
            return json.dumps({"tool_call": {"name": "csv_lookup", "args": {"query": "SP-100"}}})
        if calls == 2:
            return json.dumps({"tool_call": {"name": "calculator", "args": {"expression": "85.50 * 4"}}})
        return json.dumps(
            {
                "answer": "4 units of SP-100 cost 342.0 USD.",
                "citations": ["spares.csv:r1-1:c1"],
                "confidence": 0.96,
                "refusal_reason": None,
            }
        )

    defn = AgentDefinition(
        name="Chained Tools Agent",
        system_prompt="Use csv_lookup and calculator, cite chunk IDs, and refuse unsupported asks.",
        tools=["csv_lookup", "calculator"],
    )
    runner = GenericAgentRunner(defn, ret, MockLLMProvider(responder=chain_mock), csv_paths=[csv_file])
    trace = runner.ask("How much do 4 units of SP-100 cost?")
    assert trace.contract_passed is True
    assert [t["name"] for t in trace.invoked_tools] == ["csv_lookup", "calculator"]
    assert trace.parsed_output is not None
    assert len(trace.parsed_output.tool_evidence) == 2


def test_ui_dry_run_defaults_false() -> None:
    ui_text = Path("forgeai/ui.py").read_text(encoding="utf-8")
    assert 'checkbox(\n            "Dry Run' in ui_text
    assert "value=False" in ui_text


def test_intake_string_fields_normalized_and_never_split_into_chars(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "spares.csv").write_text("part_no,name\nSP-101,Mechanical Seal\n", encoding="utf-8")
    inv, man, ret = index_corpus(docs, tmp_path / "idx")

    # 1. String-valued fields must stay whole items rather than splitting into single characters
    def string_intake_mock(prompt: str, sys_p: str | None, jm: bool) -> str:
        return json.dumps(
            {
                "brief_summary": "Spares assistant",
                "purpose": "Look up ship spares catalogue items",
                "audience": "Fleet engineers and marine superintendents",
                "tone": "concise",
                "output_expectations": "JSON with citations",
                "in_scope_topics": "Spare parts catalogue lookup",
                "must_answer_topics": "Stock levels and unit prices",
                "must_refuse_topics": "Crew payroll",
                "allowed_tools": "csv_lookup",
                "assumptions": "Standard port inventory only",
                "clarifying_questions": "Should lead times include weekends?",
                "unresolved_risks": "Minor lead-time ambiguity",
            }
        )

    req_str = run_intake_interview(
        brief="Look up spare parts from CSV catalogue",
        inventory=inv,
        manifest=man,
        retriever=ret,
        provider=MockLLMProvider(responder=string_intake_mock),
        mode="unattended",
    )
    assert req_str.audience == ["Fleet engineers and marine superintendents"]
    assert req_str.in_scope_topics == ["Spare parts catalogue lookup"]
    assert req_str.must_answer_topics == ["Stock levels and unit prices"]
    assert req_str.must_refuse_topics == ["Crew payroll"]
    assert req_str.clarifying_questions == ["Should lead times include weekends?"]

    # 2. List-valued fields also preserve items cleanly
    def list_intake_mock(prompt: str, sys_p: str | None, jm: bool) -> str:
        return json.dumps(
            {
                "brief_summary": "Spares assistant",
                "audience": ["Fleet engineers", "Marine superintendents"],
                "in_scope_topics": ["Spare parts", "Approvals"],
                "must_answer_topics": ["SP-101 price"],
                "must_refuse_topics": ["Crew payroll", "Chartering"],
                "allowed_tools": ["csv_lookup"],
                "clarifying_questions": [],
            }
        )

    req_list = run_intake_interview(
        brief="Look up spare parts from CSV catalogue",
        inventory=inv,
        manifest=man,
        retriever=ret,
        provider=MockLLMProvider(responder=list_intake_mock),
        mode="unattended",
    )
    assert req_list.audience == ["Fleet engineers", "Marine superintendents"]
    assert len(req_list.audience) == 2

    # 3. Non-string/non-list type fails validation explicitly
    with pytest.raises((TypeError, ValidationError)):
        RequirementsArtifact(brief_summary="Bad audience", audience=12345)  # type: ignore[arg-type]


def test_tool_selection_rejects_uncorroborated_allowed_tools(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "spares_catalogue.csv").write_text("part_no,stock,unit_price_usd\nSP-101,14,85.50\n", encoding="utf-8")
    inv, _man, _ret = index_corpus(docs, tmp_path / "idx")

    from forgeai.registry.tools import select_tools_with_rationale

    ship_spares_brief = (
        "Build a ship-spares procurement assistant for fleet engineers and marine superintendents. "
        "The assistant must look up spare parts, stock levels, unit prices, and lead times from the supplied CSV catalogue "
        "and apply our supplier and procurement approval rules accurately."
    )
    req = RequirementsArtifact(
        brief_summary="Ship spares catalogue and supplier rules assistant",
        purpose="Look up spare parts, stock levels, unit prices, and lead times from CSV catalogue.",
        audience=["Fleet engineers and marine superintendents"],
        in_scope_topics=["Spare parts lookup", "Supplier approval rules"],
        must_answer_topics=["Stock levels", "Unit prices", "Lead times"],
        allowed_tools=["csv_lookup", "calculator", "current_date", "weather_lookup"],
    )
    selected, decisions = select_tools_with_rationale(req, inv, brief=ship_spares_brief)
    assert selected == ["csv_lookup"]
    dec_by_name = {d.tool_name: d for d in decisions}
    assert dec_by_name["csv_lookup"].attached is True
    assert dec_by_name["calculator"].attached is False
    assert any("uncorroborated_intake_allowed_tools:'calculator'" in s for s in dec_by_name["calculator"].evidence_signals)
    assert dec_by_name["current_date"].attached is False
    assert dec_by_name["weather_lookup"].attached is False


def test_run_status_separated_from_quality_status(tmp_path: Path) -> None:
    from forgeai.reporting.report import build_final_report
    from forgeai.schemas.evals import EvalValidationReport
    from forgeai.schemas.judge import CaseScorecard, IterationScorecard

    req = RequirementsArtifact(brief_summary="HR assistant")
    grounding = GroundabilityReport(overall_groundable=True, summary="Supported")
    defn = AgentDefinition(name="HR Bot", system_prompt="Cite chunks and refuse unsupported topics.")
    eval_val = EvalValidationReport(total_cases=22, valid_cases=22, rejected_cases=0, source_coverage_count=2, passed=True)
    failed_case = CaseScorecard(
        iteration=0,
        case_id="eval_001",
        category="answerable_single_source",
        question="Q?",
        generated_answer="A",
        contract_passed=True,
        citation_validity_score=1.0,
        grounding_score=0.5,
        correctness_score=0.5,
        refusal_score=1.0,
        tool_use_score=1.0,
        overall_score=0.65,
        passed=False,
        failure_category="prompt_defect",
        rationale="Incomplete fact.",
    )
    passed_case = failed_case.model_copy(update={"case_id": "eval_002", "overall_score": 1.0, "passed": True, "failure_category": None})
    card_partial = IterationScorecard(iteration=0, total_cases=2, passed_cases=1, mean_score=0.825, cases=[passed_case, failed_case])
    card_all_pass = IterationScorecard(iteration=0, total_cases=1, passed_cases=1, mean_score=1.0, cases=[passed_case])

    rep_review = build_final_report(
        run_id="r1",
        requirements=req,
        grounding=grounding,
        definition=defn,
        eval_validation=eval_val,
        scorecards=[card_partial],
        changes=[],
        budget_used={},
        budget_exhausted=False,
        stop_reason="no_actionable_patches",
        artifact_links={},
        accepted_scorecard=card_partial,
        run_status="completed",
        output_dir=tmp_path / "r1",
    )
    assert rep_review.run_status == "completed"
    assert rep_review.quality_status == "needs_review"
    md_review = (tmp_path / "r1" / "final_report.md").read_text(encoding="utf-8")
    assert "`COMPLETED`" in md_review
    assert "`NEEDS_REVIEW`" in md_review

    rep_pass = build_final_report(
        run_id="r2",
        requirements=req,
        grounding=grounding,
        definition=defn,
        eval_validation=eval_val,
        scorecards=[card_all_pass],
        changes=[],
        budget_used={},
        budget_exhausted=False,
        stop_reason="all_cases_passed",
        artifact_links={},
        accepted_scorecard=card_all_pass,
        run_status="completed",
        output_dir=tmp_path / "r2",
    )
    assert rep_pass.run_status == "completed"
    assert rep_pass.quality_status == "passed"


def test_gemini_ordered_three_key_failover(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import httpx

    from forgeai.llm import GeminiProvider, create_provider

    seen_keys: list[str] = []
    sleeps: list[float] = []

    class FakeResp:
        def __init__(self, code: int, body: dict[str, object]) -> None:
            self.status_code = code
            self._body = body
            self.text = json.dumps(body)

        def json(self) -> dict[str, object]:
            return self._body

    class FakeClient:
        def __init__(self, timeout: float = 60.0) -> None:
            pass

        def __enter__(self) -> FakeClient:
            return self

        def __exit__(self, *args: object) -> None:
            pass

        def post(self, url: str, json: object = None, headers: dict[str, str] | None = None) -> FakeResp:
            key = (headers or {}).get("x-goog-api-key", "")
            seen_keys.append(key)
            if key == "key_primary":
                return FakeResp(429, {"error": {"code": 429, "message": "free_tier_requests limit exceeded"}})
            if key == "key_backup":
                return FakeResp(503, {"error": {"code": 503}})
            return FakeResp(200, {"candidates": [{"content": {"parts": [{"text": "OK_FROM_BACKUP2"}]}}]})

    monkeypatch.setattr(httpx, "Client", FakeClient)
    monkeypatch.setattr("forgeai.llm.time.sleep", lambda s: sleeps.append(s))

    prov = GeminiProvider(
        api_key="key_primary",
        backup_api_key="key_backup",
        backup_api_key_2="key_backup2",
    )
    resp = prov.generate("Ping")
    assert resp.text == "OK_FROM_BACKUP2"
    assert seen_keys == ["key_primary", "key_backup", "key_backup2"]
    assert sleeps == []

    # Second call skips cooled-down key_primary and key_backup directly to key_backup2
    seen_keys.clear()
    resp2 = prov.generate("Ping 2")
    assert resp2.text == "OK_FROM_BACKUP2"
    assert seen_keys[0] == "key_backup2"

    # Verify load_config + create_provider wires GEMINI_API_KEY -> BACKUP -> BACKUP2 in order
    monkeypatch.setenv("GEMINI_API_KEY", "env_k1")
    monkeypatch.setenv("GEMINI_API_KEY_BACKUP", "env_k2")
    monkeypatch.setenv("GEMINI_API_KEY_BACKUP2", "env_k3")
    cfg_file = tmp_path / "gcfg.yaml"
    cfg_file.write_text("provider: gemini\n", encoding="utf-8")
    loaded = load_config(config_path=cfg_file)
    wired = create_provider(loaded)
    assert isinstance(wired, GeminiProvider)
    assert wired.api_keys == ["env_k1", "env_k2", "env_k3"]


def test_prompt_resources_match_workspace_prompts() -> None:
    assert (
        Path("prompts/eval_generator.md").read_text(encoding="utf-8")
        == Path("forgeai/resources/prompts/eval_generator.md").read_text(encoding="utf-8")
    )


def test_streamlit_ui_renders_and_runs_dry_build(tmp_path: Path) -> None:
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    ui_path = Path(__file__).resolve().parents[2] / "forgeai" / "ui.py"
    at = AppTest.from_file(str(ui_path), default_timeout=30)
    at.run()
    assert not at.exception
    assert any("ForgeAI" in t.value for t in at.title)
    assert len(at.tabs) == 3
    assert len(at.markdown) >= 1  # Committed demo report renders cleanly in Demos tab

    # Verify Dry Run defaults to False, then run dry-run build against an isolated corpus
    dry_checkbox = [c for c in at.checkbox if "Dry Run" in c.label][0]
    assert dry_checkbox.value is False
    dry_checkbox.set_value(True)

    # Set brief, documents dir, and isolated tmp output dir
    at.text_area[0].set_value("Answer HR policy questions cleanly.")
    docs = tmp_path / "ui_docs"
    docs.mkdir()
    (docs / "policy.md").write_text("# Leave\nShore staff receive 24 days annual leave.", encoding="utf-8")
    at.text_input[0].set_value(str(docs))
    at.text_input[1].set_value(str(tmp_path / "ui_out"))
    at.button[0].click().run()

    assert not at.exception
    assert any("INCOMPLETE" in w.value and "NOT_EVALUATED" in w.value for w in at.warning)
    assert (tmp_path / "ui_out" / "agent_definition.yaml").is_file()


def test_streamlit_deployment_helpers_and_entrypoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("streamlit")
    import os
    from types import SimpleNamespace

    from streamlit.testing.v1 import AppTest

    from forgeai.ui import _save_uploaded_files, _sync_streamlit_secrets

    # 1. Secret sync populates missing keys without clobbering existing ones
    monkeypatch.setenv("GEMINI_API_KEY", "already-set")
    monkeypatch.delenv("GEMINI_API_KEY_BACKUP", raising=False)
    fake_st = SimpleNamespace(
        secrets={
            "GEMINI_API_KEY": "should-not-overwrite",
            "GEMINI_API_KEY_BACKUP": "from-secrets",
            "NESTED": {"ignored": "dict"},
        }
    )
    _sync_streamlit_secrets(fake_st)

    assert os.environ["GEMINI_API_KEY"] == "already-set"
    assert os.environ["GEMINI_API_KEY_BACKUP"] == "from-secrets"

    # 2. Uploaded files sanitize path traversal and replace stale files
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()
    (upload_dir / "stale.txt").write_text("old", encoding="utf-8")

    class _FakeUpload:
        def __init__(self, name: str, data: bytes) -> None:
            self.name = name
            self._data = data

        def getvalue(self) -> bytes:
            return self._data

    saved_dir = _save_uploaded_files(
        [_FakeUpload("../../policy.md", b"# Policy\nLeave is 20 days.")],
        upload_dir,
    )
    assert not (saved_dir / "stale.txt").exists()
    assert (saved_dir / "policy.md").read_text(encoding="utf-8") == "# Policy\nLeave is 20 days."

    # 3. Root streamlit_app.py renders cleanly without exceptions
    entry_path = Path(__file__).resolve().parents[2] / "streamlit_app.py"
    at = AppTest.from_file(str(entry_path), default_timeout=30)
    at.run()
    assert not at.exception
    assert any("ForgeAI" in t.value for t in at.title)


def test_pipeline_live_log_callback_and_ui_logs_section(tmp_path: Path) -> None:
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    from forgeai.config import load_config
    from forgeai.logging_utils import RunLogger
    from forgeai.pipeline import run_factory_build

    # 1. RunLogger callback receives events and never crashes pipeline if callback errors
    def _boom(_rec: dict[str, object]) -> None:
        raise RuntimeError("listener broken")

    failing_logger = RunLogger("test_run", tmp_path / "boom.jsonl", on_event=_boom)
    failing_logger.log("phase0", "run_started", payload={"ok": True})
    assert (tmp_path / "boom.jsonl").is_file()

    # 2. run_factory_build streams events via event_callback
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "policy.md").write_text("# Policy\nMFA requires FIDO2 keys.", encoding="utf-8")
    streamed: list[dict[str, object]] = []
    cfg = load_config()
    cfg.provider = "mock"
    run_factory_build(
        brief_text="Answer MFA questions.",
        documents_dir=docs,
        output_dir=tmp_path / "out_stream",
        config=cfg,
        dry_run=True,
        run_id=".",
        event_callback=streamed.append,
    )
    events_seen = [str(ev.get("event")) for ev in streamed]
    assert "run_started" in events_seen
    assert "indexing_started" in events_seen
    assert "corpus_indexed" in events_seen

    # 3. UI renders Pipeline Logs & Status section and populates logs after run
    ui_path = Path(__file__).resolve().parents[2] / "forgeai" / "ui.py"
    at = AppTest.from_file(str(ui_path), default_timeout=30)
    at.run()
    assert not at.exception
    assert any("Pipeline Logs & Status" in sh.value for sh in at.subheader)

    dry_checkbox = [c for c in at.checkbox if "Dry Run" in c.label][0]
    dry_checkbox.set_value(True)
    at.text_area[0].set_value("Answer MFA questions cleanly.")
    at.text_input[0].set_value(str(docs))
    at.text_input[1].set_value(str(tmp_path / "ui_logs_out"))
    at.button[0].click().run()

    assert not at.exception
    assert (tmp_path / "ui_logs_out" / "logs" / "events.jsonl").is_file()
    assert any("run_started" in c.value and "PHASE1" in c.value for c in at.code)
    assert any("#ff5f56" in m.value and "PHASE1" in m.value for m in at.markdown)

    # 4. Mac terminal HTML escapes payloads safely
    from forgeai.ui import _render_mac_terminal

    term_html = _render_mac_terminal(
        [{"timestamp": "2026-11-30T01:00:00Z", "stage": "phase2", "event": "stage_failed", "payload": {"msg": "<script>alert(1)</script>"}}],
        status_label="LIVE",
        is_live=True,
    )
    assert "<script>" not in term_html
    assert "&lt;script&gt;" in term_html
    assert "● LIVE" in term_html



