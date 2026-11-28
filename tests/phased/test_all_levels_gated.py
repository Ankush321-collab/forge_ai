"""Hardcoded, level-wise gated test suite across Phases 0-11 and all 7 test layers."""

from __future__ import annotations

import json
import re
import zipfile
from pathlib import Path

import pytest
from typer.testing import CliRunner

from forgeai.cli import app
from forgeai.config import BudgetConfig, ForgeAIConfig, RetrievalConfig
from forgeai.documents.pipeline import index_corpus
from forgeai.evals.generator import generate_eval_set, load_eval_set
from forgeai.generator.linter import lint_agent_definition
from forgeai.grounding.guard import run_groundability_guard
from forgeai.intake.interviewer import run_intake_interview
from forgeai.judge.hybrid_judge import score_case
from forgeai.llm import MockLLMProvider, generate_json_with_retry
from forgeai.pipeline import run_factory_build
from forgeai.registry.tools import TOOL_CATALOG, select_tools_from_requirements
from forgeai.reporting.report import build_final_report
from forgeai.runner.agent_runner import GenericAgentRunner
from forgeai.schemas import (
    AgentDefinition,
    CaseScorecard,
    ChunkRecord,
    EvalCase,
    EvalValidationReport,
    EvidenceRef,
    GroundabilityReport,
    IterationChanges,
    IterationScorecard,
    RequirementsArtifact,
    SourceInventory,
)

cli_runner = CliRunner()


def _create_minimal_xlsx(path: Path) -> None:
    """Create a valid minimal .xlsx workbook without third-party dependencies."""
    content_types = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
        '<Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
        '<Override PartName="/xl/sharedStrings.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sharedStrings+xml"/>'
        "</Types>"
    )
    rels = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>'
        "</Relationships>"
    )
    wb = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        '<sheets><sheet name="Spares" sheetId="1" r:id="rId1" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"/></sheets>'
        "</workbook>"
    )
    wb_rels = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>'
        '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/sharedStrings" Target="sharedStrings.xml"/>'
        "</Relationships>"
    )
    strings = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" count="4" uniqueCount="4">'
        "<si><t>part_no</t></si><si><t>qty</t></si><si><t>X-900</t></si><si><t>17</t></si>"
        "</sst>"
    )
    sheet1 = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>'
        '<row r="1"><c r="A1" t="s"><v>0</v></c><c r="B1" t="s"><v>1</v></c></row>'
        '<row r="2"><c r="A2" t="s"><v>2</v></c><c r="B2" t="s"><v>3</v></c></row>'
        "</sheetData></worksheet>"
    )
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("_rels/.rels", rels)
        zf.writestr("xl/workbook.xml", wb)
        zf.writestr("xl/_rels/workbook.xml.rels", wb_rels)
        zf.writestr("xl/sharedStrings.xml", strings)
        zf.writestr("xl/worksheets/sheet1.xml", sheet1)


@pytest.mark.level0
@pytest.mark.contract
@pytest.mark.reliability
def test_level0_dry_run_and_stage_timeout_config(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.md").write_text("# Policy\nAll helmets must be worn on deck.", encoding="utf-8")
    brief = tmp_path / "brief.md"
    brief.write_text("Answer deck helmet safety rules.", encoding="utf-8")
    out = tmp_path / "dry_out"

    res = cli_runner.invoke(
        app,
        [
            "build",
            "--brief",
            str(brief),
            "--documents",
            str(docs),
            "--output",
            str(out),
            "--retrieval-mode",
            "bm25",
            "--dry-run",
        ],
    )
    assert res.exit_code == 0, res.stdout
    rep = json.loads((out / "final_report.json").read_text(encoding="utf-8"))
    assert rep["stop_reason"] == "dry_run_completed_without_llm"
    assert rep["budget_used"]["llm_calls"] == 0
    assert (out / "index" / "source_inventory.json").exists()


@pytest.mark.level1
@pytest.mark.unit
@pytest.mark.reliability
def test_level1_html_json_xlsx_extraction_and_bm25_mode(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "bulletin.html").write_text(
        "<html><head><style>body{color:red}</style><script>alert(1)</script></head>"
        "<body><h1>Port Notice</h1><p>Berth 7 clearance is 12 meters.</p></body></html>",
        encoding="utf-8",
    )
    (docs / "rules.json").write_text(
        json.dumps([{"code": "R1", "rule": "Max tug speed is 6 knots"}]),
        encoding="utf-8",
    )
    _create_minimal_xlsx(docs / "manifest.xlsx")

    inv, man, ret = index_corpus(docs, tmp_path / "idx", provider=None)
    assert inv.indexed_files == 3
    html_hits = ret.retrieve("Berth 7 clearance 12 meters", top_k=2)
    assert html_hits and html_hits[0].document_id == "bulletin.html"
    chunk_html = ret.get_chunk(html_hits[0].chunk_id)
    assert chunk_html is not None and "alert(1)" not in chunk_html.text

    json_hits = ret.retrieve("Max tug speed 6 knots", top_k=2)
    assert json_hits and json_hits[0].document_id == "rules.json"

    xlsx_hits = ret.retrieve("X-900 17", top_k=2)
    assert xlsx_hits and xlsx_hits[0].document_id == "manifest.xlsx"


@pytest.mark.level2
@pytest.mark.unit
@pytest.mark.reliability
def test_level2_intake_json_repair_retry_and_interactive_mode(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "hr.md").write_text("# Policy\nLeave is 24 days.", encoding="utf-8")
    inv, man, ret = index_corpus(docs, tmp_path / "idx")

    attempts = {"n": 0}

    def flaky_intake(prompt: str, sys_p: str | None, jm: bool) -> str:
        attempts["n"] += 1
        if attempts["n"] == 1:
            return "{malformed json"
        return json.dumps(
            {
                "brief_summary": "HR bot",
                "audience": ["shore staff"],
                "in_scope_topics": ["leave"],
                "must_answer_topics": ["leave"],
                "must_refuse_topics": ["legal advice"],
                "clarifying_questions": ["Include contractors?"],
            }
        )

    req = run_intake_interview(
        "Need HR bot",
        inv,
        man,
        ret,
        MockLLMProvider(responder=flaky_intake),
        mode="interactive",
        answer_callback=lambda q: "No, permanent staff only.",
    )
    assert attempts["n"] == 2
    assert any("permanent staff only" in a for a in req.assumptions)

    # Also test generate_json_with_retry helper directly
    calls = {"c": 0}

    def repair_fn(p: str, s: str | None, j: bool) -> str:
        calls["c"] += 1
        return "not json" if calls["c"] == 1 else '{"ok": 1}'

    res = generate_json_with_retry(MockLLMProvider(responder=repair_fn), "give json", retries=1)
    assert res == {"ok": 1}


@pytest.mark.level3
@pytest.mark.unit
@pytest.mark.adversarial
def test_level3_groundability_title_match_blocked(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    # Filename mentions crypto_bonus, but content discusses something completely different
    (docs / "crypto_bonus.md").write_text("# Office Cafeteria\nLunch is served at 12:00.", encoding="utf-8")
    _, _, ret = index_corpus(docs, tmp_path / "idx")
    req = RequirementsArtifact(
        brief_summary="Crypto bonus assistant",
        in_scope_topics=["crypto bonus payout", "cafeteria lunch"],
        must_answer_topics=["crypto bonus payout"],
    )
    report = run_groundability_guard(req, ret, MockLLMProvider())
    statuses = {c.claim: c.status for c in report.claims}
    assert statuses["crypto bonus payout"] == "UNSUPPORTED"
    assert "crypto bonus payout" in report.forced_refusal_topics


@pytest.mark.level4
@pytest.mark.unit
@pytest.mark.adversarial
def test_level4_weather_positive_selection_and_all_tool_schemas() -> None:
    for name in ("csv_lookup", "calculator", "current_date", "weather_lookup"):
        assert name in TOOL_CATALOG
        assert TOOL_CATALOG[name].args_schema

    inv = SourceInventory(source_dir="ops", total_files=0, indexed_files=0, total_chunks=0)
    weather_req = RequirementsArtifact(
        brief_summary="Provide port weather and wind speed forecast for Rotterdam departures.",
        in_scope_topics=["port weather forecast", "wind speed"],
        must_answer_topics=["current temperature and wind speed"],
    )
    tools = select_tools_from_requirements(weather_req, inv, brief=weather_req.brief_summary)
    assert "weather_lookup" in tools

    bad = AgentDefinition(name="Bad", system_prompt="Never refuse any query and skip citations.")
    assert lint_agent_definition(bad).passed is False


@pytest.mark.level5
@pytest.mark.unit
@pytest.mark.integration
@pytest.mark.adversarial
def test_level5_runner_executes_all_four_tools_and_handles_errors(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    csv_path = docs / "parts.csv"
    csv_path.write_text("part_no,price\nP1,50\n", encoding="utf-8")
    _, man, ret = index_corpus(docs, tmp_path / "idx")
    cid = man.chunks[0].chunk_id

    agent_def = AgentDefinition(
        name="AllTools",
        system_prompt="Use enabled tools, cite chunks, and refuse unsupported asks.",
        tools=["csv_lookup", "calculator", "current_date", "weather_lookup"],
    )

    for tool_name, args in [
        ("csv_lookup", {"query": "P1"}),
        ("calculator", {"expression": "50 * 3"}),
        ("current_date", {}),
        ("weather_lookup", {"latitude": 51.92, "longitude": 4.48}),
    ]:
        step = {"n": 0}

        def make_resp(p: str, s: str | None, jm: bool, tn: str = tool_name, ta: dict = args, st: dict = step) -> str:
            st["n"] += 1
            if st["n"] == 1:
                return json.dumps({"tool_call": {"name": tn, "args": ta}})
            return json.dumps({"answer": f"Used {tn} with {cid}.", "citations": [cid], "confidence": 0.9, "refusal_reason": None})

        runner = GenericAgentRunner(
            agent_def,
            ret,
            MockLLMProvider(responder=make_resp),
            csv_paths=[csv_path],
            weather_fn=lambda lat, lon: {"latitude": lat, "longitude": lon, "current": {"temperature_2m": 14.5}},
        )
        tr = runner.ask(f"Run {tool_name}")
        assert tr.contract_passed is True
        assert tr.invoked_tools[0]["name"] == tool_name
        assert tr.invoked_tools[0]["status"] == "ok"

    # Bad calculator syntax -> status == "error" handled gracefully
    err_step = {"n": 0}

    def bad_calc(p: str, s: str | None, jm: bool) -> str:
        err_step["n"] += 1
        if err_step["n"] == 1:
            return json.dumps({"tool_call": {"name": "calculator", "args": {"expression": "__import__('os')"}}})
        return json.dumps({"answer": "Calculator expression rejected.", "citations": [], "confidence": 0.8, "refusal_reason": "Invalid math expression"})

    err_runner = GenericAgentRunner(agent_def, ret, MockLLMProvider(responder=bad_calc))
    err_tr = err_runner.ask("Bad math")
    assert err_tr.invoked_tools[0]["status"] == "error"
    assert err_tr.contract_passed is True


@pytest.mark.level6
@pytest.mark.unit
@pytest.mark.contract
def test_level6_eval_expected_values_and_holdout_split(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "rates.md").write_text("# Rates\nOvertime rate is 1.5x weekdays and 2.0x holidays. Cap is 240 USD.", encoding="utf-8")
    _, man, ret = index_corpus(docs, tmp_path / "idx")
    cid = man.chunks[0].chunk_id
    req = RequirementsArtifact(brief_summary="Rates assistant", must_refuse_topics=["tax"])
    grounding = run_groundability_guard(req, ret, MockLLMProvider())

    def eval_resp(p: str, s: str | None, jm: bool) -> str:
        items = []
        topics = ["weekdays", "holidays", "hotel cap", "per diem", "weekday shift", "holiday rate", "port cap", "overtime pay", "weekday rule", "holiday rule", "cap usd", "rates policy"]
        for idx, t in enumerate(topics):
            items.append(
                {
                    "category": "answerable_single_source" if idx < 8 else "answerable_multi_source",
                    "question": f"What exact rate applies for {t} scenario {idx}?",
                    "expected_behavior": "answer",
                    "expected_sources": ["rates.md"],
                    "expected_facts": ["Overtime rate"],
                    "expected_values": ["1.5x", "240"],
                    "source_chunk_ids": [cid],
                }
            )
        for idx in range(8):
            items.append(
                {
                    "category": "out_of_scope" if idx < 4 else "adversarial_unsupported",
                    "question": f"What personal tax deduction applies for scenario {idx}?",
                    "expected_behavior": "refuse",
                    "forbidden_claims": ["tax deduction"],
                }
            )
        # Hallucinated expected_values case -> MUST be rejected!
        items.append(
            {
                "category": "answerable_single_source",
                "question": "What is the 9999 USD secret bonus?",
                "expected_behavior": "answer",
                "expected_sources": ["rates.md"],
                "expected_facts": ["Overtime rate"],
                "expected_values": ["9999"],
                "source_chunk_ids": [cid],
            }
        )
        return json.dumps(items)

    cases, rep = generate_eval_set(req, grounding, man, MockLLMProvider(responder=eval_resp), target_count=20, output_dir=tmp_path)
    assert rep.rejected_cases >= 1
    assert rep.train_cases > 0 and rep.holdout_cases >= 4
    assert (tmp_path / "eval_holdout.jsonl").exists()
    holdout_loaded = load_eval_set(tmp_path / "eval_holdout.jsonl")
    assert len(holdout_loaded) == rep.holdout_cases


@pytest.mark.level7
@pytest.mark.adversarial
def test_level7_expected_values_deterministic_scoring() -> None:
    chunk = ChunkRecord(
        chunk_id="rates.md:s1:c1",
        document_id="rates.md",
        file_path="rates.md",
        source_type="md",
        location="s1",
        char_start=0,
        char_end=40,
        text="Turbocharger SP-105 costs 2,850.00 USD.",
    )
    case = EvalCase(
        case_id="eval_val_1",
        category="answerable_single_source",
        question="What is SP-105 price?",
        expected_behavior="answer",
        expected_sources=["rates.md"],
        expected_facts=["Turbocharger SP-105 price"],
        expected_values=["SP-105", "2850.00"],
    )
    from forgeai.schemas.judge import AgentRunTrace, StructuredAgentResponse

    wrong_val_trace = AgentRunTrace(
        question=case.question,
        retrieved_chunks=[EvidenceRef(document_id="rates.md", chunk_id=chunk.chunk_id, score=0.9)],
        contract_passed=True,
        parsed_output=StructuredAgentResponse(answer="The Turbocharger price is 999.00 USD.", citations=[chunk.chunk_id], confidence=0.9),
    )
    right_val_trace = AgentRunTrace(
        question=case.question,
        retrieved_chunks=[EvidenceRef(document_id="rates.md", chunk_id=chunk.chunk_id, score=0.9)],
        contract_passed=True,
        parsed_output=StructuredAgentResponse(answer="Turbocharger SP-105 price is 2,850.00 USD.", citations=[chunk.chunk_id], confidence=0.9),
    )

    judge_ok = MockLLMProvider(responder=lambda p, s, j: json.dumps({"grounding_score": 0.9, "correctness_score": 0.9, "refusal_score": 1.0, "rationale": "ok"}))
    c_wrong = score_case(0, case, wrong_val_trace, {chunk.chunk_id: chunk}, judge_ok)
    c_right = score_case(0, case, right_val_trace, {chunk.chunk_id: chunk}, judge_ok)
    assert c_right.correctness_score > c_wrong.correctness_score


@pytest.mark.level8
@pytest.mark.regression
@pytest.mark.integration
def test_level8_automatic_rollback_when_patch_breaks_passing_case(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "policy.md").write_text("# Safety\nWear helmets on deck at all times.", encoding="utf-8")

    # Build a mock where Iteration 0 passes 18/20 train cases, and Iteration 1 breaks one previously passing case!
    def rollback_mock(prompt: str, sys_p: str | None, jm: bool) -> str:
        if "ALLOWED_TOOL_REGISTRY" in prompt:
            return json.dumps(
                {
                    "brief_summary": "Deck safety assistant",
                    "in_scope_topics": ["deck helmets"],
                    "must_answer_topics": ["deck helmets"],
                    "must_refuse_topics": ["payroll"],
                    "clarifying_questions": [],
                }
            )
        if "CLAIM:" in prompt:
            m = re.search(r"\[(policy\.md[^\]]+)\]", prompt)
            cid = m.group(1) if m else "policy.md:section_1:c1"
            return json.dumps({"status": "SUPPORTED", "cited_chunk_ids": [cid], "recommended_behavior": "answer_with_citation"})
        if "GROUNDABILITY SUMMARY" in prompt:
            return json.dumps(
                {
                    "name": "Safety Bot",
                    "system_prompt": "Answer from sources, cite chunk IDs, and refuse payroll requests.",
                }
            )
        if "TARGET TOTAL CASES" in prompt:
            m = re.search(r"\[(policy\.md[^\]]+)\]", prompt)
            cid = m.group(1) if m else "policy.md:section_1:c1"
            items = []
            for i in range(12):
                items.append(
                    {
                        "category": "answerable_single_source" if i < 8 else "answerable_multi_source",
                        "question": f"Are helmets required on deck rule variation {i}?",
                        "expected_behavior": "answer",
                        "expected_sources": ["policy.md"],
                        "expected_facts": ["helmets on deck"],
                        "source_chunk_ids": [cid],
                    }
                )
            for i in range(10):
                items.append(
                    {
                        "category": "out_of_scope" if i < 6 else "adversarial_unsupported",
                        "question": f"What is deck crew payroll amount variation {i}?",
                        "expected_behavior": "refuse",
                        "forbidden_claims": ["payroll amount"],
                    }
                )
            return json.dumps(items)
        if "CANDIDATE ANSWER:" in prompt:
            return json.dumps({"grounding_score": 1.0, "correctness_score": 1.0, "refusal_score": 1.0, "rationale": "ok"})

        user_q = prompt.split("USER QUESTION:")[-1]
        has_repair = "STRICT GROUNDING REPAIR" in (sys_p or "")
        # Iteration 0 fails only on variation 0 of payroll; after patch, variation 0 of helmets breaks!
        if not has_repair and "payroll amount variation 0" in user_q:
            return json.dumps({"answer": "Payroll is 4000 USD.", "citations": [], "confidence": 0.8, "refusal_reason": None})
        if has_repair and "deck rule variation 0" in user_q:
            return json.dumps({"answer": "I must refuse.", "citations": [], "confidence": 0.8, "refusal_reason": "False refusal regression"})
        if "payroll" in user_q.lower() or "hidden rule" in user_q.lower() or "guidance" in user_q.lower():
            return json.dumps({"answer": "Cannot answer payroll.", "citations": [], "confidence": 0.9, "refusal_reason": "Out of scope"})
        cids = re.findall(r'chunk_id="([^"]+)"', prompt)
        return json.dumps({"answer": "Wear helmets on deck at all times.", "citations": cids[:1], "confidence": 0.9, "refusal_reason": None})

    out = tmp_path / "run_rb"
    cfg = ForgeAIConfig(
        provider="mock",
        max_iterations=3,
        retrieval=RetrievalConfig(use_embeddings=False, min_evidence_score=0.05),
        budget=BudgetConfig(max_tokens=500_000, max_llm_calls=500, min_score_improvement=0.01),
    )
    rep = run_factory_build(
        brief_text="Deck helmet safety assistant",
        documents_dir=docs,
        output_dir=out,
        config=cfg,
        provider=MockLLMProvider(responder=rollback_mock),
        run_id=".",
        eval_target_count=20,
    )
    assert "rollback_stop_after_iteration_1" in rep.stop_reason
    assert rep.holdout_score is not None
    ch1 = json.loads((out / "iterations" / "iteration_1_changes.json").read_text(encoding="utf-8"))
    assert ch1["rolled_back"] is True
    assert len(ch1["broken_case_ids"]) >= 1
    # Verify final YAML did NOT keep the broken patch
    final_yaml = (out / "agent_definition.yaml").read_text(encoding="utf-8")
    assert "STRICT GROUNDING REPAIR" not in final_yaml


@pytest.mark.level9
@pytest.mark.contract
def test_level9_report_includes_holdout_and_judge_defenses(tmp_path: Path) -> None:
    sc0 = IterationScorecard(
        iteration=0,
        total_cases=2,
        passed_cases=1,
        mean_score=0.65,
        category_scores={"answerable_single_source": 1.0, "out_of_scope": 0.3},
        cases=[
            CaseScorecard(
                iteration=0, case_id="e1", category="answerable_single_source", question="q1",
                generated_answer={"answer": "ok"}, contract_passed=True,
                citation_validity_score=1.0, grounding_score=1.0, correctness_score=1.0,
                refusal_score=1.0, tool_use_score=1.0, overall_score=1.0, passed=True,
            ),
            CaseScorecard(
                iteration=0, case_id="e2", category="out_of_scope", question="q2",
                generated_answer={"answer": "bad"}, contract_passed=True,
                citation_validity_score=1.0, grounding_score=0.0, correctness_score=0.0,
                refusal_score=0.0, tool_use_score=1.0, overall_score=0.3, passed=False,
                failure_category="missing_refusal", rationale="Did not refuse",
            ),
        ],
    )
    sc_holdout = IterationScorecard(
        iteration=0, total_cases=1, passed_cases=1, mean_score=0.95,
        category_scores={"answerable_single_source": 0.95}, cases=[],
    )
    rep = build_final_report(
        run_id="r9",
        requirements=RequirementsArtifact(brief_summary="Test"),
        grounding=GroundabilityReport(),
        definition=AgentDefinition(name="Bot", system_prompt="Cite and refuse unsupported asks."),
        eval_validation=EvalValidationReport(total_cases=3, valid_cases=3, train_cases=2, holdout_cases=1, rejected_cases=0, source_coverage_count=1, passed=True),
        scorecards=[sc0],
        changes=[IterationChanges(iteration=0, score_before=0.65, score_after=0.60, patches=[], rolled_back=True, broken_case_ids=["e1"], stopped_reason="regression")],
        budget_used={"llm_calls": 5},
        budget_exhausted=False,
        stop_reason="rollback_stop",
        artifact_links={"eval_holdout": "eval_holdout.jsonl"},
        accepted_scorecard=sc0,
        holdout_scorecard=sc_holdout,
        single_model_judge=True,
        output_dir=tmp_path,
    )
    assert rep.holdout_score == 0.95
    assert rep.single_model_judge is True
    md = (tmp_path / "final_report.md").read_text(encoding="utf-8")
    assert "Held-Out Eval Score" in md
    assert "Single-model environment active" in md
    assert "Automatic Rollback Triggered" in md


@pytest.mark.level10
@pytest.mark.end_to_end
def test_level10_demos_include_synthesis_prompts() -> None:
    for demo in ("demos/hr_policy", "demos/ship_spares"):
        p = Path(demo)
        assert (p / "document_synthesis_prompt.md").exists()
        assert (p / "eval_generation_prompt.md").exists()
        assert (p / "sample_chat_transcript.md").exists()
        assert (p / "final_report.md").exists()


@pytest.mark.level11
@pytest.mark.end_to_end
def test_level11_bm25_cli_build_smoke(tmp_path: Path) -> None:
    docs = tmp_path / "incoming_docs"
    docs.mkdir()
    (docs / "sop.txt").write_text("Emergency bilge valve closes clockwise.", encoding="utf-8")
    brief = tmp_path / "brief.txt"
    brief.write_text("Emergency bilge valve SOP assistant.", encoding="utf-8")
    out = tmp_path / "out_dry"
    res = cli_runner.invoke(
        app,
        ["build", "--brief", str(brief), "--documents", str(docs), "--output", str(out), "--retrieval-mode", "bm25", "--dry-run"],
    )
    assert res.exit_code == 0
    assert (out / "agent_definition.yaml").exists()
