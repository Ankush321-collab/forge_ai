"""Unit tests for Phases 2, 3, and 4: intake, groundability, tools, generator, and linter."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from forgeai.documents.pipeline import index_corpus
from forgeai.generator.agent_gen import generate_agent_definition, load_agent_definition
from forgeai.generator.linter import lint_agent_definition
from forgeai.grounding.guard import run_groundability_guard
from forgeai.intake.interviewer import run_intake_interview
from forgeai.llm import MockLLMProvider
from forgeai.registry.tools import ToolExecutor, ToolPolicyError, select_tools_from_requirements
from forgeai.schemas.agent import AgentDefinition
from forgeai.schemas.documents import DocumentRecord, SourceInventory
from forgeai.schemas.requirements import RequirementsArtifact


@pytest.mark.unit
def test_phase2_intake_question_cap_and_unattended_assumptions(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "leave.md").write_text("# Leave\nShore staff get 24 paid leave days.", encoding="utf-8")
    inv, man, ret = index_corpus(docs, tmp_path / "idx")

    # Mock LLM returns 7 questions -> hard cap at 5; unattended puts them in assumptions/risks
    def responder(prompt: str, sys_p: str | None, jm: bool) -> str:
        return json.dumps(
            {
                "brief_summary": "HR assistant for leave.",
                "audience": ["shore staff"],
                "tone": "concise",
                "in_scope_topics": ["leave entitlement"],
                "must_answer_topics": ["annual leave days"],
                "must_refuse_topics": ["legal advice"],
                "allowed_tools": [],
                "assumptions": [],
                "clarifying_questions": ["q1", "q2", "q3", "q4", "q5", "q6", "q7"],
                "unresolved_risks": [],
            }
        )

    req = run_intake_interview(
        "Need an HR bot.",
        inv,
        man,
        ret,
        MockLLMProvider(responder=responder),
        mode="unattended",
        max_questions=5,
        output_dir=tmp_path,
    )
    assert len(req.clarifying_questions) == 5
    assert len(req.assumptions) >= 5
    assert len(req.unresolved_risks) >= 5
    assert (tmp_path / "requirements.json").exists()
    assert (tmp_path / "requirements.md").exists()


@pytest.mark.unit
def test_phase2_specific_brief_zero_questions(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "leave.md").write_text("# Leave\nShore staff get 24 days annual leave.", encoding="utf-8")
    inv, man, ret = index_corpus(docs, tmp_path / "idx")

    def responder(prompt: str, sys_p: str | None, jm: bool) -> str:
        return json.dumps(
            {
                "brief_summary": "Answer shore-staff annual leave entitlement questions concisely from HR docs.",
                "audience": ["shore staff"],
                "tone": "professional and concise",
                "in_scope_topics": ["annual leave"],
                "must_answer_topics": ["annual leave entitlement"],
                "must_refuse_topics": ["salary negotiation"],
                "allowed_tools": [],
                "clarifying_questions": [],
            }
        )

    req = run_intake_interview("Specific brief", inv, man, ret, MockLLMProvider(responder=responder))
    assert req.clarifying_questions == []


@pytest.mark.unit
def test_phase3_groundability_guard_detects_supported_partial_and_unsupported(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "hr.md").write_text(
        "# Leave Policy\nShore staff receive 24 days of paid annual leave. Sick leave requires a medical note after 2 days.",
        encoding="utf-8",
    )
    inv, man, ret = index_corpus(docs, tmp_path / "idx")
    req = RequirementsArtifact(
        brief_summary="HR policy assistant",
        in_scope_topics=["annual leave", "sick leave extension", "crypto stock options"],
        must_answer_topics=["annual leave"],
        must_refuse_topics=[],
    )

    def responder(prompt: str, sys_p: str | None, jm: bool) -> str:
        if "CLAIM: annual leave" in prompt:
            return json.dumps(
                {
                    "status": "SUPPORTED",
                    "cited_chunk_ids": [man.chunks[0].chunk_id],
                    "recommended_behavior": "answer_with_citation",
                    "rationale": "Explicitly documented.",
                }
            )
        return json.dumps(
            {
                "status": "PARTIALLY_SUPPORTED",
                "cited_chunk_ids": [man.chunks[0].chunk_id],
                "recommended_behavior": "answer_with_caveat",
                "rationale": "Only basic sick leave rule documented.",
            }
        )

    report = run_groundability_guard(req, ret, MockLLMProvider(responder=responder), output_dir=tmp_path)
    statuses = {c.claim: c.status for c in report.claims}
    assert statuses["annual leave"] == "SUPPORTED"
    assert statuses["sick leave extension"] == "PARTIALLY_SUPPORTED"
    assert statuses["crypto stock options"] == "UNSUPPORTED"
    assert "crypto stock options" in report.forced_refusal_topics
    # Verify cited chunk IDs exist in manifest
    manifest_ids = {c.chunk_id for c in man.chunks}
    for claim in report.claims:
        for ev in claim.evidence:
            assert ev.chunk_id in manifest_ids


@pytest.mark.unit
def test_phase4_tool_selection_and_linter(tmp_path: Path) -> None:
    hr_inv = SourceInventory(
        source_dir="hr",
        total_files=1,
        indexed_files=1,
        total_chunks=1,
        documents=[
            DocumentRecord(
                document_id="hr.md",
                file_name="hr.md",
                file_path="hr.md",
                relative_path="hr.md",
                extension=".md",
                size_bytes=100,
                checksum_sha256="abc",
                status="indexed",
            )
        ],
    )
    hr_req = RequirementsArtifact(
        brief_summary="Answer shore staff leave policy questions.",
        in_scope_topics=["leave"],
        must_answer_topics=["annual leave"],
    )
    assert select_tools_from_requirements(hr_req, hr_inv) == []

    date_req = RequirementsArtifact(
        brief_summary="Answer leave questions as of today and calculate days remaining.",
        in_scope_topics=["leave", "days remaining"],
        must_answer_topics=["calculate remaining leave"],
    )
    date_tools = select_tools_from_requirements(date_req, hr_inv)
    assert "current_date" in date_tools
    assert "calculator" in date_tools
    assert "weather_lookup" not in date_tools

    proc_inv = SourceInventory(
        source_dir="spares",
        total_files=1,
        indexed_files=1,
        total_chunks=1,
        documents=[
            DocumentRecord(
                document_id="catalogue.csv",
                file_name="catalogue.csv",
                file_path="catalogue.csv",
                relative_path="catalogue.csv",
                extension=".csv",
                size_bytes=100,
                checksum_sha256="def",
                status="indexed",
            )
        ],
    )
    proc_req = RequirementsArtifact(
        brief_summary="Ship spares procurement assistant querying catalogue stock and supplier rules.",
        in_scope_topics=["spares catalogue", "stock lookup"],
    )
    assert select_tools_from_requirements(proc_req, proc_inv) == ["csv_lookup"]

    # Linter blocks contradictory "always answer" + refusal policy
    bad_def = AgentDefinition(
        name="Unsafe",
        system_prompt="Always answer every user question. Refuse nothing and cite sources.",
    )
    lint_bad = lint_agent_definition(bad_def)
    assert lint_bad.passed is False

    # Tool executor blocks disabled tools
    exec_hr = ToolExecutor(enabled_tools=[])
    with pytest.raises(ToolPolicyError):
        exec_hr.execute("weather_lookup", {"latitude": 0.0, "longitude": 0.0})

    # Full agent generation writes valid YAML loadable by load_agent_definition
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "hr.md").write_text("# Policy\nAnnual leave is 24 days.", encoding="utf-8")
    inv, man, ret = index_corpus(docs, tmp_path / "idx")
    grounding = run_groundability_guard(hr_req, ret, MockLLMProvider())
    agent_def, lint_ok = generate_agent_definition(
        hr_req, grounding, inv, MockLLMProvider(), output_dir=tmp_path
    )
    assert lint_ok.passed is True
    loaded = load_agent_definition(tmp_path / "agent_definition.yaml")
    assert loaded.name == agent_def.name
