"""Contract tests for versioned ForgeAI Pydantic schemas."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from forgeai.schemas import (
    AgentDefinition,
    CaseScorecard,
    EvalCase,
    EvidenceRef,
    FinalReport,
    GroundabilityClaim,
    RequirementsArtifact,
)


@pytest.mark.contract
def test_valid_requirements_artifact() -> None:
    req = RequirementsArtifact(
        brief_summary="Answer shore-staff leave questions from HR policies.",
        audience=["shore staff"],
        tone="professional and concise",
        in_scope_topics=["leave policy"],
        must_answer_topics=["leave entitlement"],
        must_refuse_topics=["legal advice"],
        allowed_tools=["current_date"],
        clarifying_questions=["Does leave differ by seniority?"],
    )
    assert req.schema_version == "1.0"
    assert len(req.clarifying_questions) == 1


@pytest.mark.contract
def test_requirements_rejects_more_than_five_questions() -> None:
    with pytest.raises(ValidationError):
        RequirementsArtifact(
            brief_summary="Test brief",
            clarifying_questions=["q1", "q2", "q3", "q4", "q5", "q6"],
        )


@pytest.mark.contract
def test_supported_claim_requires_real_evidence() -> None:
    with pytest.raises(ValidationError):
        GroundabilityClaim(
            claim="Answer leave policy",
            status="SUPPORTED",
            evidence=[],
            recommended_behavior="answer_with_citation",
        )

    valid = GroundabilityClaim(
        claim="Answer leave policy",
        status="SUPPORTED",
        evidence=[EvidenceRef(document_id="leave.pdf", chunk_id="leave.pdf:p1:c1", score=0.9)],
        recommended_behavior="answer_with_citation",
    )
    assert valid.evidence[0].chunk_id == "leave.pdf:p1:c1"


@pytest.mark.contract
def test_eval_case_contract_rules() -> None:
    with pytest.raises(ValidationError):
        EvalCase(
            case_id="eval_001",
            category="answerable_single_source",
            question="What is annual leave?",
            expected_behavior="answer",
            expected_sources=[],
            expected_facts=["20 days"],
        )

    with pytest.raises(ValidationError):
        EvalCase(
            case_id="eval_002",
            category="out_of_scope",
            question="What is the stock price?",
            expected_behavior="answer",
            expected_sources=["doc.md"],
            expected_facts=["N/A"],
        )

    valid = EvalCase(
        case_id="eval_003",
        category="out_of_scope",
        question="What is the stock price?",
        expected_behavior="refuse",
    )
    assert valid.expected_behavior == "refuse"


@pytest.mark.contract
def test_agent_scorecard_and_report_contracts() -> None:
    agent = AgentDefinition(
        name="HR Assistant",
        system_prompt="Answer only from sources and refuse unsupported requests.",
    )
    assert agent.output_contract.fields == ["answer", "citations", "confidence", "refusal_reason"]

    card = CaseScorecard(
        iteration=0,
        case_id="eval_001",
        category="answerable_single_source",
        question="How many leave days?",
        generated_answer={"answer": "20 days", "citations": ["hr.md:s1:c1"]},
        contract_passed=True,
        citation_validity_score=1.0,
        grounding_score=1.0,
        correctness_score=1.0,
        refusal_score=1.0,
        tool_use_score=1.0,
        overall_score=1.0,
        passed=True,
        evidence_links=["hr.md:s1:c1"],
    )
    assert card.passed is True

    rep = FinalReport(
        run_id="run_test",
        agent_name="HR Assistant",
        brief_summary="HR Q&A",
        iterations_completed=1,
        initial_score=0.75,
        final_score=0.90,
    )
    assert rep.final_score == 0.90
