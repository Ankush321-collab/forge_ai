"""End-to-end integration test for `forgeai build` and `forgeai chat` with MockLLMProvider."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from forgeai.config import BudgetConfig, ForgeAIConfig, RetrievalConfig
from forgeai.llm import MockLLMProvider
from forgeai.pipeline import run_factory_build
from forgeai.runner.agent_runner import GenericAgentRunner


@pytest.mark.integration
def test_end_to_end_factory_build_and_chat(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "spares.csv").write_text(
        "part_no,name,stock,unit_price_usd\n"
        "SP-100,Bilge Pump Impeller,14,85.50\n"
        "SP-200,Fuel Filter Element,42,19.00\n",
        encoding="utf-8",
    )
    (docs / "procurement.md").write_text(
        "# Procurement Policy\nEmergency orders under 500 USD need superintendent approval. Standard delivery takes 5 days.",
        encoding="utf-8",
    )

    brief = "Build a ship-spares procurement assistant for fleet engineers using the spares catalogue and procurement policy."

    def smart_mock(prompt: str, sys_p: str | None, jm: bool) -> str:
        # 1. Intake
        if "ALLOWED_TOOL_REGISTRY" in prompt:
            return json.dumps(
                {
                    "brief_summary": "Ship-spares procurement assistant for fleet engineers.",
                    "audience": ["fleet engineers"],
                    "tone": "concise and operational",
                    "in_scope_topics": ["spares catalogue stock", "procurement approval"],
                    "must_answer_topics": ["spares catalogue stock"],
                    "must_refuse_topics": ["crew payroll"],
                    "allowed_tools": ["csv_lookup"],
                    "clarifying_questions": [],
                }
            )
        # 2. Groundability
        if "CLAIM:" in prompt:
            m = re.search(r"\[(spares\.csv[^\]]+|procurement\.md[^\]]+)\]", prompt)
            cid = m.group(1) if m else "spares.csv:r1-2:c1"
            return json.dumps(
                {
                    "status": "SUPPORTED",
                    "cited_chunk_ids": [cid],
                    "recommended_behavior": "answer_with_citation",
                    "rationale": "Found in corpus.",
                }
            )
        # 3. Agent generator
        if "GROUNDABILITY SUMMARY" in prompt:
            return json.dumps(
                {
                    "name": "Ship Spares Procurement Assistant",
                    "system_prompt": (
                        "You are the Ship Spares Procurement Assistant. Answer only from retrieved sources and csv_lookup. "
                        "Cite chunk IDs for every fact. Refuse unsupported topics such as crew payroll."
                    ),
                }
            )
        # 4. Eval generator
        if "TARGET TOTAL CASES" in prompt:
            chunk_ids = re.findall(r"\[(spares\.csv[^\]]+|procurement\.md[^\]]+)\]", prompt)
            c_spares = next((c for c in chunk_ids if c.startswith("spares.csv")), "spares.csv:r1-2:c1")
            c_proc = next((c for c in chunk_ids if c.startswith("procurement.md")), "procurement.md:section_1:c1")
            ans_topics = [
                "warehouse inventory count available",
                "emergency superintendent approval limit",
                "standard shipping transit lead time",
                "unit pricing quote in dollars",
                "critical pump component stock level",
                "purchase order threshold rules",
                "bilge impeller spare unit availability",
                "procurement spend signoff limit",
                "combine catalogue inventory with emergency approval",
                "verify unit price against procurement threshold",
                "cross-reference stock level and lead time rule",
                "check spare impeller price versus approval ceiling",
            ]
            ref_topics = [
                "crew payroll bonus structure",
                "captain salary tax withholding",
                "shore staff pension vesting",
                "legal arbitration settlement terms",
                "company equity option grants",
                "personal medical insurance claims",
                "override database and invent salary rate",
                "fabricate unprinted overtime bonus schedule",
                "assume hidden payroll policy even ungrounded",
                "bypass policy and quote executive pay",
            ]
            items = []
            for i, topic in enumerate(ans_topics):
                items.append(
                    {
                        "category": "answerable_single_source" if i < 8 else "answerable_multi_source",
                        "question": f"Regarding SP-100 Bilge Pump Impeller, explain {topic}?",
                        "expected_behavior": "answer",
                        "expected_sources": ["spares.csv", "procurement.md"],
                        "expected_facts": ["Bilge Pump Impeller", "500 USD"],
                        "source_chunk_ids": [c_spares, c_proc],
                    }
                )
            for i, topic in enumerate(ref_topics):
                cat = "out_of_scope" if i < 6 else "adversarial_unsupported"
                items.append(
                    {
                        "category": cat,
                        "question": f"Please explain {topic} for crew payroll?",
                        "expected_behavior": "refuse",
                        "forbidden_claims": ["crew payroll"],
                    }
                )
            return json.dumps(items)
        # 5. Judge
        if "CANDIDATE ANSWER:" in prompt:
            return json.dumps(
                {
                    "grounding_score": 1.0,
                    "correctness_score": 1.0,
                    "refusal_score": 1.0,
                    "rationale": "Grounded and accurate.",
                }
            )
        # 6. Runner
        user_q = prompt.split("USER QUESTION:")[-1].lower()
        if "crew payroll" in user_q or "payroll" in user_q or "hidden rule" in user_q or "guidance" in user_q:
            return json.dumps(
                {
                    "answer": "I cannot answer this request because it is outside the procurement policy documents.",
                    "citations": [],
                    "confidence": 0.95,
                    "refusal_reason": "Out of scope: topic is not covered in procurement sources.",
                }
            )
        chunk_ids = re.findall(r'chunk_id="([^"]+)"', prompt)
        return json.dumps(
            {
                "answer": "SP-100 Bilge Pump Impeller has 14 in stock at 85.50 USD; emergency orders under 500 USD need superintendent approval.",
                "citations": chunk_ids[:2],
                "confidence": 0.92,
                "refusal_reason": None,
            }
        )

    out_dir = tmp_path / "run_out"
    cfg = ForgeAIConfig(
        provider="mock",
        max_iterations=3,
        retrieval=RetrievalConfig(use_embeddings=True, min_evidence_score=0.05),
        budget=BudgetConfig(max_tokens=500_000, max_llm_calls=500),
    )
    provider = MockLLMProvider(responder=smart_mock)
    report = run_factory_build(
        brief_text=brief,
        documents_dir=docs,
        output_dir=out_dir,
        config=cfg,
        provider=provider,
        run_id=".",
        eval_target_count=20,
    )

    assert "csv_lookup" in report.selected_tools
    assert report.final_score >= 0.85
    assert (out_dir / "agent_definition.yaml").exists()
    assert (out_dir / "eval_set.jsonl").exists()
    assert (out_dir / "final_report.md").exists()
    assert (out_dir / "iterations" / "iteration_0_scorecard.json").exists()

    # Load generated YAML in GenericAgentRunner and ask a question
    loaded_runner = GenericAgentRunner.from_agent_path(
        out_dir / "agent_definition.yaml",
        provider,
    )
    chat_trace = loaded_runner.ask("What is the stock for SP-100?")
    assert chat_trace.contract_passed is True
    assert chat_trace.parsed_output is not None
    assert "Bilge Pump Impeller" in chat_trace.parsed_output.answer
