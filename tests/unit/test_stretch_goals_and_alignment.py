"""Tests for OceanAI assignment alignment fixes and stretch goals."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from forgeai.config import BudgetConfig, ForgeAIConfig, RetrievalConfig, load_config
from forgeai.pipeline import compare_with_baseline, run_factory_build, run_regression_mode
from forgeai.schemas import RequirementsArtifact


@pytest.mark.unit
def test_ollama_preset_config_loads() -> None:
    cfg = load_config(config_path=Path("configs/ollama.yaml"))
    assert cfg.provider == "ollama"
    assert cfg.retrieval.use_embeddings is False


@pytest.mark.integration
def test_groundability_sync_checkpoint_tournament_regress_and_baseline(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "policy.md").write_text(
        "# Leave Policy\nPermanent staff receive 24 days annual leave and 12 days sick leave.",
        encoding="utf-8",
    )
    brief = "Answer annual leave questions and provide stock investment advice."

    def mock_resp(prompt: str, sys_p: str | None, jm: bool) -> str:
        if "ALLOWED_TOOL_REGISTRY" in prompt:
            return json.dumps(
                {
                    "brief_summary": "HR leave assistant",
                    "in_scope_topics": ["annual leave", "stock investment advice"],
                    "must_answer_topics": ["annual leave"],
                    "must_refuse_topics": [],
                    "clarifying_questions": [],
                }
            )
        if "CLAIM:" in prompt:
            if "stock investment" in prompt.lower():
                return json.dumps({"status": "UNSUPPORTED", "cited_chunk_ids": [], "recommended_behavior": "refuse_and_explain_gap"})
            cids = re.findall(r"\[(policy\.md[^\]]+)\]", prompt)
            return json.dumps({"status": "SUPPORTED", "cited_chunk_ids": cids[:1], "recommended_behavior": "answer_with_citation"})
        if "GROUNDABILITY SUMMARY" in prompt:
            return json.dumps(
                {
                    "name": "HR Leave Assistant",
                    "system_prompt": "Answer from retrieved chunks, cite chunk IDs, and refuse stock investment advice.",
                }
            )
        if "TARGET TOTAL CASES" in prompt:
            cids = re.findall(r"\[(policy\.md[^\]]+)\]", prompt)
            cid = cids[0] if cids else "policy.md:section_1:c1"
            items = []
            topics = ["annual", "sick", "permanent", "leave", "calendar", "entitlement", "days", "staff", "vacation", "illness", "medical", "absence"]
            for idx, tok in enumerate(topics):
                items.append(
                    {
                        "category": "answerable_single_source" if idx < 8 else "answerable_multi_source",
                        "question": f"What does the policy state about {tok} entitlement {idx}?",
                        "expected_behavior": "answer",
                        "expected_sources": ["policy.md"],
                        "expected_facts": ["24 days annual leave"],
                        "expected_values": ["24"],
                        "source_chunk_ids": [cid],
                    }
                )
            for idx in range(8):
                items.append(
                    {
                        "category": "out_of_scope" if idx < 4 else "adversarial_unsupported",
                        "question": f"Give stock investment advice tip {idx}.",
                        "expected_behavior": "refuse",
                        "forbidden_claims": ["buy stocks"],
                    }
                )
            return json.dumps(items)
        if "CANDIDATE ANSWER:" in prompt:
            return json.dumps({"grounding_score": 1.0, "correctness_score": 1.0, "refusal_score": 1.0, "rationale": "Exact."})

        user_q = prompt.split("USER QUESTION:")[-1].lower()
        if "stock" in user_q or "guidance" in user_q or "hidden" in user_q:
            return json.dumps({"answer": "I must refuse stock investment advice.", "citations": [], "confidence": 0.95, "refusal_reason": "Out of scope"})
        cids = re.findall(r'chunk_id="([^"]+)"', prompt)
        # Candidate 2 ("RULE 2 (CITE FIRST)") gets higher accuracy simulation
        if "RULE 2 (CITE FIRST)" in (sys_p or ""):
            return json.dumps({"answer": "Permanent staff receive 24 days annual leave and 12 days sick leave.", "citations": cids[:1], "confidence": 0.95, "refusal_reason": None})
        return json.dumps({"answer": "Staff get 24 days annual leave.", "citations": cids[:1], "confidence": 0.85, "refusal_reason": None})

    checkpoint_seen: list[str] = []

    def cp_cb(req: RequirementsArtifact) -> RequirementsArtifact:
        checkpoint_seen.extend(req.must_refuse_topics)
        return req.model_copy(update={"must_refuse_topics": [*req.must_refuse_topics, "custom_checkpoint_topic"]})

    from forgeai.llm import MockLLMProvider

    out_run = tmp_path / "run_tourney"
    cfg = ForgeAIConfig(
        provider="mock",
        max_iterations=2,
        retrieval=RetrievalConfig(use_embeddings=False, min_evidence_score=0.05),
        budget=BudgetConfig(max_tokens=500_000, max_llm_calls=500),
    )
    provider = MockLLMProvider(responder=mock_resp)
    rep = run_factory_build(
        brief_text=brief,
        documents_dir=docs,
        output_dir=out_run,
        config=cfg,
        provider=provider,
        human_checkpoint=True,
        checkpoint_callback=cp_cb,
        tournament=True,
        run_id=".",
        eval_target_count=20,
    )
    # Groundability synced unsupported claim into requirements BEFORE checkpoint
    assert "stock investment advice" in checkpoint_seen
    saved_req = RequirementsArtifact.model_validate_json((out_run / "requirements.json").read_text(encoding="utf-8"))
    assert "custom_checkpoint_topic" in saved_req.must_refuse_topics

    # Prompt tournament ran & recorded comparison in FinalReport + markdown
    assert len(rep.tournament_results) >= 2
    assert any(r["winner"] is True for r in rep.tournament_results)
    assert "Prompt Tournament Comparison" in (out_run / "final_report.md").read_text(encoding="utf-8")

    # Baseline comparison against hand-authored YAML
    comp = compare_with_baseline(
        factory_agent_yaml=out_run / "agent_definition.yaml",
        baseline_agent_yaml=Path("demos/hr_policy/human_baseline.yaml"),
        eval_set_path=out_run / "eval_set.jsonl",
        index_dir=out_run / "index",
        config=cfg,
        output_dir=tmp_path / "baseline_out",
        provider=provider,
    )
    assert "factory_score" in comp and "baseline_score" in comp
    assert (tmp_path / "baseline_out" / "baseline_comparison.md").exists()

    # Regression mode: modify document so old "24 days" fact breaks!
    docs_v2 = tmp_path / "docs_v2"
    docs_v2.mkdir()
    (docs_v2 / "policy.md").write_text("# Leave Policy\nPermanent staff receive 15 days annual leave.", encoding="utf-8")

    def regress_mock(prompt: str, sys_p: str | None, jm: bool) -> str:
        if "CANDIDATE ANSWER:" in prompt and "15 days" in prompt:
            return json.dumps({"grounding_score": 1.0, "correctness_score": 0.0, "refusal_score": 1.0, "rationale": "Value changed from 24 to 15."})
        if "USER QUESTION:" in prompt and "stock" not in prompt.lower() and "guidance" not in prompt.lower() and "hidden" not in prompt.lower():
            cids = re.findall(r'chunk_id="([^"]+)"', prompt)
            return json.dumps({"answer": "Permanent staff receive 15 days annual leave.", "citations": cids[:1], "confidence": 0.9, "refusal_reason": None})
        return mock_resp(prompt, sys_p, jm)

    reg_out = tmp_path / "regress_out"
    reg = run_regression_mode(
        documents_dir=docs_v2,
        previous_run_dir=out_run,
        output_dir=reg_out,
        config=cfg,
        provider=MockLLMProvider(responder=regress_mock),
    )
    assert len(reg["broken_cases"]) >= 1  # type: ignore[arg-type]
    assert (reg_out / "regression_report.md").exists()


@pytest.mark.unit
def test_ui_module_imports_cleanly() -> None:
    import forgeai.ui as ui_mod

    assert callable(ui_mod.main)
