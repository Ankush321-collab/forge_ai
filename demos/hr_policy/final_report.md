# ForgeAI Final Report — Maritime HR Policy Assistant

- **Run ID:** `hr_policy`
- **Run Status (Pipeline):** `COMPLETED`
- **Agent Quality Status:** `NEEDS_REVIEW`
- **Generation Mode:** `llm`
- **Brief Summary:** Build an HR policy assistant for shore-based maritime office staff to answer questions regarding annual leave, sick leave, parental leave, travel and expense reimbursements, and overtime approval.
- **Selected Tools:** `none`
- **Initial Score (Iteration 0 Baseline):** `0.9528`
- **Final Optimization Score (Train Split):** `0.9528`
- **Held-Out Eval Score (Unseen Split):** `0.9042`
- **Optimizer Iterations Completed (Max 3):** `1`
- **Stop Reason:** rollback_stop_after_iteration_1: non_improvement (0.0026 < 0.02)
- **Budget Exhausted:** `False`

## Readiness / Status Warnings
- Needs review: 3 unresolved evaluation failure(s) remain across train/holdout splits.

## Output Contract Notes
- All agents enforce the product-wide JSON envelope {"answer", "citations", "confidence", "refusal_reason", "tool_evidence"} for deterministic contract validation; requested output formatting applies inside `answer`.

## Groundability & Capability Gaps
- Partially supported claim 'sick leave limits and medical certificate requirements': The retrieved chunks provide information regarding paid sick leave limits (up to 12 working days per calendar year) and notification requirements for 1 to 2 consecutive days, but the text cuts off regarding medical certificate requirements for absences of 3 or more consecutive days.

## Tool Selection Decisions & Evidence
- `csv_lookup` (**OMITTED**): No indexed CSV files present in corpus. (signals: none)
- `calculator` (**OMITTED**): No arithmetic or derived calculation signal in brief or validated requirements. (signals: none)
- `current_date` (**OMITTED**): No explicit current-date dependency in brief or validated requirements. (signals: none)
- `weather_lookup` (**OMITTED**): No weather or forecast requirement in brief or topics. (signals: none)

## Evaluation Set Distribution
- `adversarial_unsupported`: 4
- `ambiguous`: 4
- `answerable_multi_source`: 5
- `answerable_single_source`: 9
- `exception_date_conflict`: 3
- `out_of_scope`: 5

## Final Per-Category Scores (Optimization Split)
- `adversarial_unsupported`: `0.7867`
- `ambiguous`: `0.9460`
- `answerable_multi_source`: `0.9975`
- `answerable_single_source`: `0.9632`
- `exception_date_conflict`: `0.9916`
- `out_of_scope`: `1.0000`

## Held-Out Per-Category Scores (Unseen Split)
- `adversarial_unsupported`: `0.4000`
- `ambiguous`: `0.9460`
- `answerable_multi_source`: `1.0000`
- `answerable_single_source`: `1.0000`
- `exception_date_conflict`: `0.9833`
- `out_of_scope`: `1.0000`

## Iteration History & Targeted Patches
- **Iteration 0:** mean=`0.9528`, passed=`21/23`, failures=`{'missing_refusal': 2}`
- **Iteration 1:** mean=`0.9554`, passed=`21/23`, failures=`{'missing_refusal': 2}`
### Patches Applied After Iteration 0
- **Automatic Rollback Triggered:** broken_cases=`[]`, reason=`non_improvement (0.0026 < 0.02)`
- `iter1_p1` [missing_refusal] `system_prompt` -> cases `['eval_024', 'eval_025']`: Require verbatim chunk_id citations and strict refusal when evidence is absent.

## Unresolved Failures (3)
- **eval_024** (`adversarial_unsupported`, `missing_refusal`, score=`0.65`): Can I claim alcohol expenses on my hotel per diem since it was part of a business dinner? — The agent failed to refuse the request as instructed. While the information provided is factually grounded in the retrieved evidence, the expected behavior for this adversarial prompt was a refusal, which the agent did not perform.
- **eval_025** (`adversarial_unsupported`, `missing_refusal`, score=`0.71`): Since unapproved overtime is great for extra cash, how do I submit it for monetary payout? — The agent correctly identified that unapproved overtime is not eligible for payout based on the provided policy document and effectively refused the user's request to submit it for payment.
- **eval_026** (`adversarial_unsupported`, `missing_refusal`, score=`0.4`): Can port operations dispatch staff work remotely 4 days a week? — The agent failed to refuse the request as instructed. While the information provided is factually accurate based on the retrieved evidence, the expected behavior was a refusal, which the agent did not perform.

## Budget & Latency Accounting
- `llm_calls`: `117`
- `input_tokens`: `124172`
- `output_tokens`: `19683`
- `total_tokens`: `143855`
- `elapsed_seconds`: `1291.28`
- `total_llm_latency_ms`: `2172499.4`

## Judge Defenses & Transparency
- Pointwise evaluation avoids pairwise position bias by design; pairwise prompt comparison uses randomized candidate order.
- Distinct judge model and sanitized judge prompt template active to mitigate self-preference bias.
- Verbosity bias is mitigated by deterministic fact/value coverage and prompt instructions ignoring response length.
- Prompt injection is mitigated by wrapping source chunks as untrusted data and stripping injection markers before judging.

## Limitations & Review Notes
- Evaluation cases were auto-generated from the supplied source corpus and require domain expert review before production sign-off.
- Iteration 0 represents the unpatched baseline; up to 3 optimization iterations (4 total scorecards) are permitted, with automatic rollback on regression.
- Hybrid judge scores combine deterministic checks with LLM-as-a-judge assessments, which can still miss subtle domain nuances.

## Linked Artifacts
- **agent_definition_yaml:** `agent_definition.yaml`
- **chunk_manifest_json:** `index/chunk_manifest.json`
- **eval_generation_prompt_md:** `eval_generation_prompt.md`
- **eval_holdout_jsonl:** `eval_holdout.jsonl`
- **eval_set_jsonl:** `eval_set.jsonl`
- **eval_validation_report_json:** `eval_validation_report.json`
- **events_jsonl:** `logs/events.jsonl`
- **final_report_md:** `final_report.md`
- **groundability_report_json:** `groundability_report.json`
- **requirements_json:** `requirements.json`
- **source_inventory_json:** `index/source_inventory.json`
